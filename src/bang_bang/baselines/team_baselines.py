"""Team-level game-outcome baselines.

Each baseline is a walk-forward predictor: given everything before game g,
it produces P(home win) for game g.

Baselines:
  1. home_floor: fixed P(home)=0.58 (the AGENTS.md floor)
  2. elo_538: ELO with MoV-scaled K, offseason mean reversion, modern home
              advantage, and back-to-back rest adjustment
  3. netrtg_pyth: season-to-date ORtg/DRtg with proper empirical-Bayes
                  shrinkage, Pythagorean win%, Log5 matchup combination,
                  and log-odds home-court adjustment
"""

from __future__ import annotations

import math

import polars as pl


# ---------------------------------------------------------------- ELO
class EloTracker:
    """538-style NBA ELO with offseason reversion and realistic rest effects.

    - K = k_base * (1 + (MoV - 10) / 20), clamped to [10, 30]
    - Home advantage: +75 ELO (~2.5 pts in modern NBA; configurable)
    - Rest adjustment:
        * back-to-back (days_off == 1): -40 ELO
        * normal rest (days_off == 2): 0 ELO
        * extra rest (3 <= days_off <= 14): +15 ELO
        * extended break / season gap (days_off > 14 or None): 0 ELO
    """

    def __init__(
        self,
        k_base: float = 20.0,
        home: float = 75.0,
        b2b_penalty: float = -40.0,
        extra_rest_bonus: float = 15.0,
    ):
        self.k_base = k_base
        self.home = home
        self.b2b_penalty = b2b_penalty
        self.extra_rest_bonus = extra_rest_bonus
        self.ratings: dict[int, float] = {}
        self.last_played: dict[int, object] = {}

    def _rating(self, team_id: int) -> float:
        return self.ratings.setdefault(team_id, 1500.0)

    def regress_offseason(self, revert: float = 0.25, mean: float = 1500.0) -> None:
        """Regress ratings toward `mean` between seasons and clear last_played."""
        for tid in list(self.ratings):
            r = self.ratings[tid]
            self.ratings[tid] = r + revert * (mean - r)
        self.last_played.clear()

    def rest_adjustment(self, team_id: int, date) -> float:
        prev = self.last_played.get(team_id)
        if prev is None:
            return 0.0
        days_off = (date - prev).days
        if days_off <= 0 or days_off > 14:
            return 0.0
        if days_off == 1:
            return self.b2b_penalty
        if days_off >= 3:
            return self.extra_rest_bonus
        return 0.0

    def effective_diff(self, home_id: int, away_id: int, date) -> float:
        """Home minus away effective ELO, including home court and rest."""
        eff_home = self._rating(home_id) + self.home + self.rest_adjustment(home_id, date)
        eff_away = self._rating(away_id) + self.rest_adjustment(away_id, date)
        return eff_home - eff_away

    def predict(self, home_id: int, away_id: int, date) -> float:
        diff = self.effective_diff(home_id, away_id, date)
        return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))

    def update(
        self,
        home_id: int,
        away_id: int,
        home_pts: float,
        away_pts: float,
        date,
    ) -> None:
        expected = self.predict(home_id, away_id, date)
        actual = 1.0 if home_pts > away_pts else (0.5 if home_pts == away_pts else 0.0)
        mov = abs(home_pts - away_pts)
        k = min(max(self.k_base * (1.0 + (mov - 10.0) / 20.0), 10.0), 30.0)
        self.ratings[home_id] = self._rating(home_id) + k * (actual - expected)
        self.ratings[away_id] = self._rating(away_id) + k * ((1.0 - actual) - (1.0 - expected))
        self.last_played[home_id] = date
        self.last_played[away_id] = date


def elo_predictions(
    games: pl.DataFrame,
    tracker: EloTracker | None = None,
) -> pl.DataFrame:
    """Walk all games chronologically, predicting before each update."""
    tr = tracker if tracker is not None else EloTracker()
    ordered = games.sort("game_date")
    preds = []
    for row in ordered.iter_rows(named=True):
        p = tr.predict(row["home_team_id"], row["away_team_id"], row["game_date"])
        preds.append(p)
        tr.update(
            row["home_team_id"],
            row["away_team_id"],
            row["home_pts"],
            row["away_pts"],
            row["game_date"],
        )
    return ordered.with_columns(pl.Series("elo_pred", preds))


# ------------------------------------------------- net rating pythagorean
def log5(p_a: float, p_b: float) -> float:
    """Neutral-court win probability of team A vs team B via Bill James Log5."""
    p_a = min(max(p_a, 1e-4), 1.0 - 1e-4)
    p_b = min(max(p_b, 1e-4), 1.0 - 1e-4)
    num = p_a * (1.0 - p_b)
    den = num + p_b * (1.0 - p_a)
    return num / den if den > 0 else 0.5


def apply_home_logit(p_neutral: float, home_logit: float = 0.30) -> float:
    """Shift a neutral-court win probability in log-odds space for home court."""
    p_neutral = min(max(p_neutral, 1e-6), 1.0 - 1e-6)
    logit = math.log(p_neutral / (1.0 - p_neutral)) + home_logit
    return 1.0 / (1.0 + math.exp(-logit))


class NetRtgTracker:
    """Walk-forward ORtg/DRtg Pythagorean + Log5 + home-logit tracker."""

    def __init__(
        self,
        shrink_games: float = 15.0,
        pyth_exp: float = 13.3,
        home_logit: float = 0.30,
    ):
        self.shrink_games = shrink_games
        self.pyth_exp = pyth_exp
        self.home_logit = home_logit
        self.s2d: dict[int, dict[str, float]] = {}
        self.league_ortg = 114.0
        self.league_drtg = 114.0

    def regress_offseason(self, carry_games: float = 12.0) -> None:
        """Carry a fraction of prior-season efficiency into the next season."""
        for st in self.s2d.values():
            if st["gp"] > 0 and st["poss"] > 0:
                scale = carry_games / st["gp"]
                st["gp"] = carry_games
                st["poss"] *= scale
                st["pts"] *= scale
                st["opp_pts"] *= scale

    def team_pyth(self, tid: int) -> float:
        st = self.s2d.get(tid)
        if st is None or st["poss"] <= 0 or st["gp"] < 1:
            return 0.5
        ortg = st["pts"] / st["poss"] * 100.0
        drtg = st["opp_pts"] / st["poss"] * 100.0
        w = st["gp"] / (st["gp"] + self.shrink_games)
        adj_ortg = self.league_ortg + (ortg - self.league_ortg) * w
        adj_drtg = self.league_drtg + (drtg - self.league_drtg) * w
        o_pow = adj_ortg ** self.pyth_exp
        d_pow = adj_drtg ** self.pyth_exp
        return o_pow / (o_pow + d_pow)

    def predict(self, home_id: int, away_id: int, date=None) -> float:
        del date
        p_neutral = log5(self.team_pyth(home_id), self.team_pyth(away_id))
        return apply_home_logit(p_neutral, home_logit=self.home_logit)

    def update(
        self,
        home_id: int,
        away_id: int,
        home_pts: float,
        away_pts: float,
        poss_home: float,
        poss_away: float,
    ) -> None:
        for tid, pts, opp_pts, poss in (
            (home_id, home_pts, away_pts, poss_home),
            (away_id, away_pts, home_pts, poss_away),
        ):
            st = self.s2d.setdefault(tid, {"gp": 0.0, "poss": 0.0, "pts": 0.0, "opp_pts": 0.0})
            st["gp"] += 1.0
            st["poss"] += float(poss)
            st["pts"] += float(pts)
            st["opp_pts"] += float(opp_pts)

        tot_poss = sum(v["poss"] for v in self.s2d.values())
        if tot_poss > 0:
            self.league_ortg = sum(v["pts"] for v in self.s2d.values()) / tot_poss * 100.0
            self.league_drtg = sum(v["opp_pts"] for v in self.s2d.values()) / tot_poss * 100.0


def netrtg_predictions(
    games: pl.DataFrame,
    shrink_games: float = 15.0,
    pyth_exp: float = 13.3,
    home_logit: float = 0.30,
    tracker: NetRtgTracker | None = None,
) -> pl.DataFrame:
    """Season-to-date ORtg/DRtg, regressed to league avg, Log5 + home logit."""
    tr = tracker if tracker is not None else NetRtgTracker(
        shrink_games=shrink_games, pyth_exp=pyth_exp, home_logit=home_logit
    )
    ordered = games.sort("game_date")
    preds: list[float] = []
    for row in ordered.iter_rows(named=True):
        preds.append(tr.predict(row["home_team_id"], row["away_team_id"]))
        tr.update(
            row["home_team_id"],
            row["away_team_id"],
            row["home_pts"],
            row["away_pts"],
            row["poss"],
            row["poss_away"],
        )
    return ordered.with_columns(pl.Series("netrtg_pred", preds))


def home_floor_predictions(games: pl.DataFrame) -> pl.DataFrame:
    return games.with_columns(pl.lit(0.58).alias("home_floor_pred"))
