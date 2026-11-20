"""Player component baselines.

Each baseline predicts a player's totals over the next `horizon_days`
(default 30 days; supports up to end of season) for PTS, REB, AST, STL, BLK
given their history strictly before `asof`.

Baselines:
  1. per36_flat : last game's per-36 rates x recent minutes x expected games
  2. per36_decay: minute-weighted exponentially decayed per-36 rates (hl=28d)
                  x projected minutes (50/50 blend of schedule-aware implicit
                  minutes and an explicit walk-forward minutes regression)
  3. marcel     : prior-season totals, regressed to realistic NBA league avg,
                  age-adjusted, scaled to `horizon_days`
"""

from __future__ import annotations

import datetime
from collections import defaultdict

import numpy as np
import polars as pl
from sklearn.linear_model import LinearRegression

SEASON_DAYS = 181.0
MONTH_DAYS = 30.0
SEASON_GAMES = 82.0
GAMES_PER_MONTH = SEASON_GAMES / SEASON_DAYS * MONTH_DAYS  # ~13.6
AVG_MIN_PER_GAME = 28.0

# Realistic NBA league-average per-36 rates (~112 pts / 240 team-player-min * 36)
LEAGUE_AVG_PER36 = {
    "pts": 16.8,
    "reb": 6.6,
    "ast": 4.0,
    "stl": 1.2,
    "blk": 0.75,
}

COMPONENTS = ["pts", "reb", "ast", "stl", "blk"]


def _league_baseline(horizon_days: float = MONTH_DAYS) -> dict[str, float]:
    """League-average per-36 output over `horizon_days` (assumes ~28 min/game)."""
    games_in_horizon = SEASON_GAMES * (horizon_days / SEASON_DAYS)
    base_min = AVG_MIN_PER_GAME * games_in_horizon
    return {c: LEAGUE_AVG_PER36[c] / 36.0 * base_min for c in COMPONENTS}


def _group_by_player(pg: pl.DataFrame) -> dict[int, list[dict]]:
    """Single-pass grouping of player games sorted by game_date."""
    grouped: dict[int, list[dict]] = defaultdict(list)
    for r in pg.sort("game_date").iter_rows(named=True):
        grouped[int(r["player_id"])].append(r)
    return grouped


def _split_seasons(rows: list[dict], gap_days: int = 45) -> list[list[dict]]:
    """Split a player's sorted game rows into separate seasons by offseason gaps."""
    if not rows:
        return []
    chunks: list[list[dict]] = [[rows[0]]]
    for r in rows[1:]:
        if (r["game_date"] - chunks[-1][-1]["game_date"]).days > gap_days:
            chunks.append([r])
        else:
            chunks[-1].append(r)
    return chunks


def predict_per36_flat(
    pg: pl.DataFrame,
    asof: datetime.date,
    horizon_days: float = MONTH_DAYS,
    team_games_map: dict[int, int] | None = None,
) -> pl.DataFrame:
    """Last game's per-36 rates x last-8-game average minutes x expected games."""
    hist = pg.filter(pl.col("game_date") < asof)
    grouped = _group_by_player(hist)
    default_games = SEASON_GAMES * (horizon_days / SEASON_DAYS)
    rows = []
    for pid, h in grouped.items():
        if len(h) < 5:
            continue
        last = h[-1]
        mins = sum(x["min"] for x in h[-8:]) / min(len(h), 8)
        tid = int(last["team_id"]) if "team_id" in last and last["team_id"] is not None else -1
        exp_games = float(team_games_map[tid]) if (team_games_map and tid in team_games_map) else default_games
        row: dict[str, object] = {"player_id": pid, "player_name": last["player_name"]}
        for c in COMPONENTS:
            rate_per_min = (last[c] / last["min"]) if last["min"] > 1 else 0.0
            row[f"pred_{c}"] = rate_per_min * mins * exp_games
        rows.append(row)
    return pl.DataFrame(rows) if rows else _empty_pred_frame()


def _empty_pred_frame() -> pl.DataFrame:
    schema = {"player_id": pl.Int32, "player_name": pl.String}
    for c in COMPONENTS:
        schema[f"pred_{c}"] = pl.Float64
    return pl.DataFrame(schema=schema)


def extract_minutes_samples(
    season_frames: list[pl.DataFrame],
    cutoff_date: datetime.date | None = None,
    window_days: int = 30,
) -> tuple[list[tuple[float, float, int]], list[float]]:
    """Build uncensored walk-forward (m8, m30, gp30) -> next-30d minutes samples.

    Fixes three bugs from the original implementation:
      1. Processes each season separately so `m8` never leaks across offseasons.
      2. Drops right-censored anchors within `window_days` of season end (or
         `cutoff_date`), preventing truncated future targets.
      3. Retains `fut == 0` rows (players who missed the next 30 days due to
         injury/DNP) so the regression does not suffer survivorship bias.
    """
    X: list[tuple[float, float, int]] = []
    y: list[float] = []
    delta = datetime.timedelta(days=window_days)

    for df in season_frames:
        if len(df) == 0:
            continue
        if cutoff_date is not None:
            df = df.filter(pl.col("game_date") < cutoff_date)
        if len(df) == 0:
            continue

        season_end = df["game_date"].max()
        if cutoff_date is not None:
            # Latest date with a complete `window_days` future window before cutoff_date
            last_valid_anchor = min(season_end, cutoff_date - datetime.timedelta(days=1)) - delta
        else:
            last_valid_anchor = season_end - delta

        grouped = _group_by_player(df)
        for rows in grouped.values():
            for chunk in _split_seasons(rows):
                for i, r in enumerate(chunk):
                    if i < 8:
                        continue
                    d = r["game_date"]
                    if d > last_valid_anchor:
                        break
                    prior = chunk[:i]
                    m8 = sum(x["min"] for x in prior[-8:]) / 8.0
                    w30 = [x for x in prior if (d - x["game_date"]).days <= window_days]
                    fut = [
                        x for x in chunk[i + 1:]
                        if (x["game_date"] - d).days < window_days
                    ]
                    X.append((m8, sum(x["min"] for x in w30), len(w30)))
                    y.append(sum(x["min"] for x in fut))
    return X, y


def fit_minutes_model(
    history: pl.DataFrame | list[pl.DataFrame],
    cutoff_date: datetime.date | None = None,
) -> LinearRegression:
    """Walk-forward linear regression: next-30d total minutes ~ (m8, m30, gp30).

    `history` may be a list of per-season DataFrames (preferred) or a single
    DataFrame (automatically split on >45-day offseason gaps).
    """
    frames = history if isinstance(history, list) else [history]
    X, y = extract_minutes_samples(frames, cutoff_date=cutoff_date, window_days=30)
    if len(X) < 50:
        raise ValueError(f"fit_minutes_model: only {len(X)} uncensored samples")
    return LinearRegression().fit(np.array(X, dtype=float), np.array(y, dtype=float))


def predict_per36_decay(
    pg: pl.DataFrame,
    asof: datetime.date,
    half_life: float = 28.0,
    minutes_model: LinearRegression | None = None,
    horizon_days: float = MONTH_DAYS,
    team_games_map: dict[int, int] | None = None,
) -> pl.DataFrame:
    """Minute-weighted exponential-decay rates x projected minutes over `horizon_days`.

    Rate calculation weights total stats by `w * stat` divided by `w * min` so
    short garbage-time appearances cannot distort per-36 rates.
    """
    hist = pg.filter(pl.col("game_date") < asof)
    grouped = _group_by_player(hist)
    default_games = SEASON_GAMES * (horizon_days / SEASON_DAYS)
    horizon_scale = horizon_days / MONTH_DAYS
    rows = []

    for pid, h in grouped.items():
        if len(h) < 8:
            continue
        stat_num = {c: 0.0 for c in COMPONENTS}
        min_den = 0.0
        wmin = 0.0
        wtot = 0.0
        for r in h:
            m = float(r["min"])
            if m < 1.0:
                continue
            age_days = (asof - r["game_date"]).days
            w = 0.5 ** (age_days / half_life)
            for c in COMPONENTS:
                stat_num[c] += w * float(r[c])
            min_den += w * m
            wmin += w * m
            wtot += w
        if wtot == 0.0 or min_den == 0.0:
            continue

        last = h[-1]
        tid = int(last["team_id"]) if "team_id" in last and last["team_id"] is not None else -1
        exp_games = float(team_games_map[tid]) if (team_games_map and tid in team_games_map) else default_games
        implicit_min = (wmin / wtot) * exp_games

        if minutes_model is not None:
            prior8 = h[-8:]
            m8 = sum(float(x["min"]) for x in prior8) / 8.0
            w30 = [x for x in h if (asof - x["game_date"]).days <= 30]
            min30_exp = max(
                float(minutes_model.predict(
                    np.array([[m8, sum(float(x["min"]) for x in w30), len(w30)]])
                )[0]),
                0.0,
            )
            # Adjust explicit 30-day prediction for schedule density and horizon
            sched_ratio = (exp_games / GAMES_PER_MONTH) if team_games_map and tid in team_games_map else horizon_scale
            explicit_min = min30_exp * sched_ratio
            proj_min = 0.5 * explicit_min + 0.5 * implicit_min
        else:
            proj_min = implicit_min

        row: dict[str, object] = {"player_id": pid, "player_name": last["player_name"]}
        for c in COMPONENTS:
            rate_per_min = stat_num[c] / min_den
            row[f"pred_{c}"] = rate_per_min * proj_min
        rows.append(row)

    return pl.DataFrame(rows) if rows else _empty_pred_frame()


def predict_marcel(
    pg: pl.DataFrame,
    season_stats_prev: pl.DataFrame,
    asof: datetime.date,
    horizon_days: float = MONTH_DAYS,
) -> pl.DataFrame:
    """Marcel: regressed prior-season totals scaled to `horizon_days`.

    reg = 0.5 + 0.5 * min(gp_prev, 70) / 70
    pred = (reg * prev_scaled + (1 - reg) * league_baseline) * age_mult
    """
    del pg, asof  # kept in signature for backwards compatibility
    prev = season_stats_prev.filter(pl.col("gp") >= 15)
    base = _league_baseline(horizon_days=horizon_days)
    rows = []
    for r in prev.iter_rows(named=True):
        a = r.get("age")
        age_mult = 1.0
        if a is not None and a == a:  # not NaN
            if a >= 32:
                age_mult = 0.95
            elif a <= 23:
                age_mult = 1.05
        reg = 0.5 + 0.5 * min(float(r["gp"]), 70.0) / 70.0
        row: dict[str, object] = {
            "player_id": int(r["player_id"]),
            "player_name": r["player_name"],
            "reg": reg,
        }
        for c in COMPONENTS:
            prev_scaled = float(r[c]) * (horizon_days / SEASON_DAYS)
            row[f"pred_{c}"] = (reg * prev_scaled + (1.0 - reg) * base[c]) * age_mult
        rows.append(row)
    return pl.DataFrame(rows) if rows else _empty_pred_frame().with_columns(pl.lit(0.0).alias("reg"))
