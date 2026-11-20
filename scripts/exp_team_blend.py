"""Experiment: team ELO + net-rating Pythagorean blend + tuned home offset.

Protocol:
  1. Tune (w_elo, home_offset) on 2024-25 (in-sample), fresh walk, filtered,
     selecting by lowest Brier score (proper scoring rule).
  2. Evaluate candidates on 2025-26 (HOLDOUT):
       a) best fresh blend (tuned)
       b) best carry blend (offseason-regressed carry 2023-24 -> 2024-25 -> 2025-26)
       c) elo_538 carry (current live default)
       d) elo_538 fresh (established in-season baseline)

Usage: uv run python scripts/exp_team_blend.py
"""

from __future__ import annotations

import itertools

import polars as pl

from bang_bang.baselines.team_baselines import EloTracker, netrtg_predictions
from bang_bang.data.build import build_games
from bang_bang.data.fetch import fetch_schedule
from bang_bang.data.filters import (
    WARMUP_GAMES,
    filter_nba_games,
    nba_team_ids,
    warmup_game_ids,
)
from bang_bang.eval.metrics import team_outcome_metrics

W_ELO = [1.0, 0.8, 0.6, 0.5, 0.3, 0.0]
HOME_OFFSETS = [60.0, 75.0, 90.0, 100.0]
OFFSEASON_REVERT = 0.25


def _season_games(season: str) -> pl.DataFrame:
    nba = nba_team_ids(fetch_schedule(season))
    return filter_nba_games(build_games(season), nba).sort("game_date")


def _elo_walk(
    games: pl.DataFrame,
    home_offset: float,
    tracker: EloTracker | None = None,
) -> tuple[dict[str, float], EloTracker]:
    """Walk ELO over games. Returns (pred map, updated tracker)."""
    tr = tracker if tracker is not None else EloTracker(home=home_offset)
    tr.home = home_offset
    preds: dict[str, float] = {}
    for row in games.iter_rows(named=True):
        preds[row["game_id"]] = tr.predict(
            row["home_team_id"], row["away_team_id"], row["game_date"]
        )
        tr.update(
            row["home_team_id"],
            row["away_team_id"],
            row["home_pts"],
            row["away_pts"],
            row["game_date"],
        )
    return preds, tr


def _score(games: pl.DataFrame, warm: set[str], pmap: dict[str, float]) -> dict:
    rows = [
        (row["game_id"], pmap[row["game_id"]], row["home_pts"], row["away_pts"])
        for row in games.iter_rows(named=True)
        if row["game_id"] in warm
    ]
    return team_outcome_metrics(
        pl.DataFrame(rows, schema=["game_id", "p", "home_pts", "away_pts"], orient="row"),
        "p",
    )


def _blend_score(
    games: pl.DataFrame,
    warm: set[str],
    elo_map: dict[str, float],
    nr_map: dict[str, float],
    w: float,
) -> dict:
    rows = [
        (
            row["game_id"],
            w * elo_map[row["game_id"]] + (1.0 - w) * nr_map[row["game_id"]],
            row["home_pts"],
            row["away_pts"],
        )
        for row in games.iter_rows(named=True)
        if row["game_id"] in warm
    ]
    return team_outcome_metrics(
        pl.DataFrame(rows, schema=["game_id", "p", "home_pts", "away_pts"], orient="row"),
        "p",
    )


def main():
    g245, g2526, g2324 = (_season_games(s) for s in ("2024-25", "2025-26", "2023-24"))
    for s, g in (("2024-25", g245), ("2025-26", g2526), ("2023-24", g2324)):
        print(f"{s}: {len(g)} filtered games")

    print("computing netrtg predictions (Log5 + fixed shrinkage)...")
    nr245 = {
        r["game_id"]: r["netrtg_pred"]
        for r in netrtg_predictions(g245).iter_rows(named=True)
    }
    nr2526 = {
        r["game_id"]: r["netrtg_pred"]
        for r in netrtg_predictions(g2526).iter_rows(named=True)
    }
    warm245 = warmup_game_ids(g245, WARMUP_GAMES)
    warm2526 = warmup_game_ids(g2526, WARMUP_GAMES)

    # ---------- step 1: tune (w, home) on 2024-25 (in-sample) by lowest Brier
    print("\n== tuning on 2024-25 (in-sample, fresh walk, metric=Brier) ==")
    best = None
    for w, home in itertools.product(W_ELO, HOME_OFFSETS):
        elo, _ = _elo_walk(g245, home)
        m = _blend_score(g245, warm245, elo, nr245, w)
        if best is None or m["brier"] < best[0]["brier"]:
            best = (m, w, home)
        print(
            f"  w={w:.1f} home={home:3.0f}: acc={m['acc']:.3f} "
            f"brier={m['brier']:.4f} logloss={m['logloss']:.4f} (n={m['n']})"
        )
    m_best, w_best, home_best = best
    print(
        f"  -> tuned: w={w_best}, home={home_best:.0f} "
        f"(acc={m_best['acc']:.3f}, brier={m_best['brier']:.4f})"
    )

    # ---------- step 2: evaluate on 2025-26 (holdout)
    print("\n== 2025-26 (HOLDOUT) ==")
    elo_fresh, _ = _elo_walk(g2526, home_best)

    _, tr_carry = _elo_walk(g2324, home_best)
    tr_carry.regress_offseason(OFFSEASON_REVERT)
    _, tr_carry = _elo_walk(g245, home_best, tracker=tr_carry)
    tr_carry.regress_offseason(OFFSEASON_REVERT)
    elo_carry, _ = _elo_walk(g2526, home_best, tracker=tr_carry)

    _, tr_def = _elo_walk(g2324, 75.0)
    tr_def.regress_offseason(OFFSEASON_REVERT)
    _, tr_def = _elo_walk(g245, 75.0, tracker=tr_def)
    tr_def.regress_offseason(OFFSEASON_REVERT)
    elo_default, _ = _elo_walk(g2526, 75.0, tracker=tr_def)

    elo_est, _ = _elo_walk(g2526, 75.0)

    arms = [
        (
            f"a) blend fresh  w={w_best} home={home_best:.0f}",
            lambda: _blend_score(g2526, warm2526, elo_fresh, nr2526, w_best),
        ),
        (
            f"b) blend carry  w={w_best} home={home_best:.0f}",
            lambda: _blend_score(g2526, warm2526, elo_carry, nr2526, w_best),
        ),
        (
            "c) elo_538 carry (LIVE DEFAULT)",
            lambda: _score(g2526, warm2526, elo_default),
        ),
        (
            "d) elo_538 fresh (established)",
            lambda: _score(g2526, warm2526, elo_est),
        ),
    ]
    results = {}
    for name, fn in arms:
        results[name] = fn()
        m = results[name]
        print(
            f"  {name:34s} acc={m['acc']:.3f} brier={m['brier']:.4f} "
            f"logloss={m['logloss']:.4f} (n={m['n']})"
        )

    bar = results["c) elo_538 carry (LIVE DEFAULT)"]["brier"]
    winners = [k for k in results if k.startswith(("a)", "b)")) and results[k]["brier"] < bar]
    print(
        f"\n  bar (live default) brier={bar:.4f} -> "
        f"{'BLEND SHIPS: ' + ', '.join(winners) if winners else 'no blend beats it; default stands'}"
    )


if __name__ == "__main__":
    main()
