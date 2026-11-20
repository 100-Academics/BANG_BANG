"""Team baseline backtest.

Usage: uv run python scripts/eval_team.py [season]   (default: 2025-26)

Walks the full NBA season chronologically (updating on ALL games), then scores
each baseline strictly on post-warmup games (10 prior games per team).
"""

from __future__ import annotations

import sys

import polars as pl

from bang_bang.baselines.team_baselines import (
    elo_predictions,
    home_floor_predictions,
    netrtg_predictions,
)
from bang_bang.data.build import build_games
from bang_bang.data.fetch import fetch_schedule
from bang_bang.data.filters import (
    WARMUP_GAMES,
    filter_nba_games,
    nba_team_ids,
    warmup_game_ids,
)
from bang_bang.eval.metrics import team_outcome_metrics


def main(season: str):
    sched = fetch_schedule(season)
    games = filter_nba_games(build_games(season), nba_team_ids(sched)).sort("game_date")
    warm = warmup_game_ids(games, warmup=WARMUP_GAMES)
    print(f"{season}: {len(games)} NBA games total, {len(warm)} scored post-warmup")

    for name, fn, col in [
        ("home_floor", home_floor_predictions, "home_floor_pred"),
        ("elo_538", elo_predictions, "elo_pred"),
        ("netrtg_pyth", netrtg_predictions, "netrtg_pred"),
    ]:
        preds = fn(games)
        scored = preds.filter(pl.col("game_id").is_in(list(warm)))
        m = team_outcome_metrics(scored, col)
        print(
            f"{name:14s} acc={m['acc']:.3f} brier={m['brier']:.4f} "
            f"logloss={m['logloss']:.4f} cal={m['cal_err']:+.3f} (n={m['n']})"
        )

    scored_games = games.filter(pl.col("game_id").is_in(list(warm)))
    hp, ap = scored_games["home_pts"].to_list(), scored_games["away_pts"].to_list()
    home_wr = sum(1 for h, a in zip(hp, ap) if h > a) / len(hp)
    print(f"reference: home win rate in eval set = {home_wr:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2025-26")
