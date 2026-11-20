"""Player baseline backtest on a 30-day window.

Usage: uv run python scripts/eval_player.py [asof_date]
  default asof: 2025-12-01 (mid-season in the 2025-26 holdout)

Reports both:
  - all predicted players (including 0-point injury/DNP misses)
  - active-in-window subset (actual_pts >= 30) for comparison with prior runs
"""

from __future__ import annotations

import datetime
import sys

import polars as pl

from bang_bang.baselines.player_baselines import (
    COMPONENTS,
    predict_marcel,
    predict_per36_decay,
    predict_per36_flat,
)
from bang_bang.data.build import build_player_games
from bang_bang.data.fetch import RAW_DIR, fetch_schedule
from bang_bang.data.filters import nba_team_ids, team_scheduled_games_in_window
from bang_bang.eval.metrics import player_total_metrics


def main(asof: str):
    asof_d = datetime.date.fromisoformat(asof)
    end_d = asof_d + datetime.timedelta(days=30)

    sched = fetch_schedule("2025-26")
    team_games = team_scheduled_games_in_window(sched, asof_d, end_d, nba_team_ids(sched))

    pg_all = build_player_games("2025-26")
    pg = pg_all.filter(pl.col("game_date") < asof_d)

    actual_all = (
        pg_all.filter((pl.col("game_date") >= asof_d) & (pl.col("game_date") < end_d))
        .group_by("player_id", "player_name", "team_abbrev")
        .agg([pl.col(c).sum().alias(f"actual_{c}") for c in COMPONENTS])
    )
    actual_30 = actual_all.filter(pl.col("actual_pts") >= 30)

    prev_stats = pl.read_parquet(RAW_DIR / "2024-25_season_stats.parquet")
    baselines = [
        ("per36_flat", predict_per36_flat(pg, asof_d, team_games_map=team_games)),
        ("per36_decay", predict_per36_decay(pg, asof_d, team_games_map=team_games)),
        ("marcel", predict_marcel(pg, prev_stats, asof_d)),
    ]

    print(f"asof={asof} window=[{asof_d}..{end_d}) active>=30pts={len(actual_30)}")
    for label, actuals, inc_zeros in [
        ("ALL predicted (incl. 0-pt DNP/injury)", actual_all, True),
        ("Active subset (actual_pts >= 30)", actual_30, False),
    ]:
        print(f"\n-- {label} --")
        for name, preds in baselines:
            parts = [f"{name:12s}"]
            for c in ["pts", "reb", "ast"]:
                m = player_total_metrics(actuals, preds, f"pred_{c}", c, include_zeros=inc_zeros)
                parts.append(
                    f"{c}: MAE={m['mae']:.1f} bias={m['bias']:+.1f} rho={m['spearman']:.3f} (n={m['n']})"
                )
            print("  ".join(parts))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2025-12-01")
