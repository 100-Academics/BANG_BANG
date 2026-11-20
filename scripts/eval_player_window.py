"""Parameterized player baseline eval: season, prior season, asof date.

Usage: uv run python scripts/eval_player_window.py <season> <prior_season> <asof>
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


def main(season: str, prior_season: str, asof: str):
    asof_d = datetime.date.fromisoformat(asof)
    end_d = asof_d + datetime.timedelta(days=30)

    sched = fetch_schedule(season)
    team_games = team_scheduled_games_in_window(sched, asof_d, end_d, nba_team_ids(sched))

    pg_all = build_player_games(season)
    pg = pg_all.filter(pl.col("game_date") < asof_d)
    actual_all = (
        pg_all.filter((pl.col("game_date") >= asof_d) & (pl.col("game_date") < end_d))
        .group_by("player_id", "player_name")
        .agg([pl.col(c).sum().alias(f"actual_{c}") for c in COMPONENTS])
    )
    actual_30 = actual_all.filter(pl.col("actual_pts") >= 30)
    prev = pl.read_parquet(RAW_DIR / f"{prior_season}_season_stats.parquet")

    preds = {
        "per36_flat": predict_per36_flat(pg, asof_d, team_games_map=team_games),
        "per36_decay": predict_per36_decay(pg, asof_d, team_games_map=team_games),
        "marcel": predict_marcel(pg, prev, asof_d),
    }
    print(f"== {season} asof={asof} (active>=30pts: n={len(actual_30)}) ==")
    for label, actuals, inc_zeros in [
        ("all predicted (incl. 0-pt DNP)", actual_all, True),
        ("active >= 30 pts", actual_30, False),
    ]:
        print(f"  [{label}]")
        for name, p in preds.items():
            line = []
            for c in ["pts", "reb", "ast"]:
                m = player_total_metrics(actuals, p, f"pred_{c}", c, include_zeros=inc_zeros)
                line.append(f"{c} MAE={m['mae']:.1f} bias={m['bias']:+.1f} rho={m['spearman']:.3f}(n={m['n']})")
            print(f"    {name:12s} " + "  ".join(line))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
