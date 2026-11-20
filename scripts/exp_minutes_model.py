"""Experiment: minutes as an explicit target vs implicit schedule-aware minutes.

Uses the canonical `fit_minutes_model` and `predict_per36_decay` from
`bang_bang.baselines.player_baselines` (no duplicated sample builders).

Usage: uv run python scripts/exp_minutes_model.py
"""

from __future__ import annotations

import datetime

import polars as pl

from bang_bang.baselines.player_baselines import (
    COMPONENTS,
    fit_minutes_model,
    predict_per36_decay,
)
from bang_bang.data.build import build_player_games
from bang_bang.data.fetch import fetch_schedule
from bang_bang.data.filters import nba_team_ids, team_scheduled_games_in_window
from bang_bang.eval.metrics import player_total_metrics

HALF_LIFE = 28.0
WINDOWS = [
    ("2025-26", "2025-12-01", ["2023-24", "2024-25"], True),
    ("2025-26", "2026-01-15", ["2023-24", "2024-25"], True),
    ("2024-25", "2024-12-01", ["2023-24"], False),
]
PG_CACHE: dict[str, pl.DataFrame] = {}


def _pg(season: str) -> pl.DataFrame:
    if season not in PG_CACHE:
        PG_CACHE[season] = build_player_games(season)
    return PG_CACHE[season]


def main():
    for season, asof_s, train_seasons, holdout in WINDOWS:
        asof = datetime.date.fromisoformat(asof_s)
        end = asof + datetime.timedelta(days=30)
        pg_all = _pg(season)
        sched = fetch_schedule(season)
        team_games = team_scheduled_games_in_window(sched, asof, end, nba_team_ids(sched))

        actual_all = (
            pg_all.filter((pl.col("game_date") >= asof) & (pl.col("game_date") < end))
            .group_by("player_id", "player_name")
            .agg([pl.col(c).sum().alias(f"actual_{c}") for c in COMPONENTS])
        )
        actual_30 = actual_all.filter(pl.col("actual_pts") >= 30)

        train_frames = [_pg(ts) for ts in train_seasons] + [
            pg_all.filter(pl.col("game_date") < asof)
        ]
        model = fit_minutes_model(train_frames, cutoff_date=asof)

        hist = pg_all.filter(pl.col("game_date") < asof)
        implicit = predict_per36_decay(
            hist, asof, half_life=HALF_LIFE, minutes_model=None, team_games_map=team_games
        )
        blended = predict_per36_decay(
            hist, asof, half_life=HALF_LIFE, minutes_model=model, team_games_map=team_games
        )

        tag = "(HOLDOUT)" if holdout else "(in-sample)"
        print(f"\n== {season} asof={asof_s} {tag} (active>=30pts={len(actual_30)}) ==")
        for sub_label, act, inc_z in [
            ("all predicted", actual_all, True),
            ("active >= 30", actual_30, False),
        ]:
            print(f"  [{sub_label}]")
            for label, preds in (("implicit", implicit), ("blend 50/50", blended)):
                cells = []
                for c in ["pts", "reb", "ast"]:
                    m = player_total_metrics(act, preds, f"pred_{c}", c, include_zeros=inc_z)
                    cells.append(f"{c} MAE={m['mae']:.1f} bias={m['bias']:+.1f} rho={m['spearman']:.3f}")
                print(f"    {label:14s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
