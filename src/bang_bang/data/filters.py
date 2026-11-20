"""Shared schedule, team-filtering, and warmup helpers."""

from __future__ import annotations

import datetime
from pathlib import Path

import polars as pl

from bang_bang.data.fetch import RAW_DIR

WARMUP_GAMES = 10
MIN_GAMES_FOR_NBA = 15


def prev_season(season: str) -> str:
    """Return the prior NBA season string, e.g. '2026-27' -> '2025-26'."""
    y = season.split("-")[0]
    return f"{int(y) - 1}-{y[-2:]}"


def available_seasons(raw_dir: Path = RAW_DIR) -> list[str]:
    """Seasons with a built games.parquet, oldest first."""
    return sorted(p.name.split("_")[0] for p in raw_dir.glob("*_games.parquet"))


def nba_team_ids(sched: pl.DataFrame, min_games: int = MIN_GAMES_FOR_NBA) -> set[int]:
    """Teams with >= min_games scheduled games in the season (excludes exhibition/TBD)."""
    cnt = (
        sched.select(pl.col("home_team_id").alias("t"))
        .vstack(sched.select(pl.col("away_team_id").alias("t")))
        .filter(pl.col("t") > 0)
        .group_by("t")
        .agg(pl.len().alias("n"))
    )
    return set(cnt.filter(pl.col("n") >= min_games)["t"].to_list())


def filter_nba_games(games: pl.DataFrame, nba_ids: set[int]) -> pl.DataFrame:
    """Keep only games where both teams are real NBA teams."""
    ids = list(nba_ids)
    return games.filter(
        pl.col("home_team_id").is_in(ids) & pl.col("away_team_id").is_in(ids)
    )


def warmup_game_ids(games: pl.DataFrame, warmup: int = WARMUP_GAMES) -> set[str]:
    """Return game_ids where both teams have already played >= warmup prior games.

    Note: callers should update models on ALL games and use this set ONLY to
    filter which games are scored (avoiding a cold-start after warmup).
    """
    played: dict[int, int] = {}
    keep: set[str] = set()
    for row in games.sort("game_date").iter_rows(named=True):
        h, a = row["home_team_id"], row["away_team_id"]
        if played.get(h, 0) >= warmup and played.get(a, 0) >= warmup:
            keep.add(row["game_id"])
        played[h] = played.get(h, 0) + 1
        played[a] = played.get(a, 0) + 1
    return keep


def team_scheduled_games_in_window(
    sched: pl.DataFrame,
    start_date: datetime.date,
    end_date: datetime.date,
    nba_ids: set[int] | None = None,
) -> dict[int, int]:
    """Count scheduled NBA games per team_id in [start_date, end_date)."""
    w = sched.filter(
        (pl.col("game_date") >= start_date) & (pl.col("game_date") < end_date)
    )
    if nba_ids is not None:
        w = filter_nba_games(w, nba_ids)
    else:
        w = w.filter((pl.col("home_team_id") > 0) & (pl.col("away_team_id") > 0))

    if len(w) == 0:
        return {}

    counts = (
        w.select(pl.col("home_team_id").alias("team_id"))
        .vstack(w.select(pl.col("away_team_id").alias("team_id")))
        .group_by("team_id")
        .agg(pl.len().alias("n"))
    )
    return {int(r["team_id"]): int(r["n"]) for r in counts.iter_rows(named=True)}
