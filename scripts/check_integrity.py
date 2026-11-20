"""Check player log integrity: duplicates, counts, and sample spot checks."""

from __future__ import annotations

import datetime

import polars as pl

from bang_bang.data.build import build_player_games
from bang_bang.data.fetch import RAW_DIR


def main(season: str = "2025-26"):
    pg = build_player_games(season)
    print("total rows:", len(pg))
    print("unique (game_id, player_id):", pg.unique(subset=["game_id", "player_id"]).height)
    dups = pg.group_by("game_id", "player_id").agg(pl.len().alias("n")).filter(pl.col("n") > 1)
    print("duplicate (game,player) pairs:", len(dups))
    if len(dups):
        print(dups.head(5))
        ex = dups.head(1).row(0, named=True)
        print(
            pg.filter(
                (pl.col("game_id") == ex["game_id"])
                & (pl.col("player_id") == ex["player_id"])
            )
        )

    tl = pl.read_parquet(RAW_DIR / f"{season}_team_logs.parquet")
    print("team log rows:", len(tl), "unique games:", tl["GAME_ID"].unique().count())
    s = pl.read_parquet(RAW_DIR / f"{season}_schedule.parquet")
    print("schedule finals:", s.filter(pl.col("status").str.starts_with("Final")).height)

    b = pg.filter(pl.col("player_id") == 1628973)
    print("Brunson rows:", len(b), "games:", b["game_id"].unique().count())
    j = pg.filter(pl.col("player_id") == 203999)
    print("Jokic rows:", len(j), "games:", j["game_id"].unique().count())
    w = j.filter(
        (pl.col("game_date") >= datetime.date(2025, 12, 1))
        & (pl.col("game_date") < datetime.date(2025, 12, 31))
    )
    print("Jokic Dec rows:", len(w), "pts:", w["pts"].sum())


if __name__ == "__main__":
    main()
