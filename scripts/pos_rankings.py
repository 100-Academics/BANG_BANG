"""Dynamic positional player rankings and sanity check against 2026-10-12 baseline.

Usage:
  uv run python scripts/pos_rankings.py [season] [asof] [--sort totals|per_game] [--top N]

Defaults:
  season = 2026-27
  asof   = today (or latest game date + 1 day if omitted)
  --sort = totals (options: totals, per_game)
  --top  = 10
"""

from __future__ import annotations

import datetime
import sys
from pathlib import Path

import polars as pl

from bang_bang.baselines.injuries import build_injury_report
from bang_bang.baselines.player_baselines import fit_minutes_model, predict_per36_decay
from bang_bang.baselines.position_rankings import compute_position_rankings
from bang_bang.data.build import build_games, build_player_games
from bang_bang.data.fetch import RAW_DIR, fetch_injuries, fetch_player_positions
from bang_bang.data.filters import (
    available_seasons,
    filter_nba_games,
    nba_team_ids,
    team_scheduled_games_in_window,
)
from bang_bang.data.positions import POSITIONS, PRESEASON_BASELINE_DATE

PRED_DIR = RAW_DIR.parent / "predictions"


def _reg_season(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("game_id").str.starts_with("002"))


def main(
    season: str = "2026-27",
    asof: datetime.date | None = None,
    sort_mode: str = "totals",
    top_n: int = 10,
    refresh_ir: bool = False,
) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    sched = pl.read_parquet(RAW_DIR / f"{season}_schedule.parquet")
    nba_ids = nba_team_ids(sched)

    games = filter_nba_games(_reg_season(build_games(season)), nba_ids)
    pg_all = _reg_season(build_player_games(season)).filter(pl.col("team_id").is_in(list(nba_ids)))
    positions_df = fetch_player_positions(season)

    if asof is None:
        max_d = games["game_date"].max()
        asof = max_d + datetime.timedelta(days=1) if max_d else datetime.date.today()

    pg_asof = pg_all.filter(pl.col("game_date") < asof)
    inj_raw = fetch_injuries(season, refresh=refresh_ir)
    inj_report = build_injury_report(
        injuries_df=inj_raw,
        games=games,
        player_games=pg_asof,
        positions_df=positions_df,
        schedule=sched,
        asof=asof,
    )
    train_frames = [
        _reg_season(build_player_games(s))
        for s in available_seasons()
        if s < season
    ]
    train_frames.append(pg_asof)
    minutes_model = fit_minutes_model(train_frames, cutoff_date=asof)

    end_d = asof + datetime.timedelta(days=30)
    team_games_map = team_scheduled_games_in_window(sched, asof, end_d, nba_ids)
    pred_decay = predict_per36_decay(
        pg_asof,
        asof,
        half_life=28.0,
        minutes_model=minutes_model,
        horizon_days=30.0,
        team_games_map=team_games_map,
    )

    res = compute_position_rankings(
        games=games,
        player_games=pg_asof,
        positions_df=positions_df,
        asof=asof,
        pred_decay=pred_decay,
        top_n=top_n,
        sort_by=sort_mode,
        injury_report=inj_report,
        team_games_map=team_games_map,
    )

    res.rankings.write_parquet(PRED_DIR / f"{season}_position_rankings.parquet")
    res.cross_position.write_parquet(PRED_DIR / f"{season}_position_cross.parquet")
    res.baseline_diff.write_parquet(PRED_DIR / f"{season}_position_baseline_diff.parquet")

    rank_col = "rank_per_game" if sort_mode == "per_game" else "rank_totals"
    mode_label = "Per-Game Value (when active)" if sort_mode == "per_game" else "Totals + 30d Form/Availability"
    print(f"BANG_BANG Positional Rankings | season={season} asof={asof} (baseline={PRESEASON_BASELINE_DATE}) | sort={mode_label}")

    for pos in POSITIONS:
        pos_df = res.rankings.filter(pl.col("position") == pos).sort(rank_col)
        print(f"\n=== {pos} (Active Top {top_n}) ===")
        for r in pos_df.head(top_n).iter_rows(named=True):
            b_rank = r["preseason_rank"]
            if b_rank is not None and r["preseason_pos"] == pos:
                delta = b_rank - r[rank_col]
                d_str = f"base#{b_rank} ({delta:+d})" if delta != 0 else f"base#{b_rank} (0)"
            elif b_rank is not None:
                d_str = f"base:{r['preseason_pos']}#{b_rank}"
            else:
                d_str = "NEW"
            flag_str = f" [{r['flags']}]" if r["flags"] else ""
            sec_str = f" | alt: {r['secondary_grades']}" if r["secondary_grades"] else ""
            print(
                f"  {r[rank_col]:2d}. {r['player_name']:24s} {r['team_abbrev']:3s} [{r['eligible_positions']:8s}] "
                f"gp={r['gp']:2d}/{r['team_gp']:2d} mpg={r['mpg']:4.1f}(l5:{r['mpg5']:4.1f}) "
                f"{r['ppg']:4.1f}/{r['rpg']:4.1f}/{r['apg']:4.1f} | "
                f"totZ={r['totals_grade']:+.2f}(#{r['rank_totals']:2d}) "
                f"pgZ={r['per_game_grade']:+.2f}(#{r['rank_per_game']:2d}) | {d_str}{flag_str}{sec_str}"
            )

        diff_df = res.baseline_diff.filter((pl.col("position") == pos) & (~pl.col("in_active_top_n")))
        if len(diff_df) > 0:
            print(f"  Dropped / Unranked from {PRESEASON_BASELINE_DATE} {pos} baseline:")
            for d in diff_df.iter_rows(named=True):
                print(
                    f"    - #{d['preseason_rank']:2d} {d['player_name']:24s} "
                    f"gp={d['gp']:2d}/{d['team_gp']:2d} ppg={d['ppg']:4.1f} -> {d['status']}"
                )

    multi_top = res.cross_position.filter(pl.col("secondary_elig_rank_totals") <= top_n).sort(
        ["secondary_pos", "secondary_elig_rank_totals"]
    )
    if len(multi_top) > 0:
        print(f"\n=== Multi-Position Cross-Grades (would grade Top {top_n} at secondary position) ===")
        for r in multi_top.iter_rows(named=True):
            print(
                f"  {r['player_name']:24s} [{r['eligible_positions']:8s}] primary={r['primary_pos']}#{r['primary_rank']:2d} "
                f"-> at {r['secondary_pos']}: #{r['secondary_elig_rank_totals']:2d} totZ={r['secondary_totals_grade']:+.2f} "
                f"(pg#{r['secondary_elig_rank_pg']:2d} pgZ={r['secondary_per_game_grade']:+.2f})"
            )


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sort_mode = "totals"
    top_n = 10
    refresh_ir = "--refresh-ir" in sys.argv[1:]
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--sort" and i + 1 < len(sys.argv):
            sort_mode = sys.argv[i + 1]
            i += 2
            continue
        if sys.argv[i] == "--top" and i + 1 < len(sys.argv):
            top_n = int(sys.argv[i + 1])
            i += 2
            continue
        i += 1
    season_arg = args[0] if len(args) > 0 else "2026-27"
    asof_arg = datetime.date.fromisoformat(args[1]) if len(args) > 1 else None
    main(season=season_arg, asof=asof_arg, sort_mode=sort_mode, top_n=top_n, refresh_ir=refresh_ir)
