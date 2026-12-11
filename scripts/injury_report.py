"""Display NBA Injury / IR Report with return dates, games missed, OFS, and 30d availability.

Usage:
  uv run python scripts/injury_report.py [season] [asof] [--refresh] [--pos PG|SG|SF|PF|C] [--team ABC] [--ofs-only]
"""

from __future__ import annotations

import datetime
import sys

import polars as pl

from bang_bang.baselines.injuries import build_injury_report
from bang_bang.data.build import build_games, build_player_games
from bang_bang.data.fetch import RAW_DIR, fetch_injuries, fetch_player_positions
from bang_bang.data.filters import filter_nba_games, nba_team_ids

PRED_DIR = RAW_DIR.parent / "predictions"


def _reg_season(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("game_id").str.starts_with("002"))


def _print_rows(rows: list[dict], show_comment: bool = False) -> None:
    for r in rows:
        ret = str(r["return_date"]) if r["return_date"] else "TBD"
        dur = f"({r['days_until_return']:+d}d)" if r["days_until_return"] is not None else ""
        est_m = (
            f"miss30d={r['est_missed_window']}/{r['sched_window_games']}"
            if r["est_missed_window"] is not None
            else f"sched30d={r['sched_window_games']}"
        )
        base = f"[{r['baseline_tag']}]" if r["baseline_tag"] else ""
        pos = r["eligible_positions"] or r["primary_pos"] or "?"
        print(
            f"  {r['player_name']:24s} {r['team_abbrev']:3s} {pos:8s} {base:6s} | "
            f"{r['fantasy_status']:3s} {r['injury']:26s} | "
            f"gp={r['gp']:2d}/{r['team_gp']:2d} missed={r['games_missed_total']:2d} (strk:{r['missed_streak']:2d}) | "
            f"ret={ret:10s}{dur:6s} {est_m} avail30d={r['future_avail_pct']:.0%}"
        )
        if show_comment and r["comment"]:
            print(f"      -> {r['comment']}")


def main(
    season: str = "2026-27",
    asof: datetime.date | None = None,
    refresh: bool = False,
    pos_filter: str | None = None,
    team_filter: str | None = None,
    ofs_only: bool = False,
) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    sched = pl.read_parquet(RAW_DIR / f"{season}_schedule.parquet")
    nba_ids = nba_team_ids(sched)
    games = filter_nba_games(_reg_season(build_games(season)), nba_ids)
    pg_all = _reg_season(build_player_games(season)).filter(pl.col("team_id").is_in(list(nba_ids)))
    positions_df = fetch_player_positions(season)
    inj_raw = fetch_injuries(season, refresh=refresh)

    if asof is None:
        max_d = games["game_date"].max()
        asof = max_d + datetime.timedelta(days=1) if max_d else datetime.date.today()

    pg_asof = pg_all.filter(pl.col("game_date") < asof)
    report = build_injury_report(
        injuries_df=inj_raw,
        games=games,
        player_games=pg_asof,
        positions_df=positions_df,
        schedule=sched,
        asof=asof,
        horizon_days=30,
    )
    report.write_parquet(PRED_DIR / f"{season}_injury_report.parquet")

    view = report
    if pos_filter:
        p = pos_filter.upper()
        view = view.filter(pl.col("eligible_positions").str.contains(p))
    if team_filter:
        t = team_filter.upper()
        view = view.filter(pl.col("team_abbrev").str.to_uppercase() == t)
    if ofs_only:
        view = view.filter(pl.col("out_for_season"))

    n_ofs = int(view.filter(pl.col("out_for_season")).height)
    n_out = int(view.filter((~pl.col("out_for_season")) & (pl.col("fantasy_status") == "OUT")).height)
    n_gtd = int(view.filter(pl.col("fantasy_status") == "GTD").height)
    print(f"BANG_BANG Injury Report | season={season} asof={asof} | total={len(view)} (OFS={n_ofs}, OUT={n_out}, GTD={n_gtd})")

    ofs_rows = view.filter(pl.col("out_for_season")).to_dicts()
    print(f"\n=== Out For Season ({len(ofs_rows)}) ===")
    if ofs_rows:
        _print_rows(ofs_rows, show_comment=True)
    else:
        print("  (none)")

    if ofs_only:
        return

    base_ir = view.filter((~pl.col("out_for_season")) & (pl.col("baseline_tag") != "")).to_dicts()
    print(f"\n=== 2026-10-12 Baseline Notables on IR ({len(base_ir)}) ===")
    if base_ir:
        _print_rows(base_ir, show_comment=True)
    else:
        print("  (none)")

    other_out = view.filter(
        (~pl.col("out_for_season")) & (pl.col("baseline_tag") == "") & (pl.col("fantasy_status") == "OUT")
    ).to_dicts()
    print(f"\n=== Other OUT Players ({len(other_out)}) ===")
    _print_rows(other_out, show_comment=False)

    gtd_rows = view.filter(
        (~pl.col("out_for_season")) & (pl.col("baseline_tag") == "") & (pl.col("fantasy_status") == "GTD")
    ).to_dicts()
    print(f"\n=== Other Day-To-Day / GTD ({len(gtd_rows)}) ===")
    _print_rows(gtd_rows, show_comment=False)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    refresh = "--refresh" in sys.argv[1:]
    ofs_only = "--ofs-only" in sys.argv[1:]
    pos_f = None
    team_f = None
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--pos" and i + 1 < len(sys.argv):
            pos_f = sys.argv[i + 1]
            i += 2
            continue
        if sys.argv[i] == "--team" and i + 1 < len(sys.argv):
            team_f = sys.argv[i + 1]
            i += 2
            continue
        i += 1
    season_arg = args[0] if len(args) > 0 else "2026-27"
    asof_arg = datetime.date.fromisoformat(args[1]) if len(args) > 1 else None
    main(
        season=season_arg,
        asof=asof_arg,
        refresh=refresh,
        pos_filter=pos_f,
        team_filter=team_f,
        ofs_only=ofs_only,
    )
