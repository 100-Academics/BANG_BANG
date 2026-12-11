"""Injury report enrichment, games-missed tracking, OFS detection, and return timelines."""

from __future__ import annotations

import datetime
import re
from difflib import get_close_matches

import polars as pl

from bang_bang.data.positions import (
    PRESEASON_BASELINE_2026_10_12,
    match_baseline_players,
    normalize_name,
    resolve_player_positions,
)

_OFS_PHRASES = (
    "out for the season",
    "season-ending",
    "miss the remainder of the",
    "miss the rest of the",
    "expected to miss the 20",
)


def _is_reg_season_expr() -> pl.Expr:
    return ~(
        pl.col("game_id").cast(pl.String).str.starts_with("001")
        | pl.col("game_id").cast(pl.String).str.starts_with("003")
    )


def _detect_ofs(fantasy_status: str, return_date: datetime.date | None, season_end: datetime.date, comment: str) -> bool:
    if (fantasy_status or "").upper() == "OFS":
        return True
    if return_date is not None and return_date > season_end:
        return True
    c = (comment or "").lower()
    if "not season-ending" in c:
        return False
    return any(p in c for p in _OFS_PHRASES)


def _match_player_id(
    name: str,
    by_norm: dict[str, dict],
    norm_keys: list[str],
) -> dict | None:
    norm = normalize_name(name)
    if norm in by_norm:
        return by_norm[norm]
    close = get_close_matches(norm, norm_keys, n=1, cutoff=0.84)
    return by_norm[close[0]] if close else None


def _format_injury(inj_type: str, detail: str, side: str) -> str:
    skip = {"none", "not specified"}
    parts = [p for p in (side, inj_type, detail) if p and p.strip().lower() not in skip]
    return " ".join(parts) if parts else "Undisclosed"


def build_injury_report(
    injuries_df: pl.DataFrame,
    games: pl.DataFrame,
    player_games: pl.DataFrame,
    positions_df: pl.DataFrame,
    schedule: pl.DataFrame,
    asof: datetime.date,
    horizon_days: int = 30,
    baseline: dict[str, tuple[str, ...]] = PRESEASON_BASELINE_2026_10_12,
) -> pl.DataFrame:
    """Enrich raw IR rows with games missed, OFS flag, position, and return timeline."""
    reg_games = games.filter(_is_reg_season_expr() & (pl.col("game_date") < asof))
    reg_pg = player_games.filter(_is_reg_season_expr() & (pl.col("game_date") < asof))
    reg_sched = schedule.filter(_is_reg_season_expr())
    if len(reg_sched) > 0:
        reg_sched = reg_sched.filter((pl.col("home_team_id") > 0) & (pl.col("away_team_id") > 0))
        season_end = reg_sched["game_date"].max()
    else:
        season_end = datetime.date(asof.year + (1 if asof.month >= 8 else 0), 4, 15)

    # Played dates per team before asof
    played_dates: dict[int, list[datetime.date]] = {}
    for r in reg_games.select(["home_team_id", "away_team_id", "game_date"]).iter_rows(named=True):
        d = r["game_date"]
        played_dates.setdefault(int(r["home_team_id"]), []).append(d)
        played_dates.setdefault(int(r["away_team_id"]), []).append(d)

    # Future scheduled dates per team from asof onward
    future_dates: dict[int, list[datetime.date]] = {}
    for r in reg_sched.filter(pl.col("game_date") >= asof).select(
        ["home_team_id", "away_team_id", "game_date"]
    ).iter_rows(named=True):
        d = r["game_date"]
        future_dates.setdefault(int(r["home_team_id"]), []).append(d)
        future_dates.setdefault(int(r["away_team_id"]), []).append(d)
    for tid in future_dates:
        future_dates[tid].sort()

    # Player regular-season logs summary before asof
    pg_agg = reg_pg.sort("game_date").group_by("player_id").agg(
        pl.len().alias("gp"),
        pl.col("game_date").max().alias("last_played"),
        pl.col("min").sum().alias("tot_min"),
        pl.col("reb").sum().alias("tot_reb"),
        pl.col("ast").sum().alias("tot_ast"),
        pl.col("blk").sum().alias("tot_blk"),
        pl.col("pts").mean().alias("ppg"),
    )
    pg_map = {int(r["player_id"]): r for r in pg_agg.iter_rows(named=True)}

    by_norm: dict[str, dict] = {}
    for r in positions_df.iter_rows(named=True):
        by_norm.setdefault(normalize_name(str(r["player_name"])), r)
    norm_keys = list(by_norm.keys())

    baseline_map = match_baseline_players(positions_df, baseline)
    horizon_end = asof + datetime.timedelta(days=horizon_days)

    rows: list[dict] = []
    for inj in injuries_df.iter_rows(named=True):
        raw_name = str(inj["player_name"])
        meta = _match_player_id(raw_name, by_norm, norm_keys)
        pid = int(meta["player_id"]) if meta else None
        tid = int(meta["team_id"]) if meta and meta.get("team_id") else 0
        team_abbrev = str(meta.get("team_abbrev") or "") if meta else ""

        st = pg_map.get(pid) if pid is not None else None
        gp = int(st["gp"]) if st else 0
        last_played = st["last_played"] if st else None
        ppg = round(float(st["ppg"]), 1) if st else 0.0

        tdates = played_dates.get(tid, [])
        team_gp = len(tdates)
        games_missed_total = max(team_gp - gp, 0) if team_gp > 0 else 0
        if last_played is not None:
            missed_streak = sum(1 for d in tdates if d > last_played)
        else:
            missed_streak = team_gp

        b_entry = baseline_map.get(pid) if pid is not None else None
        b_pos = b_entry.position if b_entry else None
        b_tag = f"{b_entry.position}#{b_entry.preseason_rank}" if b_entry else ""

        if meta:
            tot_min = max(float(st["tot_min"]), 1.0) if st else 1.0
            ast36 = (float(st["tot_ast"]) / tot_min * 36.0) if st else 0.0
            reb36 = (float(st["tot_reb"]) / tot_min * 36.0) if st else 0.0
            blk36 = (float(st["tot_blk"]) / tot_min * 36.0) if st else 0.0
            ppos, elig = resolve_player_positions(
                str(meta["player_name"]),
                meta.get("raw_position"),
                meta.get("height"),
                ast36=ast36,
                reb36=reb36,
                blk36=blk36,
                baseline_position=b_pos,
            )
            pos_str = ppos
            elig_str = "/".join(elig)
        else:
            pos_str = ""
            elig_str = ""

        ret_d: datetime.date | None = inj["return_date"]
        fstatus = str(inj["fantasy_status"] or "")
        comment = str(inj["comment"] or "")
        ofs = _detect_ofs(fstatus, ret_d, season_end, comment)
        days_until_return = (ret_d - asof).days if ret_d is not None else None

        f_dates = [d for d in future_dates.get(tid, []) if d < horizon_end]
        sched_window_games = len(f_dates)
        if ofs:
            est_missed_window = sched_window_games
            avail_pct = 0.0
        elif ret_d is not None:
            est_missed_window = sum(1 for d in f_dates if d < ret_d)
            avail_pct = round(max(sched_window_games - est_missed_window, 0) / sched_window_games, 3) if sched_window_games else 0.0
        else:
            est_missed_window = None
            avail_pct = 0.85 if fstatus == "GTD" else (0.5 if fstatus == "OUT" else 1.0)

        rows.append({
            "player_id": pid,
            "player_name": str(meta["player_name"]) if meta else raw_name,
            "team_abbrev": team_abbrev or str(inj["espn_team"]),
            "primary_pos": pos_str,
            "eligible_positions": elig_str,
            "baseline_tag": b_tag,
            "status": str(inj["status"] or ""),
            "fantasy_status": "OFS" if ofs else fstatus,
            "out_for_season": ofs,
            "injury": _format_injury(str(inj["injury_type"] or ""), str(inj["injury_detail"] or ""), str(inj["injury_side"] or "")),
            "gp": gp,
            "team_gp": team_gp,
            "games_missed_total": games_missed_total,
            "missed_streak": missed_streak,
            "last_played": last_played,
            "return_date": ret_d,
            "days_until_return": days_until_return,
            "sched_window_games": sched_window_games,
            "est_missed_window": est_missed_window,
            "future_avail_pct": avail_pct,
            "ppg": ppg,
            "comment": re.sub(r"\s+", " ", comment).strip(),
        })

    if not rows:
        return pl.DataFrame(schema={
            "player_id": pl.Int64, "player_name": pl.String, "team_abbrev": pl.String,
            "primary_pos": pl.String, "eligible_positions": pl.String, "baseline_tag": pl.String,
            "status": pl.String, "fantasy_status": pl.String, "out_for_season": pl.Boolean,
            "injury": pl.String, "gp": pl.Int64, "team_gp": pl.Int64,
            "games_missed_total": pl.Int64, "missed_streak": pl.Int64,
            "last_played": pl.Date, "return_date": pl.Date, "days_until_return": pl.Int64,
            "sched_window_games": pl.Int64, "est_missed_window": pl.Int64,
            "future_avail_pct": pl.Float64, "ppg": pl.Float64, "comment": pl.String,
        })

    # Order: OFS first, then OUT, then GTD; within each, baseline stars & missed games desc
    priority = pl.when(pl.col("out_for_season")).then(0).when(pl.col("fantasy_status") == "OUT").then(1).otherwise(2)
    return (
        pl.DataFrame(rows)
        .with_columns(priority.alias("_prio"))
        .sort(["_prio", "games_missed_total", "player_name"], descending=[False, True, False])
        .drop("_prio")
    )
