"""Dynamic multi-position player grading and Top-10 updater.

Updates the 2026-10-12 preseason positional baseline using live/historical
box scores and `per36_decay` projections:
  - Fantasy-style active gating: players currently out / on IR (missed recent
    team games or 0 GP) are unranked and surfaced in the Dropped / Out report.
  - Dual position-relative grading:
      * `totals_grade`: actual season totals + projected 30-day output (punishes
        missed games, benching, and reduced minutes).
      * `per_game_grade`: 50/50 blend of season per-game and 21-day decay form
        (measures value when active; drops on bad form or minutes cuts).
  - Multi-position support: players rank in their natural `primary_pos`, carry
    cross-position tags (e.g. `SF/PF`), and are graded at every eligible position.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass

import polars as pl

from bang_bang.data.positions import (
    POSITIONS,
    PRESEASON_BASELINE_2026_10_12,
    BaselineEntry,
    match_baseline_players,
    resolve_player_positions,
)

# Position-specific basketball category weights for z-score grading.
POS_WEIGHTS: dict[str, dict[str, float]] = {
    "PG": {"pts": 2.8, "reb": 0.9, "ast": 1.9, "stl": 0.60, "blk": 0.35, "ts_imp": 0.60, "tov": -0.25, "min": 0.8},
    "SG": {"pts": 2.9, "reb": 1.0, "ast": 1.3, "stl": 0.65, "blk": 0.45, "ts_imp": 0.70, "tov": -0.25, "min": 0.8},
    "SF": {"pts": 2.8, "reb": 1.2, "ast": 1.2, "stl": 0.65, "blk": 0.55, "ts_imp": 0.65, "tov": -0.25, "min": 0.8},
    "PF": {"pts": 2.7, "reb": 1.5, "ast": 1.1, "stl": 0.55, "blk": 0.85, "ts_imp": 0.60, "tov": -0.25, "min": 0.8},
    "C": {"pts": 2.6, "reb": 1.7, "ast": 1.1, "stl": 0.45, "blk": 1.05, "ts_imp": 0.60, "tov": -0.25, "min": 0.8},
}

_CATS = ("pts", "reb", "ast", "stl", "blk", "ts_imp", "tov", "min")
_Z_CLIP = 3.0


@dataclass
class PositionRankingResult:
    """Structured output from `compute_position_rankings`."""

    asof: datetime.date
    rankings: pl.DataFrame
    cross_position: pl.DataFrame
    baseline_diff: pl.DataFrame


def _filter_reg_season(df: pl.DataFrame) -> pl.DataFrame:
    if "game_id" not in df.columns or len(df) == 0:
        return df
    return df.filter(
        ~(
            pl.col("game_id").cast(pl.String).str.starts_with("001")
            | pl.col("game_id").cast(pl.String).str.starts_with("003")
        )
    )


def _team_schedule_dates(games: pl.DataFrame) -> dict[int, list[datetime.date]]:
    team_dates: dict[int, list[datetime.date]] = {}
    for r in games.select(["home_team_id", "away_team_id", "game_date"]).iter_rows(named=True):
        d = r["game_date"]
        team_dates.setdefault(int(r["home_team_id"]), []).append(d)
        team_dates.setdefault(int(r["away_team_id"]), []).append(d)
    for tid in team_dates:
        team_dates[tid].sort()
    return team_dates


def _compute_weighted_z(
    records: list[dict],
    pos: str,
    vec_key: str,
    min_pool_gp: int,
    min_pool_mpg: float,
) -> dict[int, float]:
    """Compute position-relative weighted z-scores for `pos`."""
    elig_active = [r for r in records if r["active"] and pos in r["eligible"]]
    if not elig_active:
        return {}
    max_gp = max(r["gp"] for r in elig_active)
    eff_min_gp = min(min_pool_gp, max_gp)
    pool = [r for r in elig_active if r["gp"] >= eff_min_gp and r["mpg"] >= min_pool_mpg]
    if len(pool) < 2:
        pool = elig_active

    wmap = POS_WEIGHTS[pos]
    wsum = sum(abs(v) for v in wmap.values())
    stats: dict[str, tuple[float, float]] = {}
    for cat in _CATS:
        vals = [r[vec_key][cat] for r in pool]
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        sd = max(var ** 0.5, 1e-6)
        stats[cat] = (mu, sd)

    out: dict[int, float] = {}
    for r in elig_active:
        score = sum(
            wmap[c] * max(-_Z_CLIP, min(_Z_CLIP, (r[vec_key][c] - stats[c][0]) / stats[c][1]))
            for c in _CATS
        ) / wsum
        out[r["player_id"]] = score
    return out


def _detect_flags(
    gp: int,
    mpg: float,
    mpg5: float,
    season_z: float,
    recent_z: float,
) -> list[str]:
    flags: list[str] = []
    if gp >= 6:
        min_delta = mpg5 - mpg
        if (min_delta <= -5.0 and mpg5 < 25.0) or (min_delta <= -4.0 and mpg5 <= 0.72 * max(mpg, 1.0)):
            flags.append("BENCHED/MIN_DROP")
        if (recent_z - season_z) <= -0.45:
            flags.append("COLD_FORM")
    return flags


def compute_position_rankings(
    games: pl.DataFrame,
    player_games: pl.DataFrame,
    positions_df: pl.DataFrame,
    asof: datetime.date,
    pred_decay: pl.DataFrame | None = None,
    baseline: dict[str, tuple[str, ...]] = PRESEASON_BASELINE_2026_10_12,
    min_missed_games: int = 3,
    min_absent_days: int = 7,
    min_pool_gp: int = 5,
    min_pool_mpg: float = 16.0,
    decay_half_life: float = 21.0,
    top_n: int = 10,
    sort_by: str = "totals",
    injury_report: pl.DataFrame | None = None,
    team_games_map: dict[int, int] | None = None,
) -> PositionRankingResult:
    """Rank active NBA players by position and diff against the preseason baseline."""
    reg_games = _filter_reg_season(games).filter(pl.col("game_date") < asof)
    reg_pg = _filter_reg_season(player_games).filter(pl.col("game_date") < asof)

    team_dates = _team_schedule_dates(reg_games)
    baseline_map: dict[int, BaselineEntry] = match_baseline_players(positions_df, baseline)

    dec_map: dict[int, dict] = {}
    if pred_decay is not None and len(pred_decay) > 0:
        dec_map = {int(r["player_id"]): r for r in pred_decay.iter_rows(named=True)}

    inj_map: dict[int, dict] = {}
    if injury_report is not None and len(injury_report) > 0:
        for ir in injury_report.iter_rows(named=True):
            if ir.get("player_id") is not None:
                inj_map[int(ir["player_id"])] = ir

    by_player: dict[int, list[dict]] = {}
    for r in reg_pg.sort("game_date").iter_rows(named=True):
        by_player.setdefault(int(r["player_id"]), []).append(r)

    tot_fga = float(reg_pg["fga"].sum()) if len(reg_pg) else 0.0
    tot_fta = float(reg_pg["fta"].sum()) if len(reg_pg) else 0.0
    tot_pts = float(reg_pg["pts"].sum()) if len(reg_pg) else 0.0
    league_ts = tot_pts / max(2.0 * (tot_fga + 0.44 * tot_fta), 1.0) if len(reg_pg) else 0.57

    pos_meta = {int(r["player_id"]): r for r in positions_df.iter_rows(named=True)}
    all_pids = sorted(set(by_player.keys()) | set(baseline_map.keys()))

    records: list[dict] = []
    for pid in all_pids:
        meta = pos_meta.get(pid, {})
        rows = by_player.get(pid, [])
        pname = str(meta.get("player_name") or (rows[-1]["player_name"] if rows else baseline_map[pid].player_name))
        raw_pos = meta.get("raw_position")
        height = meta.get("height")
        tid = int(meta["team_id"]) if meta.get("team_id") else (int(rows[-1]["team_id"]) if rows else 0)
        team_abbrev = str(meta.get("team_abbrev") or (rows[-1]["team_abbrev"] if rows else ""))
        tdates = team_dates.get(tid, [])
        team_gp = len(tdates)
        b_entry = baseline_map.get(pid)
        b_pos = b_entry.position if b_entry else None

        ir_row = inj_map.get(pid)

        gp = len(rows)
        if gp == 0:
            ppos, elig = resolve_player_positions(pname, raw_pos, height, baseline_position=b_pos)
            status_str = _format_out_status(ir_row, None, team_gp)
            records.append({
                "player_id": pid,
                "player_name": pname,
                "team_abbrev": team_abbrev,
                "raw_position": raw_pos or "",
                "primary_pos": ppos,
                "eligible": elig,
                "gp": 0,
                "team_gp": team_gp,
                "active": False,
                "status": status_str,
                "future_avail_pct": float(ir_row["future_avail_pct"]) if ir_row else 0.0,
                "mpg": 0.0,
                "mpg5": 0.0,
                "ppg": 0.0,
                "rpg": 0.0,
                "apg": 0.0,
                "spg": 0.0,
                "bpg": 0.0,
            })
            continue

        last_d = rows[-1]["game_date"]
        missed_recent = sum(1 for d in tdates if d > last_d)
        days_absent = (asof - last_d).days
        ir_out = bool(ir_row and (ir_row.get("out_for_season") or ir_row.get("fantasy_status") == "OUT"))
        active = not ir_out and not (missed_recent >= min_missed_games and days_absent >= min_absent_days)
        status = "ACTIVE" if active else _format_out_status(ir_row, last_d, missed_recent)

        tot_min = sum(float(r["min"]) for r in rows)
        mpg = tot_min / gp
        mpg5 = sum(float(r["min"]) for r in rows[-5:]) / min(gp, 5)

        wt = 0.0
        s_stats = {c: 0.0 for c in _CATS}
        d_stats = {c: 0.0 for c in _CATS}
        for r in rows:
            age_d = max((asof - r["game_date"]).days, 0)
            w = 0.5 ** (age_d / decay_half_life)
            wt += w
            ts_imp = float(r["pts"]) - 2.0 * league_ts * (float(r["fga"]) + 0.44 * float(r["fta"]))
            vals = {
                "pts": float(r["pts"]),
                "reb": float(r["reb"]),
                "ast": float(r["ast"]),
                "stl": float(r["stl"]),
                "blk": float(r["blk"]),
                "ts_imp": ts_imp,
                "tov": float(r["tov"]),
                "min": float(r["min"]),
            }
            for c, v in vals.items():
                s_stats[c] += v
                d_stats[c] += w * v

        season_pg = {c: s_stats[c] / gp for c in _CATS}
        recent_pg = {c: d_stats[c] / max(wt, 1e-6) for c in _CATS}
        pg_blend = {c: 0.5 * season_pg[c] + 0.5 * recent_pg[c] for c in _CATS}

        ast36 = s_stats["ast"] / max(tot_min, 1.0) * 36.0
        reb36 = s_stats["reb"] / max(tot_min, 1.0) * 36.0
        blk36 = s_stats["blk"] / max(tot_min, 1.0) * 36.0
        ppos, elig = resolve_player_positions(
            pname, raw_pos, height, ast36=ast36, reb36=reb36, blk36=blk36, baseline_position=b_pos
        )

        avail = float(ir_row["future_avail_pct"]) if ir_row else 1.0
        sched_g = float(team_games_map[tid]) if (team_games_map and tid in team_games_map) else 13.6
        est_fut_g = sched_g * avail
        dm = dec_map.get(pid)
        scale_fallback = sched_g * min(gp / 8.0, 1.0)
        tot_vec = {
            "pts": s_stats["pts"] + (float(dm["pred_pts"]) if dm else pg_blend["pts"] * scale_fallback) * avail,
            "reb": s_stats["reb"] + (float(dm["pred_reb"]) if dm else pg_blend["reb"] * scale_fallback) * avail,
            "ast": s_stats["ast"] + (float(dm["pred_ast"]) if dm else pg_blend["ast"] * scale_fallback) * avail,
            "stl": s_stats["stl"] + (float(dm["pred_stl"]) if dm else pg_blend["stl"] * scale_fallback) * avail,
            "blk": s_stats["blk"] + (float(dm["pred_blk"]) if dm else pg_blend["blk"] * scale_fallback) * avail,
            "ts_imp": s_stats["ts_imp"] + pg_blend["ts_imp"] * est_fut_g,
            "tov": s_stats["tov"] + pg_blend["tov"] * est_fut_g,
            "min": s_stats["min"] + mpg5 * est_fut_g,
        }

        records.append({
            "player_id": pid,
            "player_name": pname,
            "team_abbrev": team_abbrev,
            "raw_position": raw_pos or "",
            "primary_pos": ppos,
            "eligible": elig,
            "gp": gp,
            "team_gp": team_gp,
            "active": active,
            "status": status,
            "future_avail_pct": float(ir_row["future_avail_pct"]) if ir_row else 1.0,
            "mpg": mpg,
            "mpg5": mpg5,
            "ppg": season_pg["pts"],
            "rpg": season_pg["reb"],
            "apg": season_pg["ast"],
            "spg": season_pg["stl"],
            "bpg": season_pg["blk"],
            "season_pg": season_pg,
            "recent_pg": recent_pg,
            "pg_blend": pg_blend,
            "tot_vec": tot_vec,
        })

    # Grade active players across EVERY eligible position
    z_tot_by_pos: dict[str, dict[int, float]] = {}
    z_pg_by_pos: dict[str, dict[int, float]] = {}
    z_season_by_pos: dict[str, dict[int, float]] = {}
    z_recent_by_pos: dict[str, dict[int, float]] = {}
    hypothetical_tot_rank: dict[str, dict[int, int]] = {}
    hypothetical_pg_rank: dict[str, dict[int, int]] = {}

    for pos in POSITIONS:
        z_tot_by_pos[pos] = _compute_weighted_z(records, pos, "tot_vec", min_pool_gp, min_pool_mpg)
        z_pg_by_pos[pos] = _compute_weighted_z(records, pos, "pg_blend", min_pool_gp, min_pool_mpg)
        z_season_by_pos[pos] = _compute_weighted_z(records, pos, "season_pg", min_pool_gp, min_pool_mpg)
        z_recent_by_pos[pos] = _compute_weighted_z(records, pos, "recent_pg", min_pool_gp, min_pool_mpg)

        elig_pids = list(z_tot_by_pos[pos].keys())
        tot_sorted = sorted(elig_pids, key=lambda p: z_tot_by_pos[pos][p], reverse=True)
        pg_sorted = sorted(elig_pids, key=lambda p: z_pg_by_pos[pos][p], reverse=True)
        hypothetical_tot_rank[pos] = {p: i + 1 for i, p in enumerate(tot_sorted)}
        hypothetical_pg_rank[pos] = {p: i + 1 for i, p in enumerate(pg_sorted)}

    # Build primary-position rankings + cross-position visibility + baseline diff
    ranking_rows: list[dict] = []
    cross_rows: list[dict] = []
    diff_rows: list[dict] = []
    rec_by_id = {r["player_id"]: r for r in records}

    for pos in POSITIONS:
        prim_active = [r for r in records if r["active"] and r["primary_pos"] == pos]
        prim_tot_sorted = sorted(prim_active, key=lambda r: z_tot_by_pos[pos][r["player_id"]], reverse=True)
        prim_pg_sorted = sorted(prim_active, key=lambda r: z_pg_by_pos[pos][r["player_id"]], reverse=True)
        pg_rank_map = {r["player_id"]: i + 1 for i, r in enumerate(prim_pg_sorted)}
        tot_rank_map = {r["player_id"]: i + 1 for i, r in enumerate(prim_tot_sorted)}

        for r in prim_tot_sorted:
            pid = r["player_id"]
            b = baseline_map.get(pid)
            flags = _detect_flags(
                r["gp"],
                r["mpg"],
                r["mpg5"],
                z_season_by_pos[pos][pid],
                z_recent_by_pos[pos][pid],
            )
            tot_r = tot_rank_map[pid]
            pg_r = pg_rank_map[pid]
            b_rank = b.preseason_rank if (b and b.position == pos) else None
            rank_delta = (b_rank - tot_r) if b_rank is not None else None
            sec_notes = [
                f"{ep}#{hypothetical_tot_rank[ep][pid]}({z_tot_by_pos[ep][pid]:+.2f})"
                for ep in r["eligible"]
                if ep != pos and pid in hypothetical_tot_rank[ep]
            ]
            ranking_rows.append({
                "position": pos,
                "rank_totals": tot_r,
                "rank_per_game": pg_r,
                "player_id": pid,
                "player_name": r["player_name"],
                "team_abbrev": r["team_abbrev"],
                "eligible_positions": "/".join(r["eligible"]),
                "gp": r["gp"],
                "team_gp": r["team_gp"],
                "mpg": round(r["mpg"], 1),
                "mpg5": round(r["mpg5"], 1),
                "ppg": round(r["ppg"], 1),
                "rpg": round(r["rpg"], 1),
                "apg": round(r["apg"], 1),
                "spg": round(r["spg"], 1),
                "bpg": round(r["bpg"], 1),
                "totals_grade": round(z_tot_by_pos[pos][pid], 3),
                "per_game_grade": round(z_pg_by_pos[pos][pid], 3),
                "preseason_pos": b.position if b else None,
                "preseason_rank": b.preseason_rank if b else None,
                "rank_delta": rank_delta,
                "future_avail_pct": r["future_avail_pct"],
                "flags": ",".join(flags),
                "secondary_grades": ", ".join(sec_notes),
            })

            if len(r["eligible"]) > 1 and (tot_r <= top_n or b is not None):
                for ep in r["eligible"]:
                    if ep == pos:
                        continue
                    cross_rows.append({
                        "player_id": pid,
                        "player_name": r["player_name"],
                        "primary_pos": pos,
                        "primary_rank": tot_r,
                        "secondary_pos": ep,
                        "secondary_elig_rank_totals": hypothetical_tot_rank[ep][pid],
                        "secondary_elig_rank_pg": hypothetical_pg_rank[ep][pid],
                        "secondary_totals_grade": round(z_tot_by_pos[ep][pid], 3),
                        "secondary_per_game_grade": round(z_pg_by_pos[ep][pid], 3),
                        "eligible_positions": "/".join(r["eligible"]),
                    })

        # Baseline diff for this position
        ordered_for_top = prim_pg_sorted if sort_by == "per_game" else prim_tot_sorted
        top_ids = {r["player_id"] for r in ordered_for_top[:top_n]}
        for pid, b in sorted(
            ((k, v) for k, v in baseline_map.items() if v.position == pos),
            key=lambda kv: kv[1].preseason_rank,
        ):
            r = rec_by_id.get(pid)
            if r and r["active"]:
                tot_r = tot_rank_map.get(pid)
                pg_r = pg_rank_map.get(pid)
                in_top = pid in top_ids
                diff_status = "RETAINED" if in_top else f"DROPPED (#{tot_r} tot / #{pg_r} pg)"
                diff_rows.append({
                    "position": pos,
                    "preseason_rank": b.preseason_rank,
                    "player_id": pid,
                    "player_name": r["player_name"],
                    "in_active_top_n": in_top,
                    "current_rank_totals": tot_r,
                    "current_rank_per_game": pg_r,
                    "gp": r["gp"],
                    "team_gp": r["team_gp"],
                    "mpg": round(r["mpg"], 1),
                    "ppg": round(r["ppg"], 1),
                    "status": diff_status,
                })
            else:
                diff_rows.append({
                    "position": pos,
                    "preseason_rank": b.preseason_rank,
                    "player_id": pid,
                    "player_name": b.player_name,
                    "in_active_top_n": False,
                    "current_rank_totals": None,
                    "current_rank_per_game": None,
                    "gp": r["gp"] if r else 0,
                    "team_gp": r["team_gp"] if r else 0,
                    "mpg": round(r["mpg"], 1) if r else 0.0,
                    "ppg": round(r["ppg"], 1) if r else 0.0,
                    "status": f"UNRANKED ({r['status']})" if r else "UNRANKED (missing)",
                })

    return PositionRankingResult(
        asof=asof,
        rankings=_frame_or_empty_rankings(ranking_rows),
        cross_position=_frame_or_empty_cross(cross_rows),
        baseline_diff=_frame_or_empty_diff(diff_rows),
    )


def _format_out_status(
    ir_row: dict | None,
    last_d: datetime.date | None,
    missed_recent: int,
) -> str:
    if ir_row:
        tag = "OFS" if ir_row.get("out_for_season") else str(ir_row.get("fantasy_status") or "OUT")
        inj = str(ir_row.get("injury") or "")
        ret = ir_row.get("return_date")
        ret_s = f", ret {ret}" if ret else ""
        miss_s = f", missed {missed_recent}g" if missed_recent > 0 else ""
        return f"{tag} [{inj}]{ret_s}{miss_s}"
    if last_d is None:
        return "OUT (0 GP)"
    return f"OUT (last {last_d}, missed {missed_recent}g)"


def _frame_or_empty_rankings(rows: list[dict]) -> pl.DataFrame:
    if rows:
        return pl.DataFrame(rows)
    return pl.DataFrame(schema={
        "position": pl.String, "rank_totals": pl.Int64, "rank_per_game": pl.Int64,
        "player_id": pl.Int64, "player_name": pl.String, "team_abbrev": pl.String,
        "eligible_positions": pl.String, "gp": pl.Int64, "team_gp": pl.Int64,
        "mpg": pl.Float64, "mpg5": pl.Float64, "ppg": pl.Float64, "rpg": pl.Float64,
        "apg": pl.Float64, "spg": pl.Float64, "bpg": pl.Float64,
        "totals_grade": pl.Float64, "per_game_grade": pl.Float64,
        "preseason_pos": pl.String, "preseason_rank": pl.Int64,
        "rank_delta": pl.Int64, "future_avail_pct": pl.Float64,
        "flags": pl.String, "secondary_grades": pl.String,
    })


def _frame_or_empty_cross(rows: list[dict]) -> pl.DataFrame:
    if rows:
        return pl.DataFrame(rows)
    return pl.DataFrame(schema={
        "player_id": pl.Int64, "player_name": pl.String,
        "primary_pos": pl.String, "primary_rank": pl.Int64,
        "secondary_pos": pl.String, "secondary_elig_rank_totals": pl.Int64,
        "secondary_elig_rank_pg": pl.Int64, "secondary_totals_grade": pl.Float64,
        "secondary_per_game_grade": pl.Float64, "eligible_positions": pl.String,
    })


def _frame_or_empty_diff(rows: list[dict]) -> pl.DataFrame:
    if rows:
        return pl.DataFrame(rows)
    return pl.DataFrame(schema={
        "position": pl.String, "preseason_rank": pl.Int64,
        "player_id": pl.Int64, "player_name": pl.String,
        "in_active_top_n": pl.Boolean, "current_rank_totals": pl.Int64,
        "current_rank_per_game": pl.Int64, "gp": pl.Int64, "team_gp": pl.Int64,
        "mpg": pl.Float64, "ppg": pl.Float64, "status": pl.String,
    })
