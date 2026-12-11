"""Unit tests for positional baseline, multi-position eligibility, and active/form grading."""

from __future__ import annotations

import datetime

import polars as pl

from bang_bang.baselines.position_rankings import compute_position_rankings
from bang_bang.data.positions import (
    PRESEASON_BASELINE_2026_10_12,
    match_baseline_players,
    resolve_player_positions,
)


def _synth_positions_df(entries: list[tuple[int, str, int, str, str, str]]) -> pl.DataFrame:
    return pl.DataFrame([
        {
            "player_id": pid,
            "player_name": name,
            "team_id": tid,
            "team_abbrev": abbrev,
            "raw_position": raw_pos,
            "height": ht,
        }
        for pid, name, tid, abbrev, raw_pos, ht in entries
    ])


def test_preseason_baseline_aliases_match_all_50_players():
    # Include the canonical NBA spellings for the 4 name variants in the 10/12 list
    all_names: list[tuple[int, str]] = []
    pid = 1
    canonical = {
        "Jaylen Brunson": "Jalen Brunson",
        "Jalen Brown": "Jaylen Brown",
        "Karl Anthony-Towns": "Karl-Anthony Towns",
        "Alperan Senün": "Alperen Sengun",
        "Luka Doncic": "Luka Dončić",
    }
    for names in PRESEASON_BASELINE_2026_10_12.values():
        for n in names:
            all_names.append((pid, canonical.get(n, n)))
            pid += 1

    df = pl.DataFrame([{"player_id": i, "player_name": nm} for i, nm in all_names])
    matched = match_baseline_players(df)
    assert len(matched) == 50
    by_pos = {p: 0 for p in PRESEASON_BASELINE_2026_10_12}
    for entry in matched.values():
        by_pos[entry.position] += 1
    assert all(v == 10 for v in by_pos.values())


def test_multi_position_resolution_preserves_natural_and_secondary():
    p_leb, e_leb = resolve_player_positions("LeBron James", "F", "6-9", ast36=6.0, reb36=7.0)
    assert p_leb == "SF"
    assert e_leb == ("SF", "PF")

    p_luk, e_luk = resolve_player_positions("Luka Dončić", "F-G", "6-8", ast36=8.0, reb36=7.0)
    assert p_luk == "PG"
    assert "SG" in e_luk and "SF" in e_luk

    # Un-overridden high-assist G-F player gets SG/SF/PG multi-position eligibility
    p_wing, e_wing = resolve_player_positions("Generic Wing", "G-F", "6-6", ast36=5.4, reb36=4.5)
    assert p_wing == "SG"
    assert set(e_wing) == {"SG", "SF", "PG"}


def test_active_gating_removes_out_players_and_tracks_per_game_vs_totals():
    d0 = datetime.date(2026, 10, 20)
    team_dates = [d0 + datetime.timedelta(days=2 * i) for i in range(12)]
    asof = team_dates[-1] + datetime.timedelta(days=2)

    games = pl.DataFrame([
        {
            "game_id": f"002260{i:04d}",
            "game_date": d,
            "home_team_id": 10,
            "away_team_id": 20,
        }
        for i, d in enumerate(team_dates)
    ])

    positions_df = _synth_positions_df([
        (1, "Shai Gilgeous-Alexander", 10, "OKC", "G", "6-6"),
        (2, "Cade Cunningham", 10, "DET", "G", "6-6"),        # OUT: stops after game 3
        (3, "Tyrese Haliburton", 10, "IND", "G", "6-5"),      # Missed early games, played latest
        (4, "LeBron James", 20, "LAL", "F", "6-9"),           # SF/PF active
        (5, "Giannis Antetokounmpo", 20, "MIL", "F", "6-11"), # PF active
        (6, "Victor Wembanyama", 20, "SAS", "F-C", "7-4"),    # C/PF active
        (7, "Ja Morant", 10, "POR", "G", "6-2"),              # Active but benched/slumping last 5g
    ])

    def g_row(gid: str, d: datetime.date, pid: int, name: str, tid: int, mins: float, pts: float, ast: float, reb: float):
        return {
            "game_id": gid, "game_date": d, "player_id": pid, "player_name": name,
            "team_id": tid, "team_abbrev": "TST", "min": mins, "pts": pts,
            "reb": reb, "ast": ast, "stl": 1.2, "blk": 0.6, "tov": 2.0,
            "fgm": pts * 0.38, "fga": pts * 0.78, "fg3m": 2.0, "fta": 4.0, "ftm": 3.4,
        }

    pg_rows = []
    for i, d in enumerate(team_dates):
        gid = f"002260{i:04d}"
        pg_rows.append(g_row(gid, d, 1, "Shai Gilgeous-Alexander", 10, 35.0, 31.0, 6.0, 4.5))
        if i < 4:
            # Cade plays first 4 games then misses last 8 games (>7 days)
            pg_rows.append(g_row(gid, d, 2, "Cade Cunningham", 10, 34.0, 24.0, 8.0, 5.0))
        if i >= 8:
            # Haliburton missed first 8 games, active in last 4 games with elite per-game line
            pg_rows.append(g_row(gid, d, 3, "Tyrese Haliburton", 10, 34.0, 26.0, 10.0, 4.0))
        pg_rows.append(g_row(gid, d, 4, "LeBron James", 20, 33.0, 22.0, 7.0, 7.0))
        pg_rows.append(g_row(gid, d, 5, "Giannis Antetokounmpo", 20, 34.0, 30.0, 5.5, 12.0))
        pg_rows.append(g_row(gid, d, 6, "Victor Wembanyama", 20, 32.0, 29.0, 3.5, 12.0))
        # Ja starts strong then gets benched / slumps in last 5 games
        if i < 7:
            pg_rows.append(g_row(gid, d, 7, "Ja Morant", 10, 32.0, 22.0, 7.0, 4.0))
        else:
            pg_rows.append(g_row(gid, d, 7, "Ja Morant", 10, 18.0, 9.0, 2.5, 2.0))

    pg = pl.DataFrame(pg_rows)
    res = compute_position_rankings(
        games=games,
        player_games=pg,
        positions_df=positions_df,
        asof=asof,
        min_pool_gp=2,
        min_pool_mpg=10.0,
    )

    # Cade Cunningham should NOT be ranked in active PG rankings
    active_pg = res.rankings.filter(pl.col("position") == "PG")
    assert "Cade Cunningham" not in active_pg["player_name"].to_list()
    cade_diff = res.baseline_diff.filter(pl.col("player_name") == "Cade Cunningham").to_dicts()[0]
    assert cade_diff["status"].startswith("UNRANKED")

    # Haliburton (4 GP, active) should rank higher in per_game than totals
    hali = active_pg.filter(pl.col("player_name") == "Tyrese Haliburton").to_dicts()[0]
    assert hali["rank_per_game"] <= hali["rank_totals"]

    # Ja Morant should be flagged for minutes drop / cold form and rank behind SGA
    ja = active_pg.filter(pl.col("player_name") == "Ja Morant").to_dicts()[0]
    sga = active_pg.filter(pl.col("player_name") == "Shai Gilgeous-Alexander").to_dicts()[0]
    assert ja["rank_totals"] > sga["rank_totals"]
    assert "BENCHED/MIN_DROP" in ja["flags"] or "COLD_FORM" in ja["flags"]

    # LeBron should appear in SF primary and have PF cross-position grade
    leb = res.rankings.filter(pl.col("player_name") == "LeBron James").to_dicts()[0]
    assert leb["position"] == "SF"
    assert leb["eligible_positions"] == "SF/PF"
    leb_cross = res.cross_position.filter(pl.col("player_name") == "LeBron James").to_dicts()
    assert len(leb_cross) == 1 and leb_cross[0]["secondary_pos"] == "PF"


def test_z_clipping_prevents_single_stat_outlier_from_beating_star():
    d0 = datetime.date(2026, 10, 20)
    team_dates = [d0 + datetime.timedelta(days=2 * i) for i in range(10)]
    asof = team_dates[-1] + datetime.timedelta(days=2)
    games = pl.DataFrame([
        {"game_id": f"002260{i:04d}", "game_date": d, "home_team_id": 10, "away_team_id": 20}
        for i, d in enumerate(team_dates)
    ])
    positions_df = _synth_positions_df([
        (1, "Jalen Brunson", 10, "NYK", "G", "6-2"),
        (2, "Steal Specialist", 10, "TST", "G", "6-5"),
        (3, "Normal Guard", 20, "OTH", "G", "6-3"),
    ])
    pg_rows = []
    for i, d in enumerate(team_dates):
        gid = f"002260{i:04d}"
        pg_rows.extend([
            {"game_id": gid, "game_date": d, "player_id": 1, "player_name": "Jalen Brunson", "team_id": 10, "team_abbrev": "NYK", "min": 35.0, "pts": 26.0, "reb": 3.5, "ast": 6.5, "stl": 0.9, "blk": 0.2, "tov": 2.0, "fgm": 9.5, "fga": 19.0, "fg3m": 2.5, "fta": 5.0, "ftm": 4.5},
            {"game_id": gid, "game_date": d, "player_id": 2, "player_name": "Steal Specialist", "team_id": 10, "team_abbrev": "TST", "min": 28.0, "pts": 9.0, "reb": 3.5, "ast": 4.5, "stl": 6.0, "blk": 0.2, "tov": 1.8, "fgm": 3.5, "fga": 8.0, "fg3m": 1.0, "fta": 1.5, "ftm": 1.0},
            {"game_id": gid, "game_date": d, "player_id": 3, "player_name": "Normal Guard", "team_id": 20, "team_abbrev": "OTH", "min": 30.0, "pts": 15.0, "reb": 3.5, "ast": 5.0, "stl": 1.0, "blk": 0.3, "tov": 2.0, "fgm": 5.5, "fga": 12.0, "fg3m": 1.5, "fta": 3.0, "ftm": 2.5},
        ])
    res = compute_position_rankings(
        games=games,
        player_games=pl.DataFrame(pg_rows),
        positions_df=positions_df,
        asof=asof,
        min_pool_gp=2,
        min_pool_mpg=10.0,
    )
    pg_ranks = {r["player_name"]: r["rank_totals"] for r in res.rankings.filter(pl.col("position") == "PG").iter_rows(named=True)}
    assert pg_ranks["Jalen Brunson"] < pg_ranks["Steal Specialist"]
