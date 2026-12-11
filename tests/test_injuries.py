"""Unit tests for injury report enrichment, OFS detection, and future availability."""

from __future__ import annotations

import datetime

import polars as pl

from bang_bang.baselines.injuries import _format_injury, build_injury_report
from bang_bang.baselines.position_rankings import compute_position_rankings


def test_format_injury_strips_unspecified_tokens():
    assert _format_injury("Not Specified", "Neck", "Not Specified") == "Neck"
    assert _format_injury("Knee", "Not Specified", "Right") == "Right Knee"
    assert _format_injury("None", "Not Specified", "") == "Undisclosed"


def test_injury_report_ofs_games_missed_and_future_availability():
    asof = datetime.date(2026, 12, 11)
    # Team 10 played 4 games before asof, has 4 scheduled games after asof
    past_dates = [datetime.date(2026, 11, 20) + datetime.timedelta(days=5 * i) for i in range(4)]
    fut_dates = [datetime.date(2026, 12, 12), datetime.date(2026, 12, 16), datetime.date(2026, 12, 22), datetime.date(2026, 12, 28)]

    sched = pl.DataFrame([
        {
            "game_id": f"002260{i:04d}",
            "game_date": d,
            "home_team_id": 10,
            "away_team_id": 20,
        }
        for i, d in enumerate(past_dates + fut_dates)
    ])
    games = sched.filter(pl.col("game_date") < asof)

    positions_df = pl.DataFrame([
        {"player_id": 1, "player_name": "Cade Cunningham", "team_id": 10, "team_abbrev": "DET", "raw_position": "G", "height": "6-6"},
        {"player_id": 2, "player_name": "Ben Simmons", "team_id": 10, "team_abbrev": "DET", "raw_position": "F-G", "height": "6-10"},
        {"player_id": 3, "player_name": "Shai Gilgeous-Alexander", "team_id": 20, "team_abbrev": "OKC", "raw_position": "G", "height": "6-6"},
    ])

    # Cade played first 2 games, missed last 2; Ben Simmons 0 GP; SGA played all 4
    pg = pl.DataFrame([
        {"game_id": f"002260{i:04d}", "game_date": d, "player_id": 1, "player_name": "Cade Cunningham", "team_id": 10, "team_abbrev": "DET", "min": 34.0, "pts": 24.0, "reb": 5.0, "ast": 8.0, "stl": 1.0, "blk": 0.5, "tov": 3.0, "fgm": 9.0, "fga": 19.0, "fg3m": 2.0, "fta": 5.0, "ftm": 4.0}
        for i, d in enumerate(past_dates[:2])
    ] + [
        {"game_id": f"002260{i:04d}", "game_date": d, "player_id": 3, "player_name": "Shai Gilgeous-Alexander", "team_id": 20, "team_abbrev": "OKC", "min": 34.0, "pts": 31.0, "reb": 4.0, "ast": 6.0, "stl": 2.0, "blk": 1.0, "tov": 2.0, "fgm": 11.0, "fga": 20.0, "fg3m": 2.0, "fta": 8.0, "ftm": 7.0}
        for i, d in enumerate(past_dates)
    ])

    injuries_raw = pl.DataFrame([
        {
            "espn_id": "101", "player_name": "Cade Cunningham", "espn_team": "Detroit Pistons",
            "status": "Out", "fantasy_status": "OUT", "return_date": datetime.date(2026, 12, 20),
            "injury_type": "Knee", "injury_location": "Leg", "injury_detail": "Sprain", "injury_side": "Left",
            "comment": "Expected back Dec 20.", "fetched_date": asof,
        },
        {
            "espn_id": "102", "player_name": "Ben Simmons", "espn_team": "Detroit Pistons",
            "status": "Out", "fantasy_status": "OFS", "return_date": datetime.date(2027, 10, 1),
            "injury_type": "Achilles", "injury_location": "Leg", "injury_detail": "Surgery", "injury_side": "Right",
            "comment": "Out for the season.", "fetched_date": asof,
        },
    ])

    rep = build_injury_report(injuries_raw, games, pg, positions_df, sched, asof, horizon_days=30)
    sim = rep.filter(pl.col("player_name") == "Ben Simmons").to_dicts()[0]
    cade = rep.filter(pl.col("player_name") == "Cade Cunningham").to_dicts()[0]

    assert sim["out_for_season"] is True
    assert sim["games_missed_total"] == 4
    assert sim["future_avail_pct"] == 0.0
    assert sim["est_missed_window"] == 4

    assert cade["out_for_season"] is False
    assert cade["games_missed_total"] == 2
    assert cade["missed_streak"] == 2
    assert cade["baseline_tag"] == "PG#4"
    # Misses Dec 12 and Dec 16 before Dec 20 return; plays Dec 22 and Dec 28 -> 2/4 = 0.5
    assert cade["est_missed_window"] == 2
    assert cade["future_avail_pct"] == 0.5

    # When wired into position_rankings, Cade is immediately unranked as OUT despite only 2 missed games
    res = compute_position_rankings(
        games=games, player_games=pg, positions_df=positions_df, asof=asof,
        min_pool_gp=2, min_pool_mpg=10.0, injury_report=rep,
    )
    assert "Cade Cunningham" not in res.rankings["player_name"].to_list()
    cade_diff = res.baseline_diff.filter(pl.col("player_name") == "Cade Cunningham").to_dicts()[0]
    assert "ret 2026-12-20" in cade_diff["status"]
