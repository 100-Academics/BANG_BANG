"""Unit tests for team baselines (ELO and Net Rating Pythagorean + Log5)."""

from __future__ import annotations

import datetime
import math

import polars as pl

from bang_bang.baselines.team_baselines import (
    EloTracker,
    NetRtgTracker,
    apply_home_logit,
    log5,
    netrtg_predictions,
)


def test_elo_offseason_reversion_and_rest_reset():
    tr = EloTracker(home=75.0)
    tr.ratings = {1: 1700.0, 2: 1300.0}
    tr.last_played = {1: datetime.date(2025, 4, 10), 2: datetime.date(2025, 4, 12)}

    tr.regress_offseason(revert=0.25, mean=1500.0)

    assert math.isclose(tr.ratings[1], 1650.0)
    assert math.isclose(tr.ratings[2], 1350.0)
    assert tr.last_played == {}


def test_elo_rest_adjustment_b2b_and_season_gap():
    tr = EloTracker(home=75.0, b2b_penalty=-40.0, extra_rest_bonus=15.0)
    tr.last_played[1] = datetime.date(2025, 11, 1)

    assert tr.rest_adjustment(1, datetime.date(2025, 11, 2)) == -40.0
    assert tr.rest_adjustment(1, datetime.date(2025, 11, 3)) == 0.0
    assert tr.rest_adjustment(1, datetime.date(2025, 11, 5)) == 15.0
    assert tr.rest_adjustment(1, datetime.date(2026, 10, 20)) == 0.0


def test_elo_effective_diff_matches_predict():
    tr = EloTracker(home=75.0)
    d = datetime.date(2025, 11, 10)
    diff = tr.effective_diff(1, 2, d)
    p = tr.predict(1, 2, d)

    assert diff == 75.0
    assert p > 0.5
    assert math.isclose(p, 1.0 / (1.0 + 10.0 ** (-diff / 400.0)))


def test_netrtg_tracker_offseason_carry_and_matchup_sensitivity():
    tr = NetRtgTracker(shrink_games=15.0, home_logit=0.30)
    for _ in range(20):
        tr.update(1, 2, 124.0, 96.0, 100.0, 100.0)
        tr.update(3, 4, 110.0, 110.0, 100.0, 100.0)

    # Team 3 hosting weak Team 2 must have much higher win prob than hosting elite Team 1
    assert tr.predict(3, 2) > tr.predict(3, 1) + 0.25

    tr.regress_offseason(carry_games=12.0)
    assert math.isclose(tr.s2d[1]["gp"], 12.0)
    # Carried efficiency still remembers Team 1 > Team 2 on opening night
    assert tr.predict(1, 2) > 0.65


def test_log5_and_netrtg_uses_away_team_and_monotone_shrinkage():
    assert log5(0.7, 0.3) > log5(0.7, 0.7)
    assert math.isclose(log5(0.7, 0.7), 0.5, abs_tol=1e-9)
    assert apply_home_logit(0.5, home_logit=0.30) > 0.5

    d0 = datetime.date(2025, 10, 20)
    rows = []
    gid = 1
    for i in range(12):
        rows.append({
            "game_id": f"g{gid}",
            "game_date": d0 + datetime.timedelta(days=i * 2),
            "home_team_id": 1,
            "away_team_id": 2,
            "home_pts": 125.0,
            "away_pts": 95.0,
            "poss": 100.0,
            "poss_away": 100.0,
        })
        gid += 1
        rows.append({
            "game_id": f"g{gid}",
            "game_date": d0 + datetime.timedelta(days=i * 2 + 1),
            "home_team_id": 3,
            "away_team_id": 4,
            "home_pts": 110.0,
            "away_pts": 110.0,
            "poss": 100.0,
            "poss_away": 100.0,
        })
        gid += 1

    test_date = d0 + datetime.timedelta(days=30)
    rows.append({
        "game_id": "vs_weak",
        "game_date": test_date,
        "home_team_id": 3,
        "away_team_id": 2,
        "home_pts": 110.0,
        "away_pts": 100.0,
        "poss": 100.0,
        "poss_away": 100.0,
    })
    rows.append({
        "game_id": "vs_elite",
        "game_date": test_date + datetime.timedelta(days=1),
        "home_team_id": 3,
        "away_team_id": 1,
        "home_pts": 100.0,
        "away_pts": 115.0,
        "poss": 100.0,
        "poss_away": 100.0,
    })

    out = netrtg_predictions(pl.DataFrame(rows))
    p_weak = out.filter(pl.col("game_id") == "vs_weak")["netrtg_pred"][0]
    p_elite = out.filter(pl.col("game_id") == "vs_elite")["netrtg_pred"][0]

    assert p_weak > p_elite + 0.25
