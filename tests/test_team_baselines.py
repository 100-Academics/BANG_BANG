"""Unit tests for team baselines (ELO and Net Rating Pythagorean + Log5)."""

from __future__ import annotations

import datetime
import math

import polars as pl

from bang_bang.baselines.team_baselines import (
    EloTracker,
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

    # Back-to-back gets penalized
    assert tr.rest_adjustment(1, datetime.date(2025, 11, 2)) == -40.0
    # Normal 1 day off = 0
    assert tr.rest_adjustment(1, datetime.date(2025, 11, 3)) == 0.0
    # Extra rest (3..14 days) = small bonus
    assert tr.rest_adjustment(1, datetime.date(2025, 11, 5)) == 15.0
    # Season boundary / extended hiatus (>14 days) = 0 (no +150 bug)
    assert tr.rest_adjustment(1, datetime.date(2026, 10, 20)) == 0.0


def test_elo_effective_diff_matches_predict():
    tr = EloTracker(home=75.0)
    d = datetime.date(2025, 11, 10)
    diff = tr.effective_diff(1, 2, d)
    p = tr.predict(1, 2, d)

    # Equal teams should still reflect home-court advantage in BOTH diff and p
    assert diff == 75.0
    assert p > 0.5
    assert math.isclose(p, 1.0 / (1.0 + 10.0 ** (-diff / 400.0)))


def test_log5_and_netrtg_uses_away_team_and_monotone_shrinkage():
    # Log5 sanity: stronger opponent lowers win prob
    assert log5(0.7, 0.3) > log5(0.7, 0.7)
    assert math.isclose(log5(0.7, 0.7), 0.5, abs_tol=1e-9)
    assert apply_home_logit(0.5, home_logit=0.30) > 0.5

    # Build a tiny season where Team 1 is elite, Team 2 is terrible, Team 3 is average
    d0 = datetime.date(2025, 10, 20)
    rows = []
    gid = 1
    for i in range(12):
        # Team 1 crushes Team 2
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
        # Team 3 splits evenly with Team 4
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

    # Now compare Team 3 hosting Team 2 (terrible) vs Team 3 hosting Team 1 (elite)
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
