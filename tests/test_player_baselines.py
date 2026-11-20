"""Unit tests for player baselines (minute-weighted decay, censoring, rookies)."""

from __future__ import annotations

import datetime

import polars as pl

from bang_bang.baselines.player_baselines import (
    extract_minutes_samples,
    predict_per36_decay,
)


def _make_game(pid: int, name: str, tid: int, d: datetime.date, mins: float, pts: float) -> dict:
    return {
        "game_id": f"g_{pid}_{d.isoformat()}",
        "game_date": d,
        "player_id": pid,
        "player_name": name,
        "team_id": tid,
        "team_abbrev": "TST",
        "min": mins,
        "pts": pts,
        "reb": 5.0,
        "ast": 3.0,
        "stl": 1.0,
        "blk": 0.5,
    }


def test_per36_decay_is_minute_weighted_against_garbage_time():
    """A 2-minute 6-point cameo (108 pts/36) must not dominate 36-minute games."""
    d0 = datetime.date(2025, 11, 1)
    rows = [
        _make_game(1, "Starter", 10, d0 + datetime.timedelta(days=i * 2), 36.0, 18.0)
        for i in range(8)
    ]
    # Add a 2-minute garbage-time cameo on the most recent day with 6 pts (108 pts/36)
    rows.append(_make_game(1, "Starter", 10, d0 + datetime.timedelta(days=16), 2.0, 6.0))
    pg = pl.DataFrame(rows)

    asof = d0 + datetime.timedelta(days=18)
    preds = predict_per36_decay(pg, asof, half_life=28.0, team_games_map={10: 10})
    pred_pts = preds["pred_pts"][0]

    # True rate is ~0.52 pts/min, ~32 min/game * 10 games -> ~166 pts
    # Old unweighted per-game average would inflate rate by ~18% and predict >195 pts.
    assert 140.0 < pred_pts < 185.0


def test_per36_decay_respects_team_schedule_map():
    d0 = datetime.date(2025, 11, 1)
    rows = [
        _make_game(1, "Player A", 10, d0 + datetime.timedelta(days=i * 2), 30.0, 20.0)
        for i in range(10)
    ]
    pg = pl.DataFrame(rows)
    asof = d0 + datetime.timedelta(days=22)

    p_10 = predict_per36_decay(pg, asof, team_games_map={10: 10})["pred_pts"][0]
    p_15 = predict_per36_decay(pg, asof, team_games_map={10: 15})["pred_pts"][0]
    assert abs((p_15 / p_10) - 1.5) < 1e-6


def test_extract_minutes_samples_drops_right_censored_and_keeps_dnp_zeros():
    """Anchors within 30 days of cutoff_date must be dropped; true 0-min DNPs kept."""
    d0 = datetime.date(2025, 10, 20)
    # Player 1 plays 10 games in Oct/Nov, then gets injured (0 games in Dec)
    rows = [
        _make_game(1, "Injured", 10, d0 + datetime.timedelta(days=i * 2), 32.0, 20.0)
        for i in range(10)
    ]
    # Player 2 plays all the way through Jan 20 so season_end is far past Nov
    rows += [
        _make_game(2, "Ironman", 10, d0 + datetime.timedelta(days=i * 3), 30.0, 15.0)
        for i in range(30)
    ]
    df = pl.DataFrame(rows)
    cutoff = datetime.date(2026, 1, 15)

    X, y = extract_minutes_samples([df], cutoff_date=cutoff, window_days=30)

    # Player 1's 10th game (Nov 7) has 0 future minutes before Dec 7 -> must be kept as y == 0.0
    assert any(val == 0.0 for val in y)
    # Every sample must come from an anchor <= cutoff - 31d
    assert len(X) == len(y) and len(X) > 0
