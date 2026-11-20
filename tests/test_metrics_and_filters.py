"""Unit tests for metrics and shared schedule/warmup filters."""

from __future__ import annotations

import datetime
import math

import polars as pl

from bang_bang.data.filters import (
    prev_season,
    team_scheduled_games_in_window,
    warmup_game_ids,
)
from bang_bang.eval.metrics import compute_binary_metrics, compute_regression_metrics


def test_binary_metrics_brier_logloss_and_no_fake_ev():
    m = compute_binary_metrics([0.8, 0.2], [True, False])
    assert m["n"] == 2
    assert m["acc"] == 1.0
    assert math.isclose(m["brier"], 0.04, abs_tol=1e-9)
    assert math.isclose(m["logloss"], -math.log(0.8), abs_tol=1e-9)
    # No fake betting EV when market_probs are absent
    assert "bet_ev_per_unit" not in m
    assert "market_ev_110" not in m


def test_binary_metrics_real_minus_110_ev_with_market_probs():
    # Win 100% of bets against market at -110 -> +100/110 = +0.9091/u (NOT +1.0)
    m = compute_binary_metrics([0.65, 0.35], [True, False], market_probs=[0.55, 0.45])
    assert math.isclose(m["market_ev_110"], 100.0 / 110.0, abs_tol=1e-6)


def test_regression_metrics_bias_and_spearman():
    m = compute_regression_metrics([10.0, 20.0, 30.0], [12.0, 22.0, 32.0])
    assert math.isclose(m["mae"], 2.0)
    assert math.isclose(m["bias"], 2.0)
    assert math.isclose(m["spearman"], 1.0)


def test_prev_season_and_schedule_window_count():
    assert prev_season("2026-27") == "2025-26"
    assert prev_season("2024-25") == "2023-24"

    sched = pl.DataFrame([
        {"game_id": "1", "game_date": datetime.date(2026, 11, 1), "home_team_id": 1, "away_team_id": 2},
        {"game_id": "2", "game_date": datetime.date(2026, 11, 10), "home_team_id": 2, "away_team_id": 1},
        {"game_id": "3", "game_date": datetime.date(2026, 12, 5), "home_team_id": 1, "away_team_id": 2},
    ])
    counts = team_scheduled_games_in_window(
        sched, datetime.date(2026, 11, 1), datetime.date(2026, 12, 1), {1, 2}
    )
    assert counts == {1: 2, 2: 2}


def test_warmup_game_ids_requires_warmup_prior_games():
    d0 = datetime.date(2025, 10, 20)
    games = pl.DataFrame([
        {
            "game_id": f"g{i}",
            "game_date": d0 + datetime.timedelta(days=i),
            "home_team_id": 1,
            "away_team_id": 2,
        }
        for i in range(5)
    ])
    warm = warmup_game_ids(games, warmup=2)
    # g0 (0 prior), g1 (1 prior) excluded; g2, g3, g4 included
    assert warm == {"g2", "g3", "g4"}
