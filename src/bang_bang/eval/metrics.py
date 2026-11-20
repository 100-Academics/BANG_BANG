"""Shared eval metrics for team + player baselines."""

from __future__ import annotations

import math

import polars as pl

_EPS = 1e-15


def _clip_prob(p: float) -> float:
    return min(max(float(p), _EPS), 1.0 - _EPS)


def compute_binary_metrics(
    preds: list[float],
    actual: list[bool | int],
    market_probs: list[float] | None = None,
) -> dict[str, float | int]:
    """Core probability metrics for binary game outcomes.

    Uses proper scoring rules (Brier score and log-loss) for model selection.
    Betting EV at -110 is ONLY computed when `market_probs` (e.g. closing
    Vegas implied probabilities) are supplied — never by pricing straight-up
    moneyline picks at even money.
    """
    n = len(preds)
    if n == 0:
        return {
            "n": 0,
            "acc": float("nan"),
            "brier": float("nan"),
            "logloss": float("nan"),
            "mean_pred": float("nan"),
            "home_win_rate": float("nan"),
            "cal_err": float("nan"),
        }

    actual_i = [1 if a else 0 for a in actual]
    clipped = [_clip_prob(p) for p in preds]

    acc = sum(1 for p, a in zip(preds, actual_i) if (p > 0.5) == bool(a)) / n
    brier = sum((p - a) ** 2 for p, a in zip(clipped, actual_i)) / n
    ll = -sum(
        a * math.log(p) + (1 - a) * math.log(1.0 - p)
        for p, a in zip(clipped, actual_i)
    ) / n
    mean_pred = sum(preds) / n
    home_wr = sum(actual_i) / n

    out: dict[str, float | int] = {
        "n": n,
        "acc": acc,
        "brier": brier,
        "logloss": ll,
        "mean_pred": mean_pred,
        "home_win_rate": home_wr,
        "cal_err": mean_pred - home_wr,
    }

    if market_probs is not None:
        wins = 0
        bets = 0
        for p, m, a in zip(preds, market_probs, actual_i):
            if p == m:
                continue
            bets += 1
            pick_home = p > m
            if pick_home == bool(a):
                wins += 1
        if bets > 0:
            edge_acc = wins / bets
            # Real -110 payout: win +100/110u, lose -1.0u
            ev_110 = edge_acc * (100.0 / 110.0) - (1.0 - edge_acc)
            out["market_bets"] = bets
            out["market_edge_acc"] = edge_acc
            out["market_ev_110"] = ev_110

    return out


def team_outcome_metrics(
    games: pl.DataFrame,
    pred_col: str,
    market_prob_col: str | None = None,
) -> dict[str, float | int]:
    """Evaluate P(home win) predictions against actual home_pts > away_pts."""
    preds = games[pred_col].to_list()
    hp, ap = games["home_pts"].to_list(), games["away_pts"].to_list()
    actual = [h > a for h, a in zip(hp, ap)]
    market = games[market_prob_col].to_list() if market_prob_col else None
    return compute_binary_metrics(preds, actual, market_probs=market)


def _rank(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def compute_regression_metrics(
    actual: list[float],
    pred: list[float],
) -> dict[str, float | int]:
    """MAE, RMSE, bias (mean pred - actual), and Spearman rank correlation."""
    n = len(actual)
    if n < 2:
        return {
            "n": n,
            "mae": float("nan"),
            "rmse": float("nan"),
            "bias": float("nan"),
            "spearman": float("nan"),
        }
    mae = sum(abs(a - p) for a, p in zip(actual, pred)) / n
    rmse = (sum((a - p) ** 2 for a, p in zip(actual, pred)) / n) ** 0.5
    bias = sum(p - a for a, p in zip(actual, pred)) / n

    ra, rp = _rank(actual), _rank(pred)
    ma, mp = sum(ra) / n, sum(rp) / n
    cov = sum((x - ma) * (y - mp) for x, y in zip(ra, rp))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vp = sum((y - mp) ** 2 for y in rp) ** 0.5
    spearman = cov / (va * vp) if va * vp else float("nan")
    return {"n": n, "mae": mae, "rmse": rmse, "bias": bias, "spearman": spearman}


def player_total_metrics(
    actuals: pl.DataFrame,
    preds: pl.DataFrame,
    pred_col: str,
    component: str = "pts",
    include_zeros: bool = False,
) -> dict[str, float | int]:
    """Evaluate player component totals over a window.

    When `include_zeros=True`, predicted players missing from `actuals` (e.g.
    injured/DNP for the whole window) are scored against actual=0 instead of
    being dropped via inner join.
    """
    act_col = f"actual_{component}"
    if include_zeros:
        m = (
            preds.select(["player_id", pl.col(pred_col)])
            .join(actuals.select(["player_id", pl.col(act_col)]), on="player_id", how="left")
            .with_columns(pl.col(act_col).fill_null(0.0))
        )
    else:
        m = actuals.select(["player_id", pl.col(act_col)]).join(
            preds.select(["player_id", pl.col(pred_col)]), on="player_id", how="inner"
        )
    if len(m) < 10:
        return {
            "n": len(m),
            "mae": float("nan"),
            "rmse": float("nan"),
            "bias": float("nan"),
            "spearman": float("nan"),
        }
    return compute_regression_metrics(m[act_col].to_list(), m[pred_col].to_list())
