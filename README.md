# BANG_BANG

Walk-forward NBA team win and player component (`PTS`, `REB`, `AST`, `STL`, `BLK`) projection model for 1-month to end-of-season horizons.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square)](pyproject.toml)
[![Polars + scikit-learn](https://img.shields.io/badge/stack-Polars%20%7C%20scikit--learn-0969da?style=flat-square)](pyproject.toml)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-1a7f37?style=flat-square)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="DOCS/assets/team-benchmarks-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="DOCS/assets/team-benchmarks-light.png">
  <img alt="BANG_BANG team game-outcome accuracy and Brier calibration benchmarks on the 2025-26 holdout season" src="DOCS/assets/team-benchmarks-light.png" width="840">
</picture>

## Highlights

- **Strict walk-forward evaluation**: Every team and player baseline is scored chronologically on a clean holdout season (`2025-26`) using proper scoring rules (Brier score, log-loss, calibration error, MAE, bias, and Spearman rank correlation).
- **Calibrated team projections**: Offseason-regressed 538-style ELO (with back-to-back rest penalties and home-inclusive spread calibration) alongside a Log5 + empirical-Bayes Net Rating Pythagorean baseline.
- **Minute-weighted player projections**: Blends exponential-decay per-minute rates (`hl=28d`), schedule-aware team game counts, and an uncensored walk-forward minutes regression — with an outer join onto Marcel so rookies and returning players are never dropped.
- **Keyless NBA data pipeline**: Pulls schedules, game logs, and season stats via `nba_api` into cached local Parquet files and renders a standalone light/dark HTML projection board.

## Quick Start

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/). No API key is needed for `nba_api`.

```bash
uv sync
uv run python scripts/fetch_seasons.py
uv run python scripts/fetch_live.py 2026-27 1
```

Generate live projections (30-day default, or pass `eos` for end-of-season) and render the HTML board:

```bash
uv run python scripts/predict.py 2026-27
uv run python scripts/board.py 2026-27
```

Outputs are written to `data/predictions/`:

```text
data/predictions/2026-27_team_preds.parquet        # projected final standings
data/predictions/2026-27_team_preds_games.parquet  # per-game P(home) + est. spread
data/predictions/2026-27_player_preds.parquet      # player component totals
data/predictions/board_2026-27.html                # standalone projection board
```

## Benchmarks

> [!NOTE]
> Numbers below are the **verified runs re-executed 2026-11-20** on the cached `2025-26` holdout. Two scoring views are reported: the **post-warmup baseline table** (walk every game, score the post-warmup 10+ games — the canonical mid/late-season comparison) and the **full-season live A/B** (scores the entire prior season, including early games 1–10, because a live season starts early and preseason carry earns its keep there). Selection metric: **Brier score** (proper scoring rule; betting EV only with closing lines). Re-run `scripts/eval_team.py`, `scripts/eval_player_window.py`, and `scripts/plot_benchmarks.py` after any model change.

### Team Outcomes — post-warmup baselines (`2025-26` Holdout, n=1220)

| Model | Straight-Up Acc | Brier Score | Log-loss |
| --- | ---: | ---: | ---: |
| `home_floor` (58% const) | 55.5% | 0.2476 | 0.6884 |
| `elo_538` (fresh + filtered) | 67.5% | **0.2077** | **0.6025** |
| `elo_538` (carry + filtered, 25% offseason reversion) | 68.2% | 0.2080 | 0.6050 |
| `netrtg_pyth` (Log5 + empirical-Bayes shrinkage) | **68.9%** | 0.2079 | 0.6044 |

On this window carry vs fresh is a **coin-flip** (paired bootstrap, 10k resamples: brier +0.0003 CI95 [−0.0037, +0.0042], p≈0.92; acc +0.74pp CI95 [−1.0, +2.5], p≈0.44) — a fresh-vs-carry decision made here would be metric-dependent noise.

### Team Outcomes — full-season live A/B (`2025-26` Holdout, n=1381, ships to `predict.py`)

| Arm | Straight-Up Acc | Brier Score | Log-loss |
| --- | ---: | ---: | ---: |
| `elo_fresh` | 66.3% | 0.2123 | 0.6124 |
| `elo_carry` (25% offseason reversion) | 67.4% | 0.2114 | 0.6128 |
| `netrtg_carry` (Log5 + shrinkage, 12-game prior carry) | 67.7% | 0.2117 | 0.6128 |
| **`blend_elo_netrtg` (50/50 — SHIPS)** | **68.1%** | **0.2098** | **0.6082** |

The early window (both teams <10 gp, n=139) is where the separation lives: `elo_fresh` 58.3% acc / 0.2440 Brier vs `netrtg_carry` 61.2% / 0.2292 and the blend 61.2% / 0.2301 (`scripts/exp_early_ab.py`). The blend is a **noise-band adopt** over `elo_carry` (brier +0.00136 CI95 [−0.00112, +0.00390], P=0.082) with a fixed 50/50 weight — adopted, tagged, complexity +1. `predict.py` also guards the live run: a staleness check aborts if cached played logs are >5 days behind `asof` (`--allow-stale` to override), and a <15-gp tie guard never ships `elo_fresh` on a ≤0.0015 Brier margin against the carry-family arms.

### Player 30-Day Points (`2025-26` Holdout Windows, active ≥30 pool)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="DOCS/assets/player-benchmarks-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="DOCS/assets/player-benchmarks-light.png">
  <img alt="BANG_BANG player 30-day points MAE across two 2025-26 holdout windows and Spearman ranking correlation" src="DOCS/assets/player-benchmarks-light.png" width="840">
</picture>

| Baseline | `2025-12-01` PTS MAE | `2026-01-15` PTS MAE | `2024-12-01` PTS MAE (in-sample) | `2025-12-01` Spearman ρ |
| --- | ---: | ---: | ---: | ---: |
| `per36_flat` | 64.1 | 73.3 | 54.9 | 0.635 |
| `marcel` (prior season) | 47.1 | 55.0 | 39.6 | 0.648 |
| `per36_decay` (minute-weighted, hl=28d) | 39.3 | 47.5 | **31.6** | 0.772 |
| **`per36_decay` + 50/50 minutes blend** | **35.2** | **40.4** | **28.1** | **0.773** |

The minutes blend beats implicit minutes in all three windows and collapses the positive bias (e.g. Dec 2025 bias +20.0 → +3.7). The full-roster pool (including 0-point injury/DNP misses) is reported by `eval_player_window.py` for honest MAE.

## Architecture

```mermaid
flowchart LR
    A[nba_api] --> B[data/raw/*.parquet]
    B --> C[Team Models<br/>ELO + Log5 NetRtg]
    B --> D[Player Models<br/>Marcel + Decay + Minutes Reg]
    C --> E[data/predictions/*.parquet]
    D --> E
    E --> F[board_season.html]
```

## Evaluation & Tests

Run the unit test suite and walk-forward backtests:

```bash
uv run pytest
uv run python scripts/eval_team.py 2025-26
uv run python scripts/eval_player.py 2025-12-01
```

Regenerate the light and dark README benchmark charts:

```bash
uv run python scripts/plot_benchmarks.py
```

<details>
<summary>Project layout and reference data sources</summary>

### Repository Layout

- `src/bang_bang/data/` — `fetch.py` (`nba_api` fetchers with retry/backoff), `build.py` (Parquet builders), `filters.py` (NBA team, warmup, and schedule-window helpers)
- `src/bang_bang/baselines/` — `team_baselines.py` (`EloTracker`, Log5 `netrtg_predictions`), `player_baselines.py` (`predict_marcel`, `predict_per36_decay`, `fit_minutes_model`)
- `src/bang_bang/eval/` — `metrics.py` (Brier, log-loss, calibration error, MAE, RMSE, bias, Spearman)
- `scripts/` — CLI entry points for fetching, backtesting, live predictions, HTML board rendering, and README chart generation
- `tests/` — Unit tests for offseason ELO reversion, B2B rest, Log5, minute-weighted decay, right-censoring, and metrics
- `NOTES.md` — Full experiment log and settled decisions

### Reference Data Sources

- **Box Scores & Percentages**: [Basketball-Reference](https://www.basketball-reference.com/), [StatMuse NBA](https://www.statmuse.com/nba), [Cleaning the Glass](https://cleaningtheglass.com/stats/players), [Dunks & Threes](https://dunksandthrees.com/)
- **Tracking & Rim Protection**: [NBA.com Stats](https://www.nba.com/stats/players/traditional?Season=2026-27)
- **LEBRON & Advanced Skill Metrics**: [BBall Index](https://www.bball-index.com/)
- **BANG_BANG Name** If your are new to Basketball, watch this https://www.youtube.com/watch?v=GEMVGHoenXM. This is where we got the idea for the name. 
</details>

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
