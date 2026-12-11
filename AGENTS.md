# AGENTS.md

This is an **NBA basketball projection model** (`BANG_BANG`).

## Project Structure

- `src/bang_bang/data/` — `nba_api` / ESPN fetchers (`fetch.py`), parquet builders (`build.py`), shared NBA schedule/warmup filters (`filters.py`), and preseason positional baseline + multi-position resolver (`positions.py`)
- `src/bang_bang/baselines/` — Team models (`team_baselines.py`: ELO, Net Rating Pythagorean + Log5), player models (`player_baselines.py`: Marcel, minute-weighted per-36 decay + minutes regression), positional grading (`position_rankings.py`), and IR enrichment (`injuries.py`)
- `src/bang_bang/eval/` — Proper scoring rules (`metrics.py`: Brier, log-loss, calibration, MAE/RMSE/bias/Spearman)
- `scripts/` — Data fetching, backtesting, experiments, live predictions (`predict.py`), positional rankings (`pos_rankings.py`), injury report (`injury_report.py`), and HTML board rendering (`board.py`)
- `tests/` — Unit tests covering leakage, offseason ELO reversion, Log5, minute-weighting, rookie retention, multi-position grading, and IR availability
- `NOTES.md` — Experiment log and settled decisions

## Scope

- Take in historical and current-season NBA stats and predict player component totals (`PTS`, `REB`, `AST`, `STL`, `BLK`) over **1 month to end of season**.
- Does NOT need to predict horizons shorter than 1 month; maximum horizon is the end of the season.
- Predict projected team wins over the same time spans.
- Use a separate technique (if needed) to predict postseason series winners.

## Data Sources

- `nba_api` (primary, keyless)
- `balldontlie` (optional API key in `.env`)
- Reference sites in `README.md`

## Evaluation Standards & Baselines

### Teams
- **Home Team Floor**: Historically ~58–60% straight-up; any model below this is worse than guessing home court.
- **Model Selection Metric**: Use **Brier score** and **log-loss** (proper scoring rules). Never evaluate straight-up moneyline picks as if they paid even money or -110.
- **Closing Betting Lines (Gold Standard)**: Convert closing spread or moneyline to implied win probability. Beating -110 juice against real market lines requires >52.38% accuracy (54%+ over a large sample is strong).
- **Public Analytics Benchmarks**: FiveThirtyEight (historical) / DRatings / DunksAndThrees (EPM).

### Players
- **Per-36 / Per-Minute Efficiency Model**: $\text{Predicted Output} = \text{Minute-Weighted Stat per Minute} \times \text{Projected Minutes}$ (minutes drive ~70–80% of production variance).
- **Marcel / Simple Projection System**: Regresses prior-season output to realistic NBA league average with age adjustments.
- **Honest Evaluation**: Track both all-predicted-player MAE (including 0-point injury/DNP misses) and active-player MAE, plus bias and Spearman rank correlation.
- **Ultimate Benchmark**: Sportsbook consensus closing prop lines (DraftKings, FanDuel, Pinnacle) and DFS consensus aggregators (RotoGrinders, SaberSim, NumberFire).
