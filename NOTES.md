# BANG_BANG — NBA Projection Model

Durable record of decisions, what was tried, and what was NOT tried.
Keep this current — it exists so no experiment gets re-run.

## Scope (from AGENTS.md)
- Player component projections (PTS/REB/AST/STL/BLK) over **1 month → end of season**
- Team win projections over the same time spans
- Postseason series winners: **separate technique** (not started)
- Data sources: nba_api (primary, keyless), balldontlie (needs free API key in `.env`),
  basketball-reference/statmuse/cleaningtheglass/dunksandthrees/bball-index as references

## Environment
- uv project, Python 3.11, polars + sklearn + nba_api. Always `uv run`.
- Data cached to `data/raw/*.parquet` (gitignored). Fetch: `uv run python scripts/fetch_seasons.py`
  (2023-24, 2024-25, 2025-26; ~5 min, 91 API calls/season batch)
- **Holdout discipline: 2025-26 is the clean holdout season. 2024-25 in-sample for diagnosis.**
  2026-27 (live) fetched via `scripts/fetch_live.py`.
- Today = 2026-11-20. 2026-27 in progress (104 games played asof data fetch 10/26; 30 teams).
- **2026-11-20: third-party audit verified + fixed (see "Audit fixes" below). Baselines below
  were re-executed on 2026-11-20 and are the current settled numbers.**

## Layout
- `src/bang_bang/data/fetch.py` — nba_api fetchers (schedule, team logs, per-team player logs, season stats w/ AGE); league-wide log calls with retry/backoff + per-team fallback
- `src/bang_bang/data/build.py` — builds `games.parquet` (per-game, home/away box + poss/ortg/drtg) and `player_games.parquet`
- `src/bang_bang/data/filters.py` — shared `nba_team_ids`, `filter_nba_games`, `warmup_game_ids` (update-all), `prev_season`, `available_seasons`, `team_scheduled_games_in_window`
- `src/bang_bang/baselines/team_baselines.py` — home_floor, elo_538 (offseason reversion + b2b rest), netrtg_pyth (Log5 + shrinkage)
- `src/bang_bang/baselines/player_baselines.py` — per36_flat, per36_decay (minute-weighted, schedule-aware), marcel, fit_minutes_model (uncensored)
- `src/bang_bang/eval/metrics.py` — acc/brier/logloss/cal (teams; betting EV at -110 only with market probs); MAE/RMSE/bias/Spearman (players; zero-filled DNP pool)
- `scripts/eval_team.py [season]`, `scripts/eval_player_window.py <season> <prior> <asof>`, `scripts/eval_player.py [asof]`
- **Live entry points (added 2026-10-26):**
  - `scripts/fetch_live.py [season] [refresh]` — fetch an in-progress season (default 2026-27)
  - `scripts/predict.py [season] [asof] [horizon|eos]` — A/B-validates team config on the prior season
    (selects by Brier), walks to asof, predicts all remaining games + per-team proj. wins;
    player 30-day (or end-of-season) projections (marcel + per36_decay outer join,
    50/50 implicit+explicit minutes blend, schedule-based game counts)
  - `scripts/board.py [season]` — renders `data/predictions/board_{season}.html` widget (light/dark CSS)
  - Outputs in `data/predictions/` (gitignored): team_preds, team_preds_games, player_preds
- `tests/` (added 2026-11-20) — 12 tests: Brier/log-loss metrics, -110 EV, Log5 + away-team +
  monotone shrinkage, offseason reversion, b2b rest, minute-weighted decay, right-censoring/DNP
  retention, warmup game ids, schedule window counts. `uv run pytest` → 12 passed.
- `scripts/plot_benchmarks.py` (added 2026-11-20) — regenerates README benchmark charts in `DOCS/assets/`.

## Baselines — settled results

### Teams (game outcome, P(home win), walk-forward)
**Convention (unified 2026-11-20): UPDATE-ALL** — the tracker walks and updates on
ALL games; `warmup_game_ids` (10 prior games per team) selects only which games are
scored. The old skip-warmup convention (drop first 10 games before feeding the
tracker) scored ~1.8pp lower and is retired. eval_team.py, predict.py A/B, and
exp_team_blend.py all use this one convention. Selection metric: **Brier** (proper
scoring rule); acc/log-loss reported alongside.

Re-executed 2026-11-20 (post-fix code):
| baseline | 2025-26 acc | 2025-26 brier | 2025-26 logloss | 2024-25 acc | 2024-25 brier |
|---|---|---|---|---|---|
| home_floor (58%) | 0.555 | 0.2476 | 0.6884 | 0.550 | 0.2485 |
| **elo_538 (fresh+filtered)** | **0.675** | **0.2077** | **0.6025** | 0.659 | **0.2131** |
| netrtg_pyth (Log5+shrinkage) | **0.689** | 0.2079 | 0.6044 | 0.659 | 0.2149 |

- ELO config (new): K=20*(1+(MoV-10)/20) clamped [10,30], **home +75**, rest:
  b2b (days_off==1) **−40**, extra rest (3–14d) **+15**, >14d/None 0;
  **offseason reversion 25% toward 1500** (`regress_offseason`) between seasons.
- netrtg config (new): ORtg/DRtg → empirical-Bayes shrinkage `w = gp/(gp+15)` →
  Pythagorean exp 13.3 → **Log5 matchup** → home logit +0.30. The old version
  discarded the away team entirely and used a backwards shrinkage formula —
  fixed 2026-11-20 (0.616 → 0.689 holdout acc).
- **Default = elo_538 fresh+filtered.** netrtg_pyth is now a legitimate
  second-place baseline (best acc on 2025-26, slightly worse brier).

### Teams — live A/B (re-run 2026-11-20, on 2025-26 holdout, update-all warmup, metric=Brier)
| arm | acc | brier | logloss |
|---|---|---|---|
| fresh+unfiltered | 0.675 | 0.2081 | 0.6033 |
| **fresh+filtered (ships)** | **0.675** | **0.2077** | **0.6025** |
| carry+unfiltered | 0.681 | 0.2081 | 0.6052 |
| carry+filtered | 0.682 | 0.2080 | 0.6050 |

- **Carry vs fresh = NOISE BAND.** Paired bootstrap (10k, n=1220): acc diff +0.74pp
  CI95 [−1.0, +2.5] p≈0.44; brier diff +0.0003 CI95 [−0.0037, +0.0042] p≈0.92;
  logloss diff +0.0025 CI95 [−0.0071, +0.0122] p≈0.63.
- **VERDICT FLIPPED (2026-11-20):** deep-carry was originally shipped via the fake
  bet-EV metric (+0.348/u) despite *worse* Brier. Under proper Brier selection +
  offseason reversion, fresh+filtered wins (and is simpler — no multi-season walk).
  predict.py A/B now selects by Brier and shipped **fresh+filtered** on 2026-11-20.
  Do not re-try "carry is better" without a fresh A/B — this ordering is metric-dependent.
- Est. spread on the board = linear calibration of MoV vs **effective** ELO diff
  (home +75 and rest included, so P(home) and spread are consistent):
  ~0.047 pts/ELO (~21 ELO per point) over 1485 games on 2026-11-20. Not a market line.
- **Vegas line baseline NOT yet implemented** — ESPN public API does NOT expose historical
  spreads/totals. Options: balldontlie (key in `.env`, but odds endpoints are GOAT-tier
  401), or scraping. **Still the #1 missing baseline.**

### Teams — carry depth + netrtg blend (2026-10-26, scripts/exp_team_blend.py) — SUPERSEDED 2026-11-20
NOTE: this harness uses the UPDATE-ALL convention (warmup games update ELO,
only scoring is warmup-filtered) — now the single canonical convention.
Tuned w_elo × home_offset on 2024-25 in-sample (fresh walk); holdout = 2025-26:
| arm (2025-26 holdout) | acc | brier | betEV/u |
|---|---|---|---|
| ELO fresh, home=80 | 0.671 | 0.2086 | +0.343 |
| ELO carry 3-season, home=80 | 0.679 | 0.2111 | +0.357 |
| **ELO carry 3-season, home=100** | **0.678** | 0.2132 | **+0.356** |
| ELO fresh, home=100 (established) | 0.666 | 0.2116 | +0.333 |
- **netrtg_pyth blend: NO added value at the time** — tuned w_elo picked w=1.0 (no blend).
  With the netrtg model fixed (Log5 + shrinkage), the harness now re-tests the blend
  against the fixed baseline — re-run before re-declaring it dead.
- **home=80: NOT shipped** — strong in-sample but a tie on holdout → "basically the same"
  → kept the simpler offset. (Offset is now 75 in the new ELO defaults.)
- **Deep carry verdict SUPERSEDED**: see live A/B above (noise band, fresh ships on Brier).

### Players (30-day component totals; window eval, MAE + Spearman ranking)
Re-executed 2026-11-20 (post-fix code; minute-weighted rates, schedule-based game
counts, LEAGUE_AVG_PER36 pts=16.8; active ≥30 pool unless noted):
| window | per36_flat pts | per36_decay pts | marcel pts | decay ρ |
|---|---|---|---|---|
| 2025-26 @ 2025-12-01 (HOLDOUT) | 64.1 / ρ0.635 | **39.3** / **ρ0.772** | 47.1 / ρ0.648 | **0.772** |
| 2025-26 @ 2026-01-15 (HOLDOUT) | 73.3 / ρ0.605 | **47.5** / **ρ0.742** | 55.0 / ρ0.534 | **0.742** |
| 2024-25 @ 2024-12-01 (in-sample) | 54.9 / ρ0.701 | **31.6** / **ρ0.846** | 39.6 / ρ0.772 | **0.846** |

- **per36_decay is the default baseline** — best or tie MAE and best Spearman in all 3 windows.
- The fix package IMPROVED the Dec windows (45.7→39.3 on 2025-12-01; 41.1→31.6 on
  2024-12-01) but is slightly WORSE on the mid-Jan 2026 window (43.4→47.5 old→new).
  Net: stronger overall; the Jan window is the one to watch.
- Full-roster pool (incl. 0-point DNP/injury misses, scored as actual=0):
  2025-12-01 per36_decay MAE 42.1 (bias +27.6), marcel 59.7 — injury misses dominate
  the all-predicted pool; report both pools.
- Marcel's fixed league baseline (16.8 pts/36) puts its active-pool bias near zero
  (+0.5 on 2025-12-01) vs the old 10.8/36 prior that regressed everyone to bench level.

### Players — half-life sweep + minutes model
`scripts/exp_decay_sweep.py` (2026-10-26) — pts MAE improves monotonically with
half-life in all 3 windows: hl=14 45.7/44.6/41.1 → hl=28 45.1/43.4/39.5; Spearman
within noise. **SHIPPED hl=28** (predict_per36_decay default).

`scripts/exp_minutes_model.py` — explicit walk-forward regression of next-30d total
minutes on (m8, m30, gp30) vs implicit minutes (decay-weighted trailing × expected
games). ORIGINAL run (2026-10-26, pre-fix sample builder):
| window | implicit pts MAE | explicit | 50/50 blend |
|---|---|---|---|
| 2025-26 @ 2025-12-01 (HOLDOUT) | 45.1 | 36.6 | **37.7** |
| 2025-26 @ 2026-01-15 (HOLDOUT) | 43.4 | 43.9 | **40.1** |
| 2024-25 @ 2024-12-01 (in-sample) | 39.5 | 30.2 | **30.7** |

RE-EXECUTED 2026-11-20 (fixed sample builder: per-season chunks, right-censored
anchors dropped, fut==0 rows kept; minute-weighted rates; schedule game counts):
| window | implicit pts MAE | 50/50 blend | bias (implicit → blend) |
|---|---|---|---|
| 2025-26 @ 2025-12-01 (HOLDOUT) | 39.3 | **35.2** | +20.0 → +3.7 |
| 2025-26 @ 2026-01-15 (HOLDOUT) | 47.5 | **40.4** | +30.2 → +10.7 |
| 2024-25 @ 2024-12-01 (in-sample) | 31.6 | **28.1** | +18.0 → +3.3 |

- **50/50 minutes blend: SHIPPED (re-confirmed 2026-11-20)** — beats implicit on pts
  MAE in ALL 3 windows and collapses the positive bias; Spearman wins/ties.
  Wired into predict_per36_decay(minutes_model=fit_minutes_model(...)) in predict.py.
- fit_minutes_model now takes per-season frames (preferred) or auto-splits a single
  frame on >45-day gaps; `extract_minutes_samples` drops anchors within 30d of
  season end/cutoff and keeps DNP/injury zero-future rows (no survivorship bias).
- Explicit minutes with <30k training samples is unreliable (MAE 70.3 in the old
  single-prior-season fit) — always fit on >=2 full seasons (predict.py does:
  all pre-target seasons + current-season pre-asof).

## Data hygiene (found 2026-10-26, all handled in fetch.py/build.py/predict.py)
- **nba_api returns exact-duplicate rows for in-progress seasons** (2026-27: every team-log
  and player-log row doubled). Deduped: fetch.py `.unique()` on logs; build.py
  `.unique(subset=[game_id,team_id])` / `[game_id,player_id]`. Old seasons were clean.
- **ScheduleLeagueV2 includes non-NBA games**: 2025-26 had 12 (Oct preseason vs
  Loong-Lions/Jerusalem B.C./United + Feb "Team Melo/Stripes/Stars/World" 3x3-style),
  2026-27 has 1 (Trail Blazers vs "Lions"). games.parquet also includes playoffs + these
  junk games. predict.py filters walks to NBA teams = teams with >=15 scheduled games that season.
- Schedule has **TBD placeholder rows** (team ids 0, null names, Dec dates) and future-game
  `status` carries the tip-off time ("7:00 pm ET"), not "Scheduled". Use
  `status.str.starts_with("Final")` — "Final/OT" exists (5 games in 2026-27).
- 2026-27: 30 teams, 82-86 games each (1157 remaining + 104 played asof 10/26).

## Audit fixes — third-party audit, verified 2026-11-20
Audit claims checked against the code and re-run data. **All verified TRUE**
(unless noted); fixes applied in the 2026-11-20 patch set.

Verified fixes (claim → evidence):
1. **Fake bet-EV selection** — `metrics.py` scored straight-up picks at +100
   `(2*correct - bets)/bets` and predict.py selected A/B arms on it. → Now proper
   scoring rules only (Brier/log-loss); -110 EV computed ONLY when market probs
   supplied (tested in `tests/test_metrics_and_filters.py`). A/B re-decision:
   fresh+filtered ships (see live A/B above; paired bootstrap shows carry within noise).
2. **netrtg discarded the away team** — old code computed both win% then used
   `home_pred = preds[0]`; shrinkage `1/(1+0.1*max(gp-10,0))` was backwards
   (trusted 10-game samples fully). → Log5 + `gp/(gp+15)` shrinkage + home logit.
   Evidence: holdout acc 0.616 → 0.689, brier 0.238 → 0.2079.
3. **ELO: no offseason reversion / rest bonus inverted / spread excluded home court**
   — old: raw carry, +30 ELO/day off (cap 150) rewarding 8+ days off, spread
   calibrated without home (equal teams showed 64% + 0.0 spread). → 25% reversion,
   b2b −40 / extra-rest +15, spread on effective diff (home+rest included).
   Board now shows consistent P(home) ↔ spread (e.g. even matchup ≈ 55–56% + ~2–3 pts).
4. **Rookies erased by left-join onto marcel** — predict.py `marcel.join(decay,
   how="left")` dropped every player not in prior-season gp>=15 stats. → full outer
   join, per36_decay preferred when available. Evidence (2026-11-20 live run):
   6 true newcomers (2026 draft class, e.g. Caleb Wilson) retained via per36_decay;
   27 low-GP returners via marcel; 0 NULL ghost rows; Cooper Flagg (2025 rookie,
   in prior-season stats) retained via marcel.
5. **Minutes model right-censoring + survivorship + cross-season m8** — old builder
   truncated future targets in the last 29d before asof, dropped fut==0 rows
   (injured players), and let m8 pull from the prior season. → `extract_minutes_samples`
   (per-season chunks, last_valid_anchor, zero-future rows kept). Blend re-confirmed
   in all 3 windows with bias collapse (see minutes model section).
6. **Garbage-time rates / league prior / hardcoded games** — per-36 averaged unweighted
   per-game `stat/min*36` (a 2-min 4-pt cameo = 72 p36), LEAGUE_AVG_PER36 pts=10.8
   (NBA ≈ 16.8), GAMES_PER_MONTH=13.6 flat. → `sum(w*stat)/sum(w*min)`, 16.8 prior,
   `team_scheduled_games_in_window` from the real schedule (also unlocks `eos` horizon).
   Evidence: Dec-window MAE improved (45.7→39.3; 41.1→31.6).
7. **Cold-start warmup** — eval_team.py and predict.py dropped first 10 games BEFORE
   feeding the tracker (game 11 predicted at 1500). → unified UPDATE-ALL convention
   in `filters.warmup_game_ids`; all three harnesses agree.
8. **predict.py pipeline** — `use_carry=False` still walked prior games; `played` not
   NBA-filtered; `active`/`gp` not asof-filtered (leak on historical runs); `gp_2627`
   hardcoded. → all fixed (fresh path uses a clean tracker; `played` = NBA ∩ Final ∩
   date<asof; `pg_asof` filter; column renamed `gp`, board keeps legacy fallback).
9. **Hygiene** — AGENTS.md literally said "This is a football projection model." →
   now "NBA basketball projection model." board.py had no `:root` CSS fallback →
   light+dark vars added. `exp_team_blend.py` importlib-hacked private fns out of
   predict.py → helpers moved to `bang_bang.data.filters`. `tests/` (12 tests, all
   passing) added; `check_integrity.py` broken `pl.lit(0)` line removed; fetch.py
   30× per-team log loops (60 calls/season, no retry) → single league-wide calls
   with retry/backoff + per-team fallback.

Audit claims checked and found already-correct / not applicable:
- `eval_player.py` `actual_pts >= 30` filter hiding DNP misses → TRUE, now reports
  both pools (all-predicted with zero-filled actuals, and active≥30).
- "10–15 live weeks before declaring an edge" → applies to future Vegas-props logging
  (not yet implemented; still parked).

## Bugs found & fixed (do not re-investigate)
- nba_api `gameDate` is a **string** `MM/DD/YYYY HH:MM:SS` (schedule) / ISO (logs) — cast via strptime.
- `AVAILABLE_FLAG` arrives as **string** — cast before comparing to 1.
- `pl.concat(how="diagonal")` chokes on empty team frames (string dtypes) → use `diagonal_relaxed`.
- **GAMES_PER_MONTH**: teams play ~82/181 days → ~13.6 games per 30 days, NOT 4.3.
  The 4.3 error (treating it like weekly) made per-36 baselines predict 1/3 of reality.
- Polars `&` binds tighter than `==` in filters: always parenthesize `(col==x) & (col<y)`.
- polars DataFrames have no `.to_string()` — print the df directly.
- polars DataFrames have no `.round()` in this version — `with_columns([pl.col(c).round(1) ...])`.
- Background terminal sessions here may lack `~/.local/bin` on PATH — invoke uv by full path
  `/c/Users/steve/.local/bin/uv`.

## NOT yet tried (candidate next experiments)
1. **Vegas line baseline** — **parked 2026-10-26**: balldontlie key is in `.env`
   (BALLDONTLIE_API_KEY, free tier verified working) but odds/props endpoints are
   GOAT-tier only (401). ESPN scoreboard carries NO odds (even live). User chose to skip
   for now; requires either GOAT upgrade or a scraper before claiming "beats Vegas".
2. O/U win-rate metric on player totals (needs totals lines → same balldontlie dependency).
3. Postseason series model (separate technique per AGENTS.md).
4. DunksAndThrees EPM / Cleaning The Glass per-36 as *features* for a regression model.
(Tried & settled 2026-10-26: decay half-life sweep → hl=28; explicit minutes model →
50/50 blend shipped; ELO+netrtg blend → no added value; home-offset tuning → kept +100.)

## Conventions
- A baseline ships only if it beats the current default on held-out data; "basically the same" → keep the simpler one.
- **Model selection metric: Brier / log-loss (proper scoring rules). Never bet-EV without real closing lines.** (2026-11-20)
- **Single warmup convention: UPDATE-ALL** (walk + update on all games; score post-warmup via `warmup_game_ids`). Numbers from the old skip-warmup harness are NOT comparable. (2026-11-20)
- Record every experiment here (result + script + date).
- Run `uv run pytest` (12 tests) after touching baselines/metrics.
- No `.env` key committed; balldontlie key goes in `.env` as `BALLDONTLIE_API_KEY=...`.
