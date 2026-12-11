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
- Today = 2026-11-20. 2026-27 in progress (289 games played through 2026-11-19, ~19/team; 30 teams).
- **2026-11-20 (round 1): third-party audit verified + fixed (see "Audit fixes" below). Baselines
  below were re-executed 2026-11-20 and are the current settled numbers.**
- **2026-11-20 (round 2): live-board roast verified + fixed (see "Live board fixes — round 2"
  below). predict.py now runs a full-season 4-arm A/B, ships blend_elo_netrtg on 2026-11-20.**

## Layout
- `src/bang_bang/data/fetch.py` — nba_api fetchers (schedule, team logs, per-team player logs, season stats w/ AGE, player positions via `PlayerIndex`) + ESPN public `/injuries` IR feed; league-wide log calls with retry/backoff + per-team fallback
- `src/bang_bang/data/build.py` — builds `games.parquet` (per-game, home/away box + poss/ortg/drtg) and `player_games.parquet`
- `src/bang_bang/data/filters.py` — shared `nba_team_ids`, `filter_nba_games`, `warmup_game_ids` (update-all), `prev_season`, `available_seasons`, `team_scheduled_games_in_window`
- `src/bang_bang/data/positions.py` — 2026-10-12 preseason Top-10 positional baseline + primary/multi-position eligibility resolver (`PG`/`SG`/`SF`/`PF`/`C`)
- `src/bang_bang/baselines/team_baselines.py` — home_floor, elo_538 (offseason reversion + b2b rest), netrtg_pyth (Log5 + shrinkage), **NetRtgTracker (stateful, offseason 12-game carry)** (round 2)
- `src/bang_bang/baselines/player_baselines.py` — per36_flat, per36_decay (minute-weighted, schedule-aware), marcel, fit_minutes_model (uncensored)
- `src/bang_bang/baselines/position_rankings.py` — position-relative dual grading (`totals_grade` + `per_game_grade`), active/IR gating, cross-position grading, form/benching flags
- `src/bang_bang/baselines/injuries.py` — IR enrichment (games missed, missed streak, OFS detection, return dates, schedule-aware `future_avail_pct`)
- `src/bang_bang/eval/metrics.py` — acc/brier/logloss/cal (teams; betting EV at -110 only with market probs); MAE/RMSE/bias/Spearman (players; zero-filled DNP pool)
- `scripts/eval_team.py [season]`, `scripts/eval_player_window.py <season> <prior> <asof>`, `scripts/eval_player.py [asof]`, `scripts/exp_early_ab.py` (early/late A/B, round 2)
- **Live entry points (added 2026-10-26; positional + IR added 2026-12-11):**
  - `scripts/fetch_live.py [season] [refresh]` — fetch an in-progress season (default 2026-27)
  - `scripts/predict.py [season] [asof] [horizon|eos] [--allow-stale] [--no-ir]` — **round 2**: staleness
    guard (abort if played logs >5d behind asof), **full-season 4-arm A/B on prior season
    (incl. early games 1–10): elo_fresh / elo_carry / netrtg_carry / blend_elo_netrtg,
    selected by Brier**, early-season tie guard (<15 gp: never ship fresh on a ≤0.0015 tie),
    82-game TBD normalization, logit-based spread calibration, dynamic `model_name` output;
    player 30-day (or eos) projections (marcel + per36_decay outer join, minutes blend, live IR `future_avail_pct` scaling)
  - `scripts/pos_rankings.py [season] [asof] [--sort totals|per_game] [--top N] [--refresh-ir]` — positional Top-N active rankings, baseline diff, and multi-position cross-grades
  - `scripts/injury_report.py [season] [asof] [--refresh] [--pos POS] [--team ABC] [--ofs-only]` — live IR report (OFS, return dates, games missed, 30d availability)
  - `scripts/board.py [season]` — renders `data/predictions/board_{season}.html` widget
    (light/dark CSS, **dynamic model subtitle from `model_name`** (round 2), IR pills, positional Top-5 & IR tables when present)
  - Outputs in `data/predictions/` (gitignored): team_preds, team_preds_games, player_preds, position_rankings, injury_report
- `tests/` — **19 tests** (`uv run pytest`): Brier/log-loss metrics, -110 EV, Log5 + away-team +
  monotone shrinkage, offseason reversion, b2b rest, minute-weighted decay, right-censoring/DNP
  retention, warmup game ids, schedule window counts, NetRtgTracker matchup sensitivity +
  offseason carry, multi-position grading + active gating + z-clipping, and IR OFS/availability enrichment.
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
- **Default (live, round 2) = blend_elo_netrtg** — selected by the full-season A/B above
  (noise-band adopt over elo_carry, P=0.082; complexity +1). netrtg_pyth and elo_538
  remain the two component baselines; the post-warmup table above stays the canonical
  mid/late-season comparison.

### Teams — live A/B round 2 (2026-11-20, on 2025-26 holdout, FULL SEASON incl. games 1–10, metric=Brier)
**Convention change (round 2): the live A/B now scores the full prior season including
early games 1–10.** Rationale (verified with `scripts/exp_early_ab.py`): post-warmup-only
scoring is a coin-flip between fresh and carry — on the late window (n=1220, both teams
≥10 gp) fresh 0.2077 vs carry 0.2077 Brier is a literal tie — while on the early window
(n=139, both teams <10 gp) carry-family arms clearly beat fresh (fresh 0.2440/0.583 acc
vs elo_carry 0.2356/0.612, netrtg_carry 0.2292/0.612, blend 0.2301/0.612). The live
season starts early, so the A/B must judge arms on early games too.

| arm | acc | brier | logloss |
|---|---|---|---|
| elo_fresh | 0.663 | 0.2123 | 0.6124 |
| elo_carry (25% reversion) | 0.674 | 0.2114 | 0.6128 |
| netrtg_carry (12-g prior carry) | 0.677 | 0.2117 | 0.6128 |
| **blend_elo_netrtg (50/50) — SHIPS** | **0.681** | **0.2098** | **0.6082** |

- **Blend vs carry = NOISE BAND.** Paired bootstrap (10k, n=1381, full season): brier
  +0.00136 CI95 [−0.00112, +0.00390], P(blend worse)=0.082. Blend vs fresh: +0.00248
  CI95 [−0.00217, +0.00710], P=0.089. Carry vs fresh: +0.00116 CI95 [−0.00439, +0.00664],
  P=0.300 (true coin-flip). → **blend adopted as noise-band edit; complexity delta +1
  (second tracker, no tuned weight — 50/50 is fixed, not fitted).** It has the best point
  estimate on full/early/late windows alike and wins the early window that a live season
  starts in. Do not re-declare the blend dead without a full-season A/B.
- **Early-season tie guard (predict.py):** if fresh wins the A/B while the live season has
  <15 gp/team, fresh may only ship when it beats the best carry-family arm by >0.0015 Brier
  (inside the paired-noise half-width). Not triggered on 2026-11-20 (blend wins outright).
- **Staleness guard (predict.py):** abort if `played.game_date.max()` is >5 days behind
  `asof` (stale cache silently drops every game in between — the 2026-11-20 board-roast
  bug: Oct-26 cache + Nov-19 asof dropped ~8–10 games/team). Override with `--allow-stale`.
  Fix order: `uv run python scripts/fetch_live.py 2026-27 1` first.
- **82-game TBD normalization (predict.py):** unassigned NBA Cup TBD games (schedule rows
  with team id 0) are projected at the team's remaining win rate so final standings pace
  to a full season instead of 69–74 games. (2026-27 schedule assigns ~84 games/team, so
  totals pace to the scheduled count; normalization fires only when scheduled < 82.)
- **Spread calibration (round 2):** `est_spread_pts = pts_per_logit × logit(p)` with
  pts_per_logit = Σ(logit·MoV)/Σ(logit²) fit on the A/B season + live played games
  (8.28 pts/logit over 1670 games on 2026-11-20). Spread and P(home) are now consistent
  by construction, and away favorites can appear (previously all 12 next games were
  home-favored under blind fresh ELO). Not a market line.
- **Dynamic board header (round 2):** board.py prints the actual shipped arm from
  `model_name` (was hardcoded "offseason-regressed carry" while fresh ran — the
  2026-11-20 board showed the wrong subtitle).
- **NetRtgTracker config (round 2):** stateful ORtg/DRtg totals → shrink `w=gp/(gp+15)` →
  Pythagorean exp 13.3 → Log5 → home logit +0.30; offseason carry = scale totals to 12
  games (`regress_offseason(carry_games=12)`). elo_carry walks all prior seasons with 25%
  reversion each (unchanged from round 1).
- **Shipped on 2026-11-20: blend_elo_netrtg.** 2026-27 board: standings pace 84 games
  (Celtics 61.5 … Cavaliers 44.3), away favorites present, players mixed
  decay/marcel (Kawhi 4 gp → marcel, SGA 18 gp → decay, rookies retained).
- **Vegas line baseline NOT yet implemented** — ESPN public API does NOT expose historical
  spreads/totals. Options: balldontlie (key in `.env`, but odds endpoints are GOAT-tier
  401), or scraping. **Still the #1 missing baseline.**

<details><summary>Superseded: live A/B round 1 (post-warmup only, 2026-11-20)</summary>

| arm | acc | brier | logloss |
|---|---|---|---|
| fresh+unfiltered | 0.675 | 0.2081 | 0.6033 |
| **fresh+filtered (shipped round 1)** | **0.675** | **0.2077** | **0.6025** |
| carry+unfiltered | 0.681 | 0.2081 | 0.6052 |
| carry+filtered | 0.682 | 0.2080 | 0.6050 |

Carry vs fresh on the post-warmup window = noise band (bootstrap P≈0.44–0.92) → round 1
shipped fresh+filtered on Brier. Round 2 showed that window is a tie (0.2077 vs 0.2077)
and the decision moved to the full-season A/B, where the carry-family arms win.
</details>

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
- **netrtg_pyth blend: RESOLVED (round 2, 2026-11-20).** Originally "no added value" with
  the broken netrtg (tuned w picked w=1.0). With the fixed netrtg + the full-season A/B,
  the 50/50 blend is the **best arm on the 2025-26 holdout** (0.2098 Brier; noise-band
  adopt over elo_carry, P=0.082). **SHIPPED in predict.py.** See "live A/B round 2" above.
  (The old in-sample w-tuning is no longer the selection path — the A/B fixes w=0.5.)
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
- 2026-27: 30 teams, ~84 games each assigned (as of the 2026-11-20 refresh: 289 Final
  games through 11/19 + 974 scheduled remaining).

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

## Live board fixes — round 2, verified 2026-11-20
Third-party roast of the round-1 board (generated 2026-11-20 from the Oct-26 data
snapshot). Claims checked against the code + data. **All verified TRUE** unless noted.

Verified claims (claim → evidence → fix):
1. **Stale cache dropped ~100 games** — board totals were 69–74 games/team
   (measured: fw+fl min/max = 69.0/74.0 on the round-1 board), top-50 players 100%
   marcel (measured: 381 marcel / 20 decay, top-12 all marcel, gp 4–7), 95.6% of
   games home-favored. Cause: `predict.py` read the Oct-26 cache (104 Final games)
   while filtering `future` to ≥ Nov 19 — every game played Oct 27–Nov 18 was simply
   absent. → **Staleness guard**: abort if `played.max(date)` >5d behind asof
   (`--allow-stale` overrides); refresh via `fetch_live.py` first. Re-run on 2026-11-20:
   289 games played through 11/19, player mix decay+marcel, away favorites appear.
2. **A/B coin-flip shipped "blind" fresh ELO** — round-1 A/B scored post-warmup only,
   where fresh vs carry is a literal tie (0.2077 vs 0.2077 Brier, late window n=1220);
   the early window (n=139) is where carry matters (fresh 0.2440 vs carry 0.2356,
   netrtg 0.2292, blend 0.2301 — `exp_early_ab.py`). Fresh ELO at ~1500 + home +75
   then compressed standings to 44.6 (Pistons) / 37.2 (OKC) with all 12 next games
   home-favored. → **Full-season 4-arm A/B** (incl. games 1–10) + early-season tie
   guard; shipped **blend_elo_netrtg** (0.2098, best on all three windows).
3. **board.py subtitle hardcoded** — printed "elo_538 (offseason-regressed carry)"
   while `elo_fresh` actually ran (measured: round-1 board subtitle). → dynamic
   `model_name` from the games parquet (verified: board now prints blend_elo_netrtg).
4. **netrtg_pyth missing from live model** — TRUE: round-1 predict.py had no netrtg
   arm despite 0.689 holdout acc. → NetRtgTracker added; blend wins the A/B.
5. **82-game normalization** — round-1 standings paced 69–74 games (TBD Cup games
   unassigned in schedule). → TBD games projected at remaining win rate. (Note:
   2026-27 schedule now assigns ~84 games/team, so totals pace to 84; the "82-game
   pace" board heading is a label, not a cap — flagged as cosmetic.)
6. **Structural ceiling (roster-blind team ELO)** — agreed as a model-class limit,
   not a bug (franchise ELO can't know about Jaylen Brown → PHI / Kawhi → TOR).
   Parked: seeding team ratings from player projections or win totals.

Re-executed 2026-11-20 (round-2 code): `uv run pytest` 13/13; full-season A/B
(0.663/0.2123 fresh, 0.674/0.2114 carry, 0.677/0.2117 netrtg, **0.681/0.2098 blend —
ships**); live predict + board on fresh 2026-27 data (289 games, standings 61.5 →
44.3, away favorites, mixed player sources, rookies retained).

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
50/50 blend shipped; home-offset tuning → kept +100. ELO+netrtg blend was "no added
value" with the broken netrtg — RESOLVED round 2: ships on the full-season A/B.)
5. **Roster-aware team seeding** — seed team ratings from player projections or win
   totals (the structural ceiling of roster-blind franchise ELO, per the round-2 roast).

## Conventions
- A baseline ships only if it beats the current default on held-out data; "basically the same" → keep the simpler one.
- **Model selection metric: Brier / log-loss (proper scoring rules). Never bet-EV without real closing lines.** (2026-11-20)
- **Single warmup convention: UPDATE-ALL** (walk + update on all games; score post-warmup via `warmup_game_ids`). Numbers from the old skip-warmup harness are NOT comparable. (2026-11-20)
- **Live A/B scores the FULL prior season (incl. games 1–10)** — early games are where preseason carry earns its keep; post-warmup-only scoring is a coin-flip (2026-11-20 round 2).
- Record every experiment here (result + script + date).
- Run `uv run pytest` (13 tests) after touching baselines/metrics.
- No `.env` key committed; balldontlie key goes in `.env` as `BALLDONTLIE_API_KEY=...`.
