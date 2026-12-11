"""Live prediction entry point for BANG_BANG.

Usage: uv run python scripts/predict.py [season] [asof] [horizon_days|eos] [--allow-stale]
Defaults: season=2026-27, asof=today, horizon=30.

Guards & model selection:
  - Staleness guard: aborts if cached played logs are >5 days behind `asof`
    (preventing silent dropped games between cache date and `asof`) unless
    `--allow-stale` is explicitly passed.
  - Full-season A/B on the prior season (including games 1-10 so preseason
    carry is honestly evaluated alongside post-warmup accuracy) comparing:
      * elo_fresh
      * elo_carry (offseason-regressed 25%)
      * netrtg_carry (Log5 + empirical-Bayes shrinkage + prior-season carry)
      * blend_elo_netrtg (50/50 ELO carry + NetRtg carry)
    Selected by lowest Brier score.
  - 82-game standings normalization: accounts for unassigned NBA Cup TBD games
    by projecting any unscheduled games (<82) at the team's remaining win rate.
"""

from __future__ import annotations

import copy
import datetime
import math
import sys

import polars as pl

from bang_bang.baselines.injuries import build_injury_report
from bang_bang.baselines.player_baselines import (
    COMPONENTS,
    fit_minutes_model,
    predict_marcel,
    predict_per36_decay,
)
from bang_bang.baselines.team_baselines import EloTracker, NetRtgTracker
from bang_bang.data.build import build_games, build_player_games
from bang_bang.data.fetch import (
    RAW_DIR,
    fetch_injuries,
    fetch_player_positions,
    fetch_schedule,
)
from bang_bang.data.filters import (
    available_seasons,
    filter_nba_games,
    nba_team_ids,
    prev_season,
    team_scheduled_games_in_window,
)
from bang_bang.eval.metrics import team_outcome_metrics

PRED_DIR = RAW_DIR.parent / "predictions"
OFFSEASON_REVERT = 0.25
NETRTG_CARRY_GAMES = 12.0
REG_SEASON_GAMES = 82
MAX_STALE_DAYS = 5


def _prob_to_logit(p: float) -> float:
    p = min(max(p, 1e-5), 1.0 - 1e-5)
    return math.log(p / (1.0 - p))


def _walk_elo(tr: EloTracker, games: pl.DataFrame) -> None:
    for row in games.sort("game_date").iter_rows(named=True):
        tr.update(
            row["home_team_id"],
            row["away_team_id"],
            row["home_pts"],
            row["away_pts"],
            row["game_date"],
        )


def _walk_netrtg(tr: NetRtgTracker, games: pl.DataFrame) -> None:
    for row in games.sort("game_date").iter_rows(named=True):
        tr.update(
            row["home_team_id"],
            row["away_team_id"],
            row["home_pts"],
            row["away_pts"],
            row["poss"],
            row["poss_away"],
        )


def _deep_carry_elo(target_season: str, revert: float = OFFSEASON_REVERT) -> EloTracker:
    tr = EloTracker()
    for s in available_seasons():
        if s >= target_season:
            break
        games = build_games(s)
        sched_p = RAW_DIR / f"{s}_schedule.parquet"
        if sched_p.exists():
            games = filter_nba_games(games, nba_team_ids(fetch_schedule(s)))
        _walk_elo(tr, games)
        tr.regress_offseason(revert=revert)
    return tr


def _carry_netrtg(prior_games: pl.DataFrame, carry_games: float = NETRTG_CARRY_GAMES) -> NetRtgTracker:
    tr = NetRtgTracker()
    _walk_netrtg(tr, prior_games)
    tr.regress_offseason(carry_games=carry_games)
    return tr


def _eval_arm(
    games: pl.DataFrame,
    elo_tr: EloTracker | None,
    nr_tr: NetRtgTracker | None,
    w_elo: float,
) -> tuple[dict, list[tuple[float, float]]]:
    """Walk full season (including games 1-10) and return (metrics, calib_pairs)."""
    ordered = games.sort("game_date")
    preds: list[float] = []
    calib: list[tuple[float, float]] = []

    for row in ordered.iter_rows(named=True):
        p_elo = elo_tr.predict(row["home_team_id"], row["away_team_id"], row["game_date"]) if elo_tr else 0.5
        p_nr = nr_tr.predict(row["home_team_id"], row["away_team_id"]) if nr_tr else 0.5
        p = w_elo * p_elo + (1.0 - w_elo) * p_nr
        preds.append(p)
        calib.append((_prob_to_logit(p), float(row["home_pts"]) - float(row["away_pts"])))

        if elo_tr is not None:
            elo_tr.update(
                row["home_team_id"],
                row["away_team_id"],
                row["home_pts"],
                row["away_pts"],
                row["game_date"],
            )
        if nr_tr is not None:
            nr_tr.update(
                row["home_team_id"],
                row["away_team_id"],
                row["home_pts"],
                row["away_pts"],
                row["poss"],
                row["poss_away"],
            )

    scored = ordered.with_columns(pl.Series("p", preds))
    return team_outcome_metrics(scored, "p"), calib


def _combine_player_preds(marcel: pl.DataFrame, decay: pl.DataFrame) -> pl.DataFrame:
    """Full outer join between marcel and decay so rookies are never dropped."""
    if len(decay) == 0:
        return marcel.with_columns(pl.lit("marcel").alias("source")).drop("reg", strict=False)
    if len(marcel) == 0:
        return decay.with_columns(pl.lit("per36_decay").alias("source"))

    joined = marcel.drop("reg", strict=False).join(
        decay, on="player_id", how="full", suffix="_decay"
    )
    exprs = [
        pl.coalesce([pl.col("player_id"), pl.col("player_id_decay")]).alias("player_id"),
        pl.coalesce([pl.col("player_name_decay"), pl.col("player_name")]).alias("player_name"),
        pl.when(pl.col("pred_pts_decay").is_not_null())
        .then(pl.lit("per36_decay"))
        .otherwise(pl.lit("marcel"))
        .alias("source"),
    ]
    for c in COMPONENTS:
        exprs.append(
            pl.coalesce([pl.col(f"pred_{c}_decay"), pl.col(f"pred_{c}")]).alias(f"pred_{c}")
        )
    return joined.select(exprs)


def _apply_live_ir_availability(
    player_preds: pl.DataFrame,
    season: str,
    games: pl.DataFrame,
    pg_asof: pl.DataFrame,
    sched: pl.DataFrame,
    asof: datetime.date,
    horizon_days: int,
) -> pl.DataFrame:
    """Scale player projections by schedule-aware IR availability on live runs."""
    inj_raw = fetch_injuries(season)
    positions_df = fetch_player_positions(season)
    rep = build_injury_report(
        injuries_df=inj_raw,
        games=games,
        player_games=pg_asof,
        positions_df=positions_df,
        schedule=sched,
        asof=asof,
        horizon_days=horizon_days,
    )
    ir_cols = rep.filter(pl.col("player_id").is_not_null()).select([
        pl.col("player_id").cast(pl.Int32).alias("player_id"),
        pl.col("fantasy_status").alias("ir_status"),
        pl.col("return_date").alias("ir_return_date"),
        pl.col("future_avail_pct"),
    ])
    joined = player_preds.join(ir_cols, on="player_id", how="left").with_columns([
        pl.col("ir_status").fill_null(""),
        pl.col("future_avail_pct").fill_null(1.0),
    ])
    return joined.with_columns([
        (pl.col(f"pred_{c}") * pl.col("future_avail_pct")).alias(f"pred_{c}")
        for c in COMPONENTS
    ])


def main(
    season: str,
    asof: datetime.date | None = None,
    horizon: str = "30",
    allow_stale: bool = False,
    apply_ir: bool = True,
):
    asof = asof or datetime.date.today()
    prior = prev_season(season)
    pre_prior = prev_season(prior)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    sched = fetch_schedule(season)
    sched_prior = fetch_schedule(prior)
    nba_cur = nba_team_ids(sched)
    nba_prior = nba_team_ids(sched_prior)

    # ---------------- current season: played (< asof, NBA-only) + staleness guard
    cur = build_games(season)
    played = (
        filter_nba_games(cur, nba_cur)
        .filter(pl.col("status").str.starts_with("Final"))
        .filter(pl.col("game_date") < asof)
        .sort("game_date")
    )

    if len(played) > 0:
        last_played_date = played["game_date"].max()
        stale_days = (asof - last_played_date).days
        if stale_days > MAX_STALE_DAYS:
            msg = (
                f"STALE CACHE: {season} played logs end on {last_played_date} "
                f"({stale_days} days behind asof={asof}). Running with stale logs "
                f"drops all games played between {last_played_date} and {asof}.\n"
                f"Refresh first: uv run python scripts/fetch_live.py {season} 1\n"
                f"(Or pass --allow-stale to override.)"
            )
            if not allow_stale:
                raise RuntimeError(msg)
            print(f"WARNING: {msg}")
    else:
        last_played_date = None

    future = (
        filter_nba_games(sched, nba_cur)
        .filter(pl.col("game_date") >= asof)
        .filter(~pl.col("status").str.starts_with("Final"))
        .sort("game_date")
    )
    avg_gp = (2.0 * len(played)) / max(len(nba_cur), 1)
    print(
        f"asof={asof}  last_played={last_played_date}  "
        f"{season}: {len(played)} NBA games played (~{avg_gp:.1f}/team), {len(future)} scheduled remaining"
    )

    # ---------------- full-season A/B on prior season (includes early-season games 1-10)
    prior_games = filter_nba_games(build_games(prior), nba_prior).sort("game_date")
    has_pre_prior = (RAW_DIR / f"{pre_prior}_games.parquet").exists()
    pre_prior_games = (
        filter_nba_games(build_games(pre_prior), nba_team_ids(fetch_schedule(pre_prior)))
        if has_pre_prior and (RAW_DIR / f"{pre_prior}_schedule.parquet").exists()
        else None
    )

    elo_carry_prior = _deep_carry_elo(prior)
    nr_carry_prior = _carry_netrtg(pre_prior_games) if pre_prior_games is not None else NetRtgTracker()

    arm_specs = {
        "elo_fresh": (lambda: EloTracker(), lambda: None, 1.0),
        "elo_carry": (lambda: copy.deepcopy(elo_carry_prior), lambda: None, 1.0),
        "netrtg_carry": (lambda: None, lambda: copy.deepcopy(nr_carry_prior), 0.0),
        "blend_elo_netrtg": (
            lambda: copy.deepcopy(elo_carry_prior),
            lambda: copy.deepcopy(nr_carry_prior),
            0.5,
        ),
    }

    results: dict[str, dict] = {}
    calib_by_arm: dict[str, list[tuple[float, float]]] = {}
    print(f"\nA/B on {prior} (full season incl. early games, metric=Brier):")
    for name, (ef, nf, w_elo) in arm_specs.items():
        m, calib = _eval_arm(prior_games, ef(), nf(), w_elo)
        results[name] = m
        calib_by_arm[name] = calib
        print(
            f"  {name:18s} acc={m['acc']:.3f} brier={m['brier']:.4f} "
            f"logloss={m['logloss']:.4f} cal={m['cal_err']:+.3f} (n={m['n']})"
        )

    winner = min(results, key=lambda k: results[k]["brier"])
    # Early-season guard: never discard preseason carry over a <0.001 Brier noise tie
    if winner == "elo_fresh" and avg_gp < 15.0:
        best_carry = min(
            ("elo_carry", "netrtg_carry", "blend_elo_netrtg"),
            key=lambda k: results[k]["brier"],
        )
        if results[best_carry]["brier"] - results["elo_fresh"]["brier"] <= 0.0015:
            print(
                f"  -> early-season tie ({results['elo_fresh']['brier']:.4f} vs "
                f"{results[best_carry]['brier']:.4f}): preferring {best_carry}"
            )
            winner = best_carry
    print(f"  -> shipping: {winner}")

    # ---------------- live trackers walked to asof
    w_elo = arm_specs[winner][2]
    live_elo: EloTracker | None = None
    live_nr: NetRtgTracker | None = None
    if w_elo > 0.0:
        live_elo = _deep_carry_elo(season) if winner != "elo_fresh" else EloTracker()
    if w_elo < 1.0:
        live_nr = _carry_netrtg(prior_games)

    calib = list(calib_by_arm[winner])
    for row in played.iter_rows(named=True):
        p_e = live_elo.predict(row["home_team_id"], row["away_team_id"], row["game_date"]) if live_elo else 0.5
        p_n = live_nr.predict(row["home_team_id"], row["away_team_id"]) if live_nr else 0.5
        p_comb = w_elo * p_e + (1.0 - w_elo) * p_n
        calib.append((_prob_to_logit(p_comb), float(row["home_pts"]) - float(row["away_pts"])))
        if live_elo is not None:
            live_elo.update(
                row["home_team_id"],
                row["away_team_id"],
                row["home_pts"],
                row["away_pts"],
                row["game_date"],
            )
        if live_nr is not None:
            live_nr.update(
                row["home_team_id"],
                row["away_team_id"],
                row["home_pts"],
                row["away_pts"],
                row["poss"],
                row["poss_away"],
            )

    # Calibrate spread (home - away pts) directly on model log-odds so spread & P(home) always agree
    num = sum(lg * mov for lg, mov in calib)
    den = sum(lg * lg for lg, _ in calib)
    pts_per_logit = num / den if den else 7.5
    print(f"spread calibration: {pts_per_logit:.2f} pts per logit over {len(calib)} games")

    # ---------------- per remaining game
    rows = []
    for row in future.iter_rows(named=True):
        p_e = live_elo.predict(row["home_team_id"], row["away_team_id"], row["game_date"]) if live_elo else 0.5
        p_n = live_nr.predict(row["home_team_id"], row["away_team_id"]) if live_nr else 0.5
        p = w_elo * p_e + (1.0 - w_elo) * p_n
        spread = pts_per_logit * _prob_to_logit(p)
        rows.append({
            "game_id": row["game_id"],
            "game_date": row["game_date"],
            "home_team": row["home_team_name"],
            "away_team": row["away_team_name"],
            "p_home": round(p, 4),
            "p_away": round(1.0 - p, 4),
            "elo_home": round(live_elo.ratings.get(row["home_team_id"], 1500.0), 1) if live_elo else 1500.0,
            "elo_away": round(live_elo.ratings.get(row["away_team_id"], 1500.0), 1) if live_elo else 1500.0,
            "est_spread_pts": round(spread, 1),  # + = home favored
            "model_name": winner,
        })
    team_preds = pl.DataFrame(rows)

    id2name_df = (
        sched.select(["home_team_id", "home_team_name"])
        .unique()
        .vstack(
            sched.select(["away_team_id", "away_team_name"]).rename(
                {"away_team_id": "home_team_id", "away_team_name": "home_team_name"}
            )
        )
        .unique()
    )
    id2name = {r["home_team_id"]: r["home_team_name"] for r in id2name_df.iter_rows(named=True)}

    tw: dict[str, float] = {}
    tl: dict[str, float] = {}
    for row in team_preds.iter_rows(named=True):
        tw[row["home_team"]] = tw.get(row["home_team"], 0.0) + row["p_home"]
        tw[row["away_team"]] = tw.get(row["away_team"], 0.0) + row["p_away"]
        tl[row["away_team"]] = tl.get(row["away_team"], 0.0) + row["p_home"]
        tl[row["home_team"]] = tl.get(row["home_team"], 0.0) + row["p_away"]

    wins: dict[str, int] = {}
    losses: dict[str, int] = {}
    for r in played.select(["home_team_id", "away_team_id", "home_pts", "away_pts"]).iter_rows(named=True):
        h = id2name.get(r["home_team_id"], str(r["home_team_id"]))
        a = id2name.get(r["away_team_id"], str(r["away_team_id"]))
        if r["home_pts"] > r["away_pts"]:
            wins[h] = wins.get(h, 0) + 1
            losses[a] = losses.get(a, 0) + 1
        else:
            wins[a] = wins.get(a, 0) + 1
            losses[h] = losses.get(h, 0) + 1

    proj_rows = []
    for name in sorted(set(list(tw) + list(wins))):
        w_cur, l_cur = wins.get(name, 0), losses.get(name, 0)
        pw, pl_ = tw.get(name, 0.0), tl.get(name, 0.0)
        rem_sched = pw + pl_
        # Account for unassigned NBA Cup TBD games so final pace reflects an 82-game season
        tbd_games = max(0.0, REG_SEASON_GAMES - (w_cur + l_cur + rem_sched))
        if tbd_games > 0 and rem_sched > 0:
            rem_wp = pw / rem_sched
            pw += tbd_games * rem_wp
            pl_ += tbd_games * (1.0 - rem_wp)
        proj_rows.append({
            "team": name,
            "record": f"{w_cur}-{l_cur}",
            "proj_remaining_wins": round(pw, 1),
            "proj_remaining_losses": round(pl_, 1),
            "proj_final_wins": round(w_cur + pw, 1),
            "proj_final_losses": round(l_cur + pl_, 1),
        })
    team_wins = pl.DataFrame(proj_rows).sort("proj_final_wins", "team", descending=[True, False])
    team_wins.write_parquet(PRED_DIR / f"{season}_team_preds.parquet")
    team_preds.write_parquet(PRED_DIR / f"{season}_team_preds_games.parquet")

    # ---------------- player projections (strictly < asof, rookies retained)
    if horizon.lower() == "eos" and len(future) > 0:
        end_date = future["game_date"].max() + datetime.timedelta(days=1)
        horizon_days = float(max((end_date - asof).days, 1))
    else:
        horizon_days = float(horizon)
        end_date = asof + datetime.timedelta(days=int(round(horizon_days)))

    team_games_map = team_scheduled_games_in_window(sched, asof, end_date, nba_cur)

    pg_all = build_player_games(season)
    pg_asof = pg_all.filter(pl.col("game_date") < asof)
    pg_reg_asof = pg_asof.filter(~pl.col("game_id").cast(pl.String).str.starts_with("001"))
    prev_stats = pl.read_parquet(RAW_DIR / f"{prior}_season_stats.parquet")
    # Exclude preseason-only players who haven't appeared in regular-season games when reg season has started
    active_src = pg_reg_asof if len(pg_reg_asof) > 0 else pg_asof
    active = set(active_src["player_id"].to_list())

    train_frames = [build_player_games(s) for s in available_seasons() if s < season]
    train_frames.append(pg_asof)
    minutes_model = fit_minutes_model(train_frames, cutoff_date=asof)

    marcel = predict_marcel(pg_asof, prev_stats, asof, horizon_days=horizon_days).filter(
        pl.col("player_id").is_in(list(active))
    )
    decay = predict_per36_decay(
        pg_asof,
        asof,
        half_life=28.0,
        minutes_model=minutes_model,
        horizon_days=horizon_days,
        team_games_map=team_games_map,
    ).filter(pl.col("player_id").is_in(list(active)))

    combined = _combine_player_preds(marcel, decay)
    gp = (
        active_src.sort("game_date")
        .group_by("player_id")
        .agg(
            pl.len().alias("gp"),
            pl.col("team_abbrev").last().alias("team_abbrev"),
        )
    )
    player_preds = (
        combined.join(gp, on="player_id", how="left")
        .with_columns(pl.lit(int(round(horizon_days))).alias("horizon_days"))
    )
    is_live_asof = abs((datetime.date.today() - asof).days) <= 7
    if apply_ir and is_live_asof:
        player_preds = _apply_live_ir_availability(
            player_preds,
            season=season,
            games=cur,
            pg_asof=pg_asof,
            sched=sched,
            asof=asof,
            horizon_days=int(round(horizon_days)),
        )
    else:
        player_preds = player_preds.with_columns([
            pl.lit("").alias("ir_status"),
            pl.lit(None, dtype=pl.Date).alias("ir_return_date"),
            pl.lit(1.0).alias("future_avail_pct"),
        ])
    player_preds = player_preds.sort("pred_pts", descending=True)
    player_preds.write_parquet(PRED_DIR / f"{season}_player_preds.parquet")

    # ---------------- console summary
    print(f"\n== {season} projected final standings (top 15, model={winner}) ==")
    print(team_wins.head(15))
    print("\n== next 12 games ==")
    print(
        team_preds.head(12).select(
            ["game_date", "away_team", "home_team", "p_home", "est_spread_pts"]
        )
    )
    print(
        f"\n== top 25 players by projected {int(round(horizon_days))}-day points "
        f"(sources: {player_preds['source'].unique().sort().to_list()}) =="
    )
    print(
        player_preds.head(25)
        .select(["player_name", "team_abbrev", "gp", "source", "pred_pts", "pred_reb", "pred_ast"])
        .with_columns([pl.col(c).round(1) for c in ["pred_pts", "pred_reb", "pred_ast"]])
    )


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    s = args[0] if len(args) > 0 else "2026-27"
    a = datetime.date.fromisoformat(args[1]) if len(args) > 1 else None
    h = args[2] if len(args) > 2 else "30"
    main(
        s,
        a,
        h,
        allow_stale="--allow-stale" in flags,
        apply_ir="--no-ir" not in flags,
    )
