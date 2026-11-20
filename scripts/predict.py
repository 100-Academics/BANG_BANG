"""Live prediction entry point for BANG_BANG.

Usage: uv run python scripts/predict.py [season] [asof] [horizon_days|eos]
Defaults: season=2026-27, asof=today, horizon=30.

Teams (elo_538 default baseline):
  1. A/B on the prior season (holdout), 4 arms:
       fresh/carry x unfiltered/filtered, scored with proper update-all
       warmup (10-game warmup per team) and selected by lowest Brier score.
  2. Winning config walks forward to `asof`; predicts P(home win) for every
     remaining scheduled NBA game and per-team projected wins/final record.
  3. Est. point spread: linear calibration of actual MoV on effective ELO diff
     (INCLUDING home-court advantage and rest adjustment) so spread and win
     probability are always consistent.

Players:
  - marcel (prior-season stats, gp>=15, regressed, age-adjusted) — season-start
  - per36_decay (hl=28d, minute-weighted rates, schedule-aware 50/50
    implicit+explicit minutes blend, needs >=8 games) takes over once eligible
  - outer join between marcel and per36_decay so rookies and returning players
    are never dropped once active
  - strict `game_date < asof` filtering to prevent leakage on historical runs

Outputs (gitignored):
  data/predictions/{season}_team_preds.parquet        (projected standings)
  data/predictions/{season}_team_preds_games.parquet  (per remaining game)
  data/predictions/{season}_player_preds.parquet
"""

from __future__ import annotations

import copy
import datetime
import sys

import polars as pl

from bang_bang.baselines.player_baselines import (
    COMPONENTS,
    fit_minutes_model,
    predict_marcel,
    predict_per36_decay,
)
from bang_bang.baselines.team_baselines import EloTracker
from bang_bang.data.build import build_games, build_player_games
from bang_bang.data.fetch import RAW_DIR, fetch_schedule
from bang_bang.data.filters import (
    WARMUP_GAMES,
    available_seasons,
    filter_nba_games,
    nba_team_ids,
    prev_season,
    team_scheduled_games_in_window,
    warmup_game_ids,
)
from bang_bang.eval.metrics import team_outcome_metrics

PRED_DIR = RAW_DIR.parent / "predictions"
OFFSEASON_REVERT = 0.25


def _walk(
    tr: EloTracker,
    games: pl.DataFrame,
    collect: list[tuple[float, float]] | None = None,
) -> None:
    """Update tracker over completed games (sorted by date).

    When `collect` is provided, records (effective_elo_diff, signed_mov) BEFORE
    each update so spread calibration includes home-court and rest effects.
    """
    for row in games.sort("game_date").iter_rows(named=True):
        diff = tr.effective_diff(row["home_team_id"], row["away_team_id"], row["game_date"])
        if collect is not None:
            collect.append((diff, float(row["home_pts"]) - float(row["away_pts"])))
        tr.update(
            row["home_team_id"],
            row["away_team_id"],
            row["home_pts"],
            row["away_pts"],
            row["game_date"],
        )


def _score(tr_factory, games: pl.DataFrame) -> dict:
    """Walk-forward score: update on ALL games, score only post-warmup games."""
    tr = tr_factory()
    ordered = games.sort("game_date")
    warm = warmup_game_ids(ordered, warmup=WARMUP_GAMES)
    preds: list[float] = []
    gids: list[str] = []
    for row in ordered.iter_rows(named=True):
        p = tr.predict(row["home_team_id"], row["away_team_id"], row["game_date"])
        tr.update(
            row["home_team_id"],
            row["away_team_id"],
            row["home_pts"],
            row["away_pts"],
            row["game_date"],
        )
        if row["game_id"] in warm:
            preds.append(p)
            gids.append(row["game_id"])
    g = ordered.filter(pl.col("game_id").is_in(gids)).with_columns(pl.Series("p", preds))
    return team_outcome_metrics(g, "p")


def _deep_carry(target_season: str, use_filter: bool, revert: float = OFFSEASON_REVERT) -> EloTracker:
    """Walk ELO through every available season before `target_season`, oldest first,
    applying offseason mean reversion between seasons."""
    tr = EloTracker()
    seasons = [s for s in available_seasons() if s < target_season]
    for s in seasons:
        games = build_games(s)
        if use_filter:
            sched_p = RAW_DIR / f"{s}_schedule.parquet"
            if sched_p.exists():
                games = filter_nba_games(games, nba_team_ids(fetch_schedule(s)))
        _walk(tr, games)
        tr.regress_offseason(revert=revert)
    return tr


def _combine_player_preds(
    marcel: pl.DataFrame,
    decay: pl.DataFrame,
) -> pl.DataFrame:
    """Combine per36_decay and marcel with a full outer join so rookies and
    returning players with >=8 games are never dropped."""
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


def main(
    season: str,
    asof: datetime.date | None = None,
    horizon: str = "30",
):
    asof = asof or datetime.date.today()
    prior = prev_season(season)
    pre_prior = prev_season(prior)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    sched = fetch_schedule(season)
    sched_prior = fetch_schedule(prior)
    have_pre = (RAW_DIR / f"{pre_prior}_schedule.parquet").exists()

    nba_cur = nba_team_ids(sched)
    nba_prior = nba_team_ids(sched_prior)
    nba_pre = nba_team_ids(fetch_schedule(pre_prior)) if have_pre else None
    print(
        f"asof={asof}  NBA teams: {season}={len(nba_cur)} {prior}={len(nba_prior)} "
        f"{pre_prior}={'n/a' if nba_pre is None else len(nba_pre)}"
    )

    # ---------------- current season: played (< asof, NBA-only) + future
    cur = build_games(season)
    played = (
        filter_nba_games(cur, nba_cur)
        .filter(pl.col("status").str.starts_with("Final"))
        .filter(pl.col("game_date") < asof)
        .sort("game_date")
    )
    future = (
        filter_nba_games(sched, nba_cur)
        .filter(pl.col("game_date") >= asof)
        .filter(~pl.col("status").str.starts_with("Final"))
        .sort("game_date")
    )
    print(f"{season}: {len(played)} NBA games played before {asof}, {len(future)} remaining")

    # ---------------- A/B on the prior season (holdout), selected by Brier score
    prior_games = build_games(prior)
    arms: dict[str, tuple] = {
        "fresh+unfiltered": (lambda: EloTracker(), prior_games),
        "fresh+filtered": (lambda: EloTracker(), filter_nba_games(prior_games, nba_prior)),
    }
    if len(available_seasons()) > 1:
        snap_u = _deep_carry(prior, use_filter=False)
        snap_f = _deep_carry(prior, use_filter=True)
        arms["carry+unfiltered"] = (lambda s=snap_u: copy.deepcopy(s), prior_games)
        arms["carry+filtered"] = (
            lambda s=snap_f: copy.deepcopy(s),
            filter_nba_games(prior_games, nba_prior),
        )

    results = {}
    print(f"\nA/B on {prior} (holdout, update-all warmup={WARMUP_GAMES}g, metric=Brier):")
    for name, (factory, games) in arms.items():
        m = _score(factory, games)
        results[name] = m
        print(
            f"  {name:19s} acc={m['acc']:.3f} brier={m['brier']:.4f} "
            f"logloss={m['logloss']:.4f} cal={m['cal_err']:+.3f} (n={m['n']})"
        )
    winner = min(results, key=lambda k: results[k]["brier"])
    use_carry = winner.startswith("carry")
    use_filter = "filtered" in winner
    print(f"  -> shipping: {winner}")

    # ---------------- live team walk to asof + spread calibration
    calib: list[tuple[float, float]] = []
    src_prior = prior_games if not use_filter else filter_nba_games(prior_games, nba_prior)

    if use_carry:
        tr = _deep_carry(prior, use_filter=use_filter)
        _walk(tr, src_prior, collect=calib)
        tr.regress_offseason(revert=OFFSEASON_REVERT)
    else:
        # Calibrate spread on prior season separately without carrying ratings into live tracker
        calib_tr = EloTracker()
        _walk(calib_tr, src_prior, collect=calib)
        tr = EloTracker()

    _walk(tr, played, collect=calib)

    num = sum(d * m for d, m in calib)
    den = sum(d * d for d, _ in calib)
    pts_per_elo = num / den if den else 0.035
    print(
        f"spread calibration: {pts_per_elo:.4f} pts/ELO over {len(calib)} games "
        f"(~{1.0 / pts_per_elo:.0f} ELO per point)"
    )

    # ---------------- per remaining game
    rows = []
    for row in future.iter_rows(named=True):
        p = tr.predict(row["home_team_id"], row["away_team_id"], row["game_date"])
        eff_d = tr.effective_diff(row["home_team_id"], row["away_team_id"], row["game_date"])
        rows.append({
            "game_id": row["game_id"],
            "game_date": row["game_date"],
            "home_team": row["home_team_name"],
            "away_team": row["away_team_name"],
            "p_home": round(p, 4),
            "p_away": round(1.0 - p, 4),
            "elo_home": round(tr.ratings.get(row["home_team_id"], 1500.0), 1),
            "elo_away": round(tr.ratings.get(row["away_team_id"], 1500.0), 1),
            "est_spread_pts": round(pts_per_elo * eff_d, 1),  # + = home favored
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
    id2name = {
        r["home_team_id"]: r["home_team_name"] for r in id2name_df.iter_rows(named=True)
    }

    tw: dict[str, float] = {}
    tl: dict[str, float] = {}
    for row in team_preds.iter_rows(named=True):
        tw[row["home_team"]] = tw.get(row["home_team"], 0.0) + row["p_home"]
        tw[row["away_team"]] = tw.get(row["away_team"], 0.0) + row["p_away"]
        tl[row["away_team"]] = tl.get(row["away_team"], 0.0) + row["p_home"]
        tl[row["home_team"]] = tl.get(row["home_team"], 0.0) + row["p_away"]

    wins: dict[str, int] = {}
    losses: dict[str, int] = {}
    for r in played.select(["home_team_id", "away_team_id", "home_pts", "away_pts"]).iter_rows(
        named=True
    ):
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
        pw, pl_ = tw.get(name, 0.0), tl.get(name, 0.0)
        proj_rows.append({
            "team": name,
            "record": f"{wins.get(name, 0)}-{losses.get(name, 0)}",
            "proj_remaining_wins": round(pw, 1),
            "proj_remaining_losses": round(pl_, 1),
            "proj_final_wins": round(wins.get(name, 0) + pw, 1),
            "proj_final_losses": round(losses.get(name, 0) + pl_, 1),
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
    prev_stats = pl.read_parquet(RAW_DIR / f"{prior}_season_stats.parquet")
    active = set(pg_asof["player_id"].to_list())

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
    )

    combined = _combine_player_preds(marcel, decay)
    gp = (
        pg_asof.sort("game_date")
        .group_by("player_id")
        .agg(
            pl.len().alias("gp"),
            pl.col("team_abbrev").last().alias("team_abbrev"),
        )
    )
    player_preds = (
        combined.join(gp, on="player_id", how="left")
        .with_columns(pl.lit(int(round(horizon_days))).alias("horizon_days"))
        .sort("pred_pts", descending=True)
    )
    player_preds.write_parquet(PRED_DIR / f"{season}_player_preds.parquet")

    # ---------------- console summary
    print(f"\n== {season} projected final standings (top 15) ==")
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
    print(f"\nwrote {PRED_DIR / (season + '_team_preds.parquet')}")
    print(f"wrote {PRED_DIR / (season + '_team_preds_games.parquet')}")
    print(f"wrote {PRED_DIR / (season + '_player_preds.parquet')}")


if __name__ == "__main__":
    s = sys.argv[1] if len(sys.argv) > 1 else "2026-27"
    a = datetime.date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else None
    h = sys.argv[3] if len(sys.argv) > 3 else "30"
    main(s, a, h)
