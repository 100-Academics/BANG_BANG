"""Fetch NBA data via nba_api, cached to parquet under data/raw/.

Call counts per season (league-wide endpoints):
  schedule: 1
  team logs: 1 (falls back to per-team only if empty)
  player logs: 1 (falls back to per-team only if empty)
  season stats (AGE, season aggregates): 1
"""

from __future__ import annotations

import time
from pathlib import Path

import polars as pl

RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"


def _cache_path(season: str, kind: str) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    return RAW_DIR / f"{season}_{kind}.parquet"


def _pandas_to_pl(df) -> pl.DataFrame:
    return pl.from_pandas(df)


def _get(endpoint_cls, retries: int = 3, backoff: float = 1.5, **kwargs) -> pl.DataFrame:
    """Call an nba_api endpoint with retry/backoff, returning a polars DataFrame."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            ep = endpoint_cls(**kwargs)
            frames = ep.get_data_frames()
            return _pandas_to_pl(frames[0])
        except Exception as exc:  # pragma: no cover - network/rate-limit guard
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(backoff * (2 ** attempt))
    raise RuntimeError(
        f"nba_api call {endpoint_cls.__name__} failed after {retries} attempts"
    ) from last_err


def fetch_schedule(season: str, refresh: bool = False) -> pl.DataFrame:
    p = _cache_path(season, "schedule")
    if p.exists() and not refresh:
        return pl.read_parquet(p)
    from nba_api.stats.endpoints import ScheduleLeagueV2

    raw = _get(ScheduleLeagueV2, season=season)
    out = raw.select([
        pl.col("gameId").cast(pl.String).alias("game_id"),
        pl.col("gameDate").str.slice(0, 10).str.strptime(pl.Date, "%m/%d/%Y").alias("game_date"),
        pl.col("gameStatusText").alias("status"),
        pl.col("homeTeam_teamId").cast(pl.Int32).alias("home_team_id"),
        pl.col("homeTeam_teamName").alias("home_team_name"),
        pl.col("awayTeam_teamId").cast(pl.Int32).alias("away_team_id"),
        pl.col("awayTeam_teamName").alias("away_team_name"),
        pl.col("homeTeam_score").cast(pl.Int32).alias("home_pts"),
        pl.col("awayTeam_score").cast(pl.Int32).alias("away_pts"),
    ])
    out = out.unique(subset=["game_id"])
    out.write_parquet(p)
    return out


def _all_team_ids(sched: pl.DataFrame) -> list[int]:
    ids = set(sched["home_team_id"].to_list()) | set(sched["away_team_id"].to_list())
    return sorted(tid for tid in ids if tid and tid > 0)


def _filter_available(df: pl.DataFrame) -> pl.DataFrame:
    if "AVAILABLE_FLAG" in df.columns:
        return df.filter(pl.col("AVAILABLE_FLAG").cast(pl.Int32, strict=False) == 1)
    return df


def fetch_team_logs(season: str, refresh: bool = False) -> pl.DataFrame:
    p = _cache_path(season, "team_logs")
    if p.exists() and not refresh:
        return pl.read_parquet(p)
    from nba_api.stats.endpoints import TeamGameLogs

    # Single league-wide call avoids 30 sequential requests
    df = _filter_available(_get(TeamGameLogs, season_nullable=season))
    if len(df) > 0:
        out = df.unique()
        out.write_parquet(p)
        return out

    # Fallback: per-team fetch if league-wide returns empty
    sched = fetch_schedule(season)
    frames = []
    for tid in _all_team_ids(sched):
        tdf = _get(TeamGameLogs, team_id_nullable=int(tid), season_nullable=season)
        frames.append(_filter_available(tdf))
        time.sleep(0.4)
    out = pl.concat(frames, how="diagonal_relaxed").unique()
    out.write_parquet(p)
    return out


def fetch_player_logs(season: str, refresh: bool = False) -> pl.DataFrame:
    p = _cache_path(season, "player_logs")
    if p.exists() and not refresh:
        return pl.read_parquet(p)
    from nba_api.stats.endpoints import PlayerGameLogs

    # Single league-wide call avoids 30 sequential requests
    df = _filter_available(_get(PlayerGameLogs, season_nullable=season))
    if len(df) > 0:
        out = df.unique()
        out.write_parquet(p)
        return out

    # Fallback: per-team fetch if league-wide returns empty
    sched = fetch_schedule(season)
    team_ids = _all_team_ids(sched)
    frames = []
    for i, tid in enumerate(team_ids):
        pdf = _get(PlayerGameLogs, team_id_nullable=int(tid), season_nullable=season)
        frames.append(_filter_available(pdf))
        time.sleep(0.4)
        if (i + 1) % 10 == 0:
            print(f"  player logs: {i + 1}/{len(team_ids)} teams done")
    out = pl.concat(frames, how="diagonal_relaxed").unique()
    out.write_parquet(p)
    return out


def fetch_season_stats(season: str, refresh: bool = False) -> pl.DataFrame:
    """Per-player season aggregates incl. AGE (needed for Marcel)."""
    p = _cache_path(season, "season_stats")
    if p.exists() and not refresh:
        return pl.read_parquet(p)
    from nba_api.stats.endpoints import LeagueDashPlayerStats

    raw = _get(LeagueDashPlayerStats, season=season)
    out = raw.select([
        pl.col("PLAYER_ID").cast(pl.Int32).alias("player_id"),
        pl.col("PLAYER_NAME").alias("player_name"),
        pl.col("AGE").cast(pl.Float64).alias("age"),
        pl.col("GP").cast(pl.Int32).alias("gp"),
        pl.col("MIN").cast(pl.Float64).alias("min"),
        pl.col("PTS").cast(pl.Float64).alias("pts"),
        pl.col("REB").cast(pl.Float64).alias("reb"),
        pl.col("AST").cast(pl.Float64).alias("ast"),
        pl.col("STL").cast(pl.Float64).alias("stl"),
        pl.col("BLK").cast(pl.Float64).alias("blk"),
        pl.col("TOV").cast(pl.Float64).alias("tov"),
        pl.col("FG3M").cast(pl.Float64).alias("fg3m"),
    ])
    out.write_parquet(p)
    return out


def fetch_player_positions(season: str, refresh: bool = False) -> pl.DataFrame:
    """Fetch player roster metadata (listed position, height, team) via PlayerIndex."""
    p = _cache_path(season, "player_positions")
    if p.exists() and not refresh:
        return pl.read_parquet(p)
    from nba_api.stats.endpoints import PlayerIndex

    raw = _get(PlayerIndex, season=season)
    out = raw.select([
        pl.col("PERSON_ID").cast(pl.Int32).alias("player_id"),
        (pl.col("PLAYER_FIRST_NAME") + pl.lit(" ") + pl.col("PLAYER_LAST_NAME")).alias("player_name"),
        pl.col("TEAM_ID").cast(pl.Int32).alias("team_id"),
        pl.col("TEAM_ABBREVIATION").cast(pl.String).alias("team_abbrev"),
        pl.col("POSITION").cast(pl.String).alias("raw_position"),
        pl.col("HEIGHT").cast(pl.String).alias("height"),
        pl.col("WEIGHT").cast(pl.String).alias("weight"),
        pl.col("ROSTER_STATUS").cast(pl.Float64, strict=False).alias("roster_status"),
    ]).unique(subset=["player_id"])
    out.write_parquet(p)
    return out


ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"


def fetch_injuries(season: str, refresh: bool = False) -> pl.DataFrame:
    """Fetch current NBA injury / IR report from ESPN's public endpoint."""
    p = _cache_path(season, "injuries")
    if p.exists() and not refresh:
        return pl.read_parquet(p)
    import datetime
    import requests

    resp = requests.get(ESPN_INJURIES_URL, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    today = datetime.date.today()
    rows: list[dict] = []
    for team_blk in payload.get("injuries", []):
        team_name = str(team_blk.get("displayName") or "")
        for inj in team_blk.get("injuries", []):
            ath = inj.get("athlete") or {}
            det = inj.get("details") or {}
            fs = (det.get("fantasyStatus") or {}).get("abbreviation") or ""
            ret_raw = det.get("returnDate")
            ret_date = None
            if ret_raw:
                try:
                    ret_date = datetime.date.fromisoformat(str(ret_raw)[:10])
                except ValueError:
                    ret_date = None
            rows.append({
                "espn_id": str(ath.get("id") or ""),
                "player_name": str(ath.get("displayName") or ""),
                "espn_team": team_name,
                "status": str(inj.get("status") or ""),
                "fantasy_status": str(fs),
                "return_date": ret_date,
                "injury_type": str(det.get("type") or ""),
                "injury_location": str(det.get("location") or ""),
                "injury_detail": str(det.get("detail") or ""),
                "injury_side": str(det.get("side") or ""),
                "comment": str(inj.get("shortComment") or inj.get("longComment") or ""),
                "fetched_date": today,
            })

    schema = {
        "espn_id": pl.String,
        "player_name": pl.String,
        "espn_team": pl.String,
        "status": pl.String,
        "fantasy_status": pl.String,
        "return_date": pl.Date,
        "injury_type": pl.String,
        "injury_location": pl.String,
        "injury_detail": pl.String,
        "injury_side": pl.String,
        "comment": pl.String,
        "fetched_date": pl.Date,
    }
    out = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    out.write_parquet(p)
    return out


def fetch_all(season: str, refresh: bool = False) -> dict[str, pl.DataFrame]:
    print(f"fetching {season}...")
    t0 = time.time()
    out = {
        "schedule": fetch_schedule(season, refresh),
        "team_logs": fetch_team_logs(season, refresh),
        "player_logs": fetch_player_logs(season, refresh),
        "season_stats": fetch_season_stats(season, refresh),
        "player_positions": fetch_player_positions(season, refresh),
    }
    print(f"done {season} in {time.time() - t0:.0f}s")
    return out
