"""Preseason positional baseline (2026-10-12) and multi-position eligibility resolver."""

from __future__ import annotations

import datetime
import re
import unicodedata
from dataclasses import dataclass
from difflib import get_close_matches

import polars as pl

POSITIONS: tuple[str, ...] = ("PG", "SG", "SF", "PF", "C")
PRESEASON_BASELINE_DATE = datetime.date(2026, 10, 12)

# Top-10 preseason notables per position collected 2026-10-12 (before 2026-27 tip-off)
PRESEASON_BASELINE_2026_10_12: dict[str, tuple[str, ...]] = {
    "PG": (
        "Shai Gilgeous-Alexander",
        "Luka Doncic",
        "Jaylen Brunson",
        "Cade Cunningham",
        "Stephen Curry",
        "Tyrese Maxey",
        "Tyrese Haliburton",
        "LaMelo Ball",
        "Jamal Murray",
        "Ja Morant",
    ),
    "SG": (
        "Anthony Edwards",
        "Donovan Mitchell",
        "Devin Booker",
        "Austin Reaves",
        "Desmond Bane",
        "Derrick White",
        "Amen Thompson",
        "Tyler Herro",
        "Stephon Castle",
        "Nickeil Alexander-Walker",
    ),
    "SF": (
        "Jayson Tatum",
        "Jalen Brown",
        "Cooper Flagg",
        "Kawhi Leonard",
        "Jalen Williams",
        "Kevin Durant",
        "Franz Wagner",
        "Deni Avdija",
        "Brandon Ingram",
        "Brandon Miller",
    ),
    "PF": (
        "Giannis Antetokounmpo",
        "Scottie Barnes",
        "Jalen Johnson",
        "Evan Mobley",
        "Paolo Banchero",
        "Pascal Siakam",
        "Jaren Jackson Jr.",
        "Zion Williamson",
        "Lauri Markkanen",
        "Aaron Gordon",
    ),
    "C": (
        "Victor Wembanyama",
        "Nikola Jokić",
        "Karl Anthony-Towns",
        "Alperan Senün",
        "Bam Adebayo",
        "Joel Embiid",
        "Chet Holmgren",
        "Jarrett Allen",
        "Rudy Gobert",
        "Jalen Duren",
    ),
}

# Explicit alias normalization for known spelling variants in manual lists
_NAME_ALIASES: dict[str, str] = {
    "jaylen brunson": "jalen brunson",
    "jalen brown": "jaylen brown",
    "alperan senun": "alperen sengun",
    "karl anthonytowns": "karl anthony towns",
    "karl anthony-towns": "karl anthony towns",
}

# Curated natural primary position + eligible multi-position sets where NBA's
# coarse G/F/C metadata is ambiguous or lacks natural-position nuance.
# Keys are normalized ASCII names (via normalize_name).
NATURAL_POSITION_OVERRIDES: dict[str, tuple[str, tuple[str, ...]]] = {
    "luka doncic": ("PG", ("PG", "SG", "SF")),
    "shai gilgeous alexander": ("PG", ("PG", "SG")),
    "james harden": ("PG", ("PG", "SG")),
    "darius garland": ("PG", ("PG", "SG")),
    "trae young": ("PG", ("PG",)),
    "kyrie irving": ("PG", ("PG", "SG")),
    "jalen brunson": ("PG", ("PG", "SG")),
    "cade cunningham": ("PG", ("PG", "SG")),
    "tyrese maxey": ("PG", ("PG", "SG")),
    "jamal murray": ("PG", ("PG", "SG")),
    "stephen curry": ("PG", ("PG", "SG")),
    "lamelo ball": ("PG", ("PG", "SG")),
    "amen thompson": ("SG", ("SG", "PG", "SF")),
    "anthony edwards": ("SG", ("SG", "SF")),
    "devin booker": ("SG", ("SG", "PG")),
    "donovan mitchell": ("SG", ("SG", "PG")),
    "austin reaves": ("SG", ("SG", "PG")),
    "stephon castle": ("SG", ("SG", "PG")),
    "jayson tatum": ("SF", ("SF", "PF")),
    "jaylen brown": ("SF", ("SF", "SG")),
    "jalen williams": ("SF", ("SF", "SG", "PF")),
    "lebron james": ("SF", ("SF", "PF")),
    "ausar thompson": ("SF", ("SF", "SG", "PF")),
    "jaden mcdaniels": ("SF", ("SF", "PF")),
    "kawhi leonard": ("SF", ("SF", "PF")),
    "kevin durant": ("SF", ("SF", "PF")),
    "paul george": ("SF", ("SF", "PF")),
    "og anunoby": ("SF", ("SF", "PF")),
    "scottie barnes": ("PF", ("PF", "SF")),
    "evan mobley": ("PF", ("PF", "C")),
    "jaren jackson jr": ("PF", ("PF", "C")),
    "lauri markkanen": ("PF", ("PF", "C")),
    "anthony davis": ("PF", ("PF", "C")),
    "julius randle": ("PF", ("PF", "C")),
    "michael porter jr": ("PF", ("PF", "SF")),
    "victor wembanyama": ("C", ("C", "PF")),
    "chet holmgren": ("C", ("C", "PF")),
    "bam adebayo": ("C", ("C", "PF")),
    "joel embiid": ("C", ("C", "PF")),
    "karl anthony towns": ("C", ("C", "PF")),
    "domantas sabonis": ("C", ("C", "PF")),
    "isaiah hartenstein": ("C", ("C",)),
}


@dataclass(frozen=True)
class BaselineEntry:
    """Preseason positional ranking entry."""

    player_id: int
    player_name: str
    input_name: str
    position: str
    preseason_rank: int


def normalize_name(name: str) -> str:
    """Fold accents, strip punctuation, and normalize spacing for name matching."""
    ascii_str = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", ascii_str.lower())
    collapsed = re.sub(r"\s+", " ", cleaned).strip()
    return _NAME_ALIASES.get(collapsed, collapsed)


def parse_height_inches(height: str | None, default: int = 78) -> int:
    """Parse 'FT-IN' strings like '6-8' into total inches."""
    if not height or "-" not in str(height):
        return default
    try:
        feet, inches = str(height).strip().split("-", 1)
        return int(feet) * 12 + int(inches)
    except ValueError:
        return default


def match_baseline_players(
    players_df: pl.DataFrame,
    baseline: dict[str, tuple[str, ...]] = PRESEASON_BASELINE_2026_10_12,
) -> dict[int, BaselineEntry]:
    """Match preseason baseline names onto `player_id` rows from `players_df`.

    `players_df` must contain `player_id` and `player_name` columns.
    """
    by_norm: dict[str, tuple[int, str]] = {}
    for r in players_df.select(["player_id", "player_name"]).iter_rows(named=True):
        pid = int(r["player_id"])
        pname = str(r["player_name"])
        by_norm.setdefault(normalize_name(pname), (pid, pname))

    keys = list(by_norm.keys())
    matched: dict[int, BaselineEntry] = {}
    for pos, names in baseline.items():
        for rank, raw_name in enumerate(names, 1):
            norm = normalize_name(raw_name)
            hit = by_norm.get(norm)
            if hit is None and keys:
                close = get_close_matches(norm, keys, n=1, cutoff=0.78)
                if close:
                    hit = by_norm[close[0]]
            if hit is None:
                continue
            pid, pname = hit
            matched[pid] = BaselineEntry(
                player_id=pid,
                player_name=pname,
                input_name=raw_name,
                position=pos,
                preseason_rank=rank,
            )
    return matched


def _infer_secondary_from_raw(primary: str, raw_pos: str, ast36: float, height_in: int) -> tuple[str, ...]:
    """Build ordered eligible positions with `primary` first."""
    elig = [primary]
    rp = (raw_pos or "").upper()
    if rp in ("G-F", "F-G"):
        candidates = ("PG", "SG", "SF", "PF")
        for c in candidates:
            if c == primary:
                continue
            if primary in ("PG", "SG") and c in ("SG", "SF"):
                elig.append(c)
            elif primary == "SF" and c in ("SG", "PF") and (c == "SG" or height_in >= 79):
                elig.append(c)
            elif primary == "PF" and c == "SF":
                elig.append(c)
    elif rp in ("F-C", "C-F"):
        other = "C" if primary == "PF" else "PF"
        if primary in ("PF", "C") and other not in elig:
            elig.append(other)
    elif rp == "G" and ast36 >= 4.2:
        other = "SG" if primary == "PG" else "PG"
        if other not in elig:
            elig.append(other)
    return tuple(elig)


def resolve_player_positions(
    player_name: str,
    raw_position: str | None,
    height: str | None = None,
    ast36: float = 0.0,
    reb36: float = 0.0,
    blk36: float = 0.0,
    baseline_position: str | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Resolve `(primary_pos, eligible_positions)` for a player.

    Priority:
      1. Curated natural-position overrides (`NATURAL_POSITION_OVERRIDES`)
      2. Preseason baseline primary position + inferred secondary eligibility
      3. `nba_api` coarse position (`G`, `G-F`, `F-G`, `F`, `F-C`, `C-F`, `C`)
         disambiguated by height and per-36 playmaking/rebounding/rim-protection.
    """
    norm = normalize_name(player_name)
    if norm in NATURAL_POSITION_OVERRIDES:
        return NATURAL_POSITION_OVERRIDES[norm]

    rp = (raw_position or "").strip().upper()
    ht = parse_height_inches(height)

    if baseline_position in POSITIONS:
        return baseline_position, _infer_secondary_from_raw(baseline_position, rp, ast36, ht)

    if rp == "C":
        return ("C", ("C", "PF")) if (ht <= 82 and reb36 < 9.0 and ast36 >= 3.0) else ("C", ("C",))
    if rp == "C-F":
        return "C", ("C", "PF")
    if rp == "F-C":
        return "PF", ("PF", "C")
    if rp == "F":
        if ht >= 81 or (reb36 >= 7.5 and ht >= 79) or blk36 >= 1.2:
            sec = "C" if (ht >= 82 or blk36 >= 1.4) else "SF"
            return "PF", ("PF", sec)
        return ("SF", ("SF", "PF")) if (ht >= 79 or reb36 >= 6.0) else ("SF", ("SF",))
    if rp == "F-G":
        if ast36 >= 6.5 and ht <= 80:
            return "PG", ("PG", "SG", "SF")
        if ht >= 81 and reb36 >= 7.0:
            return "PF", ("PF", "SF")
        return ("SF", ("SF", "SG", "PF")) if ht >= 80 else ("SF", ("SF", "SG"))
    if rp == "G-F":
        if ht >= 79 and ast36 < 4.5 and reb36 >= 5.5:
            return "SF", ("SF", "SG")
        elig = ["SG", "SF"] + (["PG"] if ast36 >= 5.0 else [])
        return "SG", tuple(elig)
    if rp == "G":
        if ast36 >= 5.5 or (ht <= 75 and ast36 >= 4.2):
            return ("PG", ("PG", "SG")) if (ht >= 75 or ast36 < 7.0) else ("PG", ("PG",))
        return ("SG", ("SG", "PG")) if ast36 >= 4.2 else ("SG", ("SG",))

    return "SF", ("SF",)
