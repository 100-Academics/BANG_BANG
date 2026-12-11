"""Render the live prediction board as a self-contained themed HTML widget.

Usage: uv run python scripts/board.py [season]
Reads data/predictions/{season}_*.parquet (from scripts/predict.py) and writes
data/predictions/board_{season}.html.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import polars as pl

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
PRED_DIR = RAW_DIR.parent / "predictions"

CSS = """
:root {
  --background: #ffffff;
  --foreground: #111827;
  --muted-foreground: #6b7280;
  --border: #e5e7eb;
  --card: #f3f4f6;
  --accent: #2563eb;
}
@media (prefers-color-scheme: dark) {
  :root {
    --background: #0f172a;
    --foreground: #f8fafc;
    --muted-foreground: #94a3b8;
    --border: #1e293b;
    --card: #1e293b;
    --accent: #3b82f6;
  }
}
body {
  background: var(--background);
  color: var(--foreground);
  font: 14px/1.5 system-ui, -apple-system, 'Segoe UI', sans-serif;
  max-width: 960px;
  margin: 24px auto;
  padding: 0 16px;
}
h1 { font-size: 18px; margin: 0 0 2px; font-weight: 700; }
.sub { color: var(--muted-foreground); font-size: 12px; margin-bottom: 4px; }
h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .06em;
     color: var(--muted-foreground); margin: 20px 0 6px;
     border-bottom: 1px solid var(--border); padding-bottom: 4px; font-weight: 600; }
table { border-collapse: collapse; width: 100%; }
th { text-align: left; font-size: 10.5px; color: var(--muted-foreground);
     text-transform: uppercase; letter-spacing: .04em;
     padding: 3px 8px; border-bottom: 1px solid var(--border); font-weight: 600; }
td { padding: 3.5px 8px; border-bottom: 1px solid var(--border); font-size: 13px; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.strong { font-weight: 600; }
.muted { color: var(--muted-foreground); }
.pill { display: inline-block; min-width: 34px; text-align: center;
        border-radius: 4px; padding: 0 5px; font-size: 11px; font-weight: 600;
        color: var(--foreground); background: var(--card); border: 1px solid var(--border); }
.barwrap { display: flex; align-items: center; gap: 6px; min-width: 130px; }
.bar { height: 8px; border-radius: 4px; background: var(--accent); }
.track { flex: 1; height: 8px; border-radius: 4px; background: var(--card);
         border: 1px solid var(--border); overflow: hidden; }
.foot { color: var(--muted-foreground); font-size: 11px; margin-top: 16px;
        border-top: 1px solid var(--border); padding-top: 8px; }
"""


def _pbar(p: float) -> str:
    pct = int(round(p * 100))
    return (
        f'<div class="barwrap"><div class="track"><div class="bar" '
        f'style="width:{pct}%"></div></div>'
        f'<span class="pill">{pct}%</span></div>'
    )


def main(season: str):
    standings = pl.read_parquet(PRED_DIR / f"{season}_team_preds.parquet")
    games = pl.read_parquet(PRED_DIR / f"{season}_team_preds_games.parquet")
    players = pl.read_parquet(PRED_DIR / f"{season}_player_preds.parquet")
    asof = games["game_date"].min()
    sources = players["source"].unique().sort().to_list()
    horizon_days = (
        int(players["horizon_days"][0])
        if "horizon_days" in players.columns and len(players)
        else 30
    )
    model_name = (
        str(games["model_name"][0])
        if "model_name" in games.columns and len(games)
        else "elo_538"
    )
    gp_col = "gp" if "gp" in players.columns else "gp_2627"

    out = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>BANG_BANG · {html.escape(season)} Projections</title>",
        "<style>",
        CSS,
        "</style></head><body>",
        f"<h1>BANG_BANG &middot; {html.escape(season)} live projections</h1>",
        f"<div class='sub'>asof {asof} &middot; teams: {html.escape(model_name)} "
        f"&middot; players: {' + '.join(sources)}, {horizon_days}-day window &middot; "
        f"{len(games)} scheduled games left</div>",
    ]

    out.append("<h2>Projected final standings (82-game pace)</h2>")
    out.append(
        "<table><tr><th>team</th><th class='num'>record</th>"
        "<th class='num'>proj. remaining</th><th class='num'>proj. final</th>"
        "<th class='num'>proj. wins</th></tr>"
    )
    for r in standings.iter_rows(named=True):
        out.append(
            f"<tr><td class='strong'>{html.escape(str(r['team']))}</td>"
            f"<td class='num muted'>{r['record']}</td>"
            f"<td class='num'>{r['proj_remaining_wins']:.1f} - {r['proj_remaining_losses']:.1f}</td>"
            f"<td class='num'>{r['proj_final_wins']:.1f} - {r['proj_final_losses']:.1f}</td>"
            f"<td class='num strong'>{r['proj_final_wins']:.1f}</td></tr>"
        )
    out.append("</table>")

    out.append("<h2>Next 12 games (P(home) &middot; est. spread)</h2>")
    out.append(
        "<table><tr><th>date</th><th>away @ home</th>"
        "<th>P(home)</th><th class='num'>est. spread</th></tr>"
    )
    for r in games.head(12).iter_rows(named=True):
        sp = r["est_spread_pts"]
        sp_s = f"home {sp:+.1f}" if sp >= 0 else f"away {-sp:+.1f}"
        out.append(
            f"<tr><td class='muted'>{r['game_date'].strftime('%a %m/%d')}</td>"
            f"<td>{html.escape(str(r['away_team']))} @ "
            f"<span class='strong'>{html.escape(str(r['home_team']))}</span></td>"
            f"<td>{_pbar(r['p_home'])}</td>"
            f"<td class='num muted'>{sp_s}</td></tr>"
        )
    out.append("</table>")

    out.append(f"<h2>Top 50 players &middot; projected {horizon_days}-day totals</h2>")
    out.append(
        "<table><tr><th></th><th>player</th><th>team</th>"
        "<th class='num'>gp</th><th class='num'>src</th><th class='num'>PTS</th>"
        "<th class='num'>REB</th><th class='num'>AST</th>"
        "<th class='num'>STL</th><th class='num'>BLK</th></tr>"
    )
    for i, r in enumerate(players.head(50).iter_rows(named=True), 1):
        src = "decay" if r["source"] == "per36_decay" else "marcel"
        team_str = html.escape(str(r["team_abbrev"] or ""))
        ir_stat = str(r.get("ir_status") or "")
        ir_ret = r.get("ir_return_date")
        ir_badge = ""
        if ir_stat:
            ret_txt = f" {ir_ret.strftime('%m/%d')}" if ir_ret else ""
            ir_badge = f" <span class='pill'>{html.escape(ir_stat + ret_txt)}</span>"
        out.append(
            f"<tr><td class='num muted'>{i}</td>"
            f"<td class='strong'>{html.escape(str(r['player_name']))}{ir_badge}</td>"
            f"<td class='muted'>{team_str}</td>"
            f"<td class='num muted'>{r[gp_col]}</td>"
            f"<td class='num muted'>{src}</td>"
            f"<td class='num strong'>{r['pred_pts']:.0f}</td>"
            f"<td class='num'>{r['pred_reb']:.0f}</td>"
            f"<td class='num'>{r['pred_ast']:.0f}</td>"
            f"<td class='num'>{r['pred_stl']:.1f}</td>"
            f"<td class='num'>{r['pred_blk']:.1f}</td></tr>"
        )
    out.append("</table>")

    pos_path = PRED_DIR / f"{season}_position_rankings.parquet"
    if pos_path.exists():
        pos_df = pl.read_parquet(pos_path)
        out.append("<h2>Positional Top 5 (Active, Totals &amp; Form Grade)</h2>")
        out.append(
            "<table><tr><th>pos</th><th>#</th><th>player</th><th>elig</th>"
            "<th class='num'>gp</th><th class='num'>PPG/RPG/APG</th>"
            "<th class='num'>totZ</th><th class='num'>pgZ</th></tr>"
        )
        for pos in ("PG", "SG", "SF", "PF", "C"):
            sub = pos_df.filter(pl.col("position") == pos).sort("rank_totals").head(5)
            for r in sub.iter_rows(named=True):
                out.append(
                    f"<tr><td class='muted'>{pos}</td>"
                    f"<td class='num muted'>{r['rank_totals']}</td>"
                    f"<td class='strong'>{html.escape(str(r['player_name']))}</td>"
                    f"<td class='muted'>{html.escape(str(r['eligible_positions']))}</td>"
                    f"<td class='num muted'>{r['gp']}/{r['team_gp']}</td>"
                    f"<td class='num'>{r['ppg']:.1f}/{r['rpg']:.1f}/{r['apg']:.1f}</td>"
                    f"<td class='num strong'>{r['totals_grade']:+.2f}</td>"
                    f"<td class='num'>{r['per_game_grade']:+.2f} (#{r['rank_per_game']})</td></tr>"
                )
        out.append("</table>")

    inj_path = PRED_DIR / f"{season}_injury_report.parquet"
    if inj_path.exists():
        inj_df = pl.read_parquet(inj_path).filter(
            pl.col("out_for_season") | (pl.col("baseline_tag") != "")
        )
        if len(inj_df) > 0:
            out.append("<h2>Injury Report &middot; Out For Season &amp; Baseline Notables</h2>")
            out.append(
                "<table><tr><th>player</th><th>pos</th><th>status</th>"
                "<th>injury</th><th class='num'>missed</th>"
                "<th class='num'>est. return</th><th class='num'>avail30d</th></tr>"
            )
            for r in inj_df.iter_rows(named=True):
                ret_s = str(r["return_date"]) if r["return_date"] else "TBD"
                tag_s = f" ({r['baseline_tag']})" if r["baseline_tag"] else ""
                out.append(
                    f"<tr><td class='strong'>{html.escape(str(r['player_name']))}"
                    f"<span class='muted'>{html.escape(tag_s)}</span></td>"
                    f"<td class='muted'>{html.escape(str(r['eligible_positions'] or r['primary_pos']))}</td>"
                    f"<td><span class='pill'>{html.escape(str(r['fantasy_status']))}</span></td>"
                    f"<td class='muted'>{html.escape(str(r['injury']))}</td>"
                    f"<td class='num muted'>{r['games_missed_total']}/{r['team_gp']}</td>"
                    f"<td class='num'>{html.escape(ret_s)}</td>"
                    f"<td class='num'>{r['future_avail_pct']:.0%}</td></tr>"
                )
            out.append("</table>")

    out.append(
        "<div class='foot'>Team model selected walk-forward on prior-season holdout "
        "by Brier score (see NOTES.md). Spread is calibrated on model log-odds "
        "&mdash; not a market line. Projected final wins normalize for unassigned NBA Cup "
        "TBD games to an 82-game season. Player season-start projections use Marcel; "
        "minute-weighted per-36 decay takes over once a player has &ge;8 games.</div>"
    )
    out.append("</body></html>")

    p = PRED_DIR / f"board_{season}.html"
    p.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {p}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2026-27")
