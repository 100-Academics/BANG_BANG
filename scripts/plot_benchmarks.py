"""Generate light- and dark-mode benchmark charts for README.md.

Usage: uv run python scripts/plot_benchmarks.py
Writes GitHub-theme-matched PNGs to DOCS/assets/:
  - team-benchmarks-light.png / team-benchmarks-dark.png
  - player-benchmarks-light.png / player-benchmarks-dark.png

Numbers are the verified 2025-26 holdout runs re-executed 2026-11-20
(post Log5 / offseason-reversion / minute-weighting fixes; team panel 1 =
post-warmup baselines, team panel 2 = full-season live A/B incl. early games).
Update the data dicts below after re-running scripts/eval_team.py,
scripts/eval_player_window.py, and scripts/exp_early_ab.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parents[1] / "DOCS" / "assets"

THEMES = {
    "light": {
        "bg": "#ffffff",
        "panel": "#f6f8fa",
        "fg": "#1f2328",
        "muted": "#59636e",
        "grid": "#d8dee4",
        "primary": "#0969da",
        "secondary": "#1a7f37",
        "accent": "#cf222e",
        "bar_muted": "#8c959f",
        "bar_mid": "#54aeff",
    },
    "dark": {
        "bg": "#0d1117",
        "panel": "#161b22",
        "fg": "#e6edf3",
        "muted": "#8b949e",
        "grid": "#30363d",
        "primary": "#58a6ff",
        "secondary": "#3fb950",
        "accent": "#f85149",
        "bar_muted": "#6e7681",
        "bar_mid": "#388bfd",
    },
}


def _style_ax(ax, t: dict[str, str]) -> None:
    ax.set_facecolor(t["panel"])
    ax.tick_params(colors=t["fg"], labelsize=9.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(t["grid"])
    ax.grid(axis="x", color=t["grid"], linestyle="--", linewidth=0.7, alpha=0.7)
    ax.set_axisbelow(True)


def make_team_chart(mode: str) -> Path:
    t = THEMES[mode]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=180)
    fig.patch.set_facecolor(t["bg"])

    # Panel 1: 2025-26 holdout accuracy (post-fix, update-all warmup convention)
    models = ["home_floor\n(58% const)", "netrtg_pyth\n(Log5 + shrinkage)", "elo_538\n(fresh + filtered)", "elo_538\n(carry + filtered)"]
    acc = [55.5, 68.9, 67.5, 68.2]
    colors = [t["bar_muted"], t["bar_mid"], t["primary"], t["secondary"]]
    y = np.arange(len(models))

    _style_ax(ax1, t)
    bars = ax1.barh(y, acc, height=0.55, color=colors, edgecolor="none")
    ax1.axvline(60.0, color=t["accent"], linestyle=":", linewidth=1.4, label="60% floor (AGENTS.md)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(models, color=t["fg"])
    ax1.set_xlim(50, 73)
    ax1.set_xlabel("Straight-Up Accuracy (%)", color=t["muted"], fontsize=9.5)
    ax1.set_title("2025-26 Holdout: Game Accuracy", color=t["fg"], fontsize=11, fontweight="bold", pad=10)
    for bar, val in zip(bars, acc):
        ax1.text(val + 0.45, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
                 va="center", ha="left", color=t["fg"], fontsize=9.5, fontweight="bold")
    leg = ax1.legend(loc="lower right", frameon=True, facecolor=t["bg"], edgecolor=t["grid"], fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(t["fg"])

    # Panel 2: Brier score (lower is better) — full-season live A/B arms on 2025-26
    arms = ["elo_fresh", "elo_carry\n(25% reversion)", "netrtg_carry\n(12-g prior)", "blend 50/50\n(SHIPS)"]
    brier = [0.2123, 0.2114, 0.2117, 0.2098]
    bcolors = [t["bar_muted"], t["bar_mid"], t["primary"], t["secondary"]]
    y2 = np.arange(len(arms))

    _style_ax(ax2, t)
    bars2 = ax2.barh(y2, brier, height=0.55, color=bcolors, edgecolor="none")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(arms, color=t["fg"])
    ax2.set_xlim(0.2088, 0.2135)
    ax2.set_xlabel("Brier Score (lower is better)", color=t["muted"], fontsize=9.5)
    ax2.set_title("2025-26 Holdout: Full-Season A/B (Brier)", color=t["fg"], fontsize=11, fontweight="bold", pad=10)
    for bar, val in zip(bars2, brier):
        ax2.text(val + 0.0002, bar.get_y() + bar.get_height() / 2, f"{val:.4f}",
                 va="center", ha="left", color=t["fg"], fontsize=9.5, fontweight="bold")

    fig.suptitle("BANG_BANG Team Baselines — 2025-26 Walk-Forward Holdout (verified 2026-11-20)",
                 color=t["fg"], fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = ASSETS_DIR / f"team-benchmarks-{mode}.png"
    fig.savefig(out, dpi=180, facecolor=t["bg"])
    plt.close(fig)
    return out


def make_player_chart(mode: str) -> Path:
    t = THEMES[mode]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=180,
                                   gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor(t["bg"])

    # Panel 1: 30-day PTS MAE across both 2025-26 holdout windows (active >= 30 pool)
    methods = [
        "per36_flat",
        "marcel\n(prior yr)",
        "per36_decay\n(minute-weighted)",
        "decay + 50/50\nmin blend",
    ]
    dec_mae = [64.1, 47.1, 39.3, 35.2]
    jan_mae = [73.3, 55.0, 47.5, 40.4]

    x = np.arange(len(methods))
    w = 0.35
    ax1.set_facecolor(t["panel"])
    ax1.tick_params(colors=t["fg"], labelsize=9)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax1.spines[spine].set_color(t["grid"])
    ax1.grid(axis="y", color=t["grid"], linestyle="--", linewidth=0.7, alpha=0.7)
    ax1.set_axisbelow(True)

    b1 = ax1.bar(x - w / 2, dec_mae, width=w, color=t["primary"], label="2025-12-01 holdout")
    b2 = ax1.bar(x + w / 2, jan_mae, width=w, color=t["secondary"], label="2026-01-15 holdout")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, color=t["fg"])
    ax1.set_ylim(0, 80)
    ax1.set_ylabel("30-Day PTS MAE (lower is better)", color=t["muted"], fontsize=9.5)
    ax1.set_title("30-Day Points Error Across Holdout Windows", color=t["fg"], fontsize=11, fontweight="bold", pad=10)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}",
                     ha="center", va="bottom", color=t["fg"], fontsize=8.5, fontweight="bold")
    leg = ax1.legend(loc="upper right", frameon=True, facecolor=t["bg"], edgecolor=t["grid"], fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(t["fg"])

    # Panel 2: Spearman rank correlation (2025-12-01 holdout, active pool)
    rmethods = ["per36_flat", "marcel", "per36_decay", "decay + blend"]
    rho = [0.635, 0.648, 0.772, 0.773]
    rcolors = [t["bar_muted"], t["bar_mid"], t["secondary"], t["primary"]]
    y2 = np.arange(len(rmethods))

    _style_ax(ax2, t)
    bars2 = ax2.barh(y2, rho, height=0.5, color=rcolors)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(rmethods, color=t["fg"])
    ax2.set_xlim(0.50, 0.85)
    ax2.set_xlabel("Spearman ρ (higher is better)", color=t["muted"], fontsize=9.5)
    ax2.set_title("Ranking Quality (Dec 2025 Holdout)", color=t["fg"], fontsize=11, fontweight="bold", pad=10)
    for bar, val in zip(bars2, rho):
        ax2.text(val + 0.006, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                 va="center", ha="left", color=t["fg"], fontsize=9.5, fontweight="bold")

    fig.suptitle("BANG_BANG Player 30-Day Projection Baselines — 2025-26 Holdout (verified 2026-11-20)",
                 color=t["fg"], fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = ASSETS_DIR / f"player-benchmarks-{mode}.png"
    fig.savefig(out, dpi=180, facecolor=t["bg"])
    plt.close(fig)
    return out


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for mode in ("light", "dark"):
        p1 = make_team_chart(mode)
        p2 = make_player_chart(mode)
        print(f"wrote {p1}")
        print(f"wrote {p2}")


if __name__ == "__main__":
    main()
