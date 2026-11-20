"""Early-season A/B: does carry matter in games 1-10? (verify round-2 claim)

Method: walk the FULL 2025-26 season once per arm (UPDATE-ALL, same as
predict.py _eval_arm), record p for every game, then score subsets:
  full (all), early (both teams <10 prior games), late (both >=10)
Plus paired bootstrap fresh vs carry on the early subset.
"""
import random

import polars as pl

from bang_bang.baselines.team_baselines import EloTracker, NetRtgTracker
from bang_bang.data.build import build_games
from bang_bang.data.fetch import fetch_schedule
from bang_bang.data.filters import filter_nba_games, nba_team_ids
from bang_bang.eval.metrics import team_outcome_metrics

SEASON, PRIOR, PRE = "2025-26", "2024-25", "2023-24"
random.seed(42)

nba = nba_team_ids(fetch_schedule(SEASON))
games = filter_nba_games(build_games(SEASON), nba).sort("game_date")
nba_pre = nba_team_ids(fetch_schedule(PRE))
pre_prior = filter_nba_games(build_games(PRE), nba_pre).sort("game_date")
nba_p = nba_team_ids(fetch_schedule(PRIOR))
prior_prior_games = filter_nba_games(build_games(PRIOR), nba_p).sort("game_date")


def walk_elo(tr, g):
    for r in g.iter_rows(named=True):
        tr.update(r["home_team_id"], r["away_team_id"], r["home_pts"], r["away_pts"], r["game_date"])


def walk_nr(tr, g):
    for r in g.iter_rows(named=True):
        tr.update(r["home_team_id"], r["away_team_id"], r["home_pts"], r["away_pts"], r["poss"], r["poss_away"])


def deep_carry(target):
    tr = EloTracker()
    for s in [PRE, PRIOR]:
        if s >= target:
            continue
        g = filter_nba_games(build_games(s), nba_team_ids(fetch_schedule(s)))
        walk_elo(tr, g)
        tr.regress_offseason(revert=0.25)
    return tr


def carry_nr():
    # agent's predict.py carries netrtg from the IMMEDIATELY PRIOR season (2024-25)
    tr = NetRtgTracker()
    walk_nr(tr, prior_prior_games)
    tr.regress_offseason(carry_games=12.0)
    return tr


def eval_full(elo=None, nr=None, w_elo=1.0):
    preds = []
    for r in games.iter_rows(named=True):
        pe = elo.predict(r["home_team_id"], r["away_team_id"], r["game_date"]) if elo else 0.5
        pn = nr.predict(r["home_team_id"], r["away_team_id"]) if nr else 0.5
        preds.append(w_elo * pe + (1 - w_elo) * pn)
        if elo:
            elo.update(r["home_team_id"], r["away_team_id"], r["home_pts"], r["away_pts"], r["game_date"])
        if nr:
            nr.update(r["home_team_id"], r["away_team_id"], r["home_pts"], r["away_pts"], r["poss"], r["poss_away"])
    return preds


# early/late index sets by walk position
cols = games.to_dict(as_series=False)
h_ids, a_ids = cols["home_team_id"], cols["away_team_id"]
gp_seen = {}
early_idx, late_idx = [], []
for i in range(len(h_ids)):
    gh, ga = gp_seen.get(h_ids[i], 0), gp_seen.get(a_ids[i], 0)
    if gh < 10 and ga < 10:
        early_idx.append(i)
    if gh >= 10 and ga >= 10:
        late_idx.append(i)
    gp_seen[h_ids[i]] = gh + 1
    gp_seen[a_ids[i]] = ga + 1


def score(preds, idx, label):
    sub = pl.DataFrame({
        "home_pts": [cols["home_pts"][i] for i in idx],
        "away_pts": [cols["away_pts"][i] for i in idx],
        "p": [preds[i] for i in idx],
    })
    m = team_outcome_metrics(sub, "p")
    print(f"  {label:5s} n={m['n']:5d}  acc={m['acc']:.3f}  brier={m['brier']:.4f}  logloss={m['logloss']:.4f}")
    return m


print(f"{SEASON}: n_full={len(games)}  early(both<10)={len(early_idx)}  late(both>=10)={len(late_idx)}")
all_preds = {}
for name, fn in {
    "elo_fresh": lambda: (EloTracker(), None, 1.0),
    "elo_carry": lambda: (deep_carry(SEASON), None, 1.0),
    "netrtg_carry": lambda: (None, carry_nr(), 0.0),
    "blend_50_50": lambda: (deep_carry(SEASON), carry_nr(), 0.5),
}.items():
    all_preds[name] = eval_full(*fn())
    print(f"\n{name}:")
    score(all_preds[name], list(range(len(h_ids))), "full")
    score(all_preds[name], early_idx, "early")
    score(all_preds[name], late_idx, "late")

# paired bootstrap fresh vs carry, early subset
n = len(early_idx)
outcomes = [1.0 if cols["home_pts"][i] > cols["away_pts"][i] else 0.0 for i in early_idx]
pf, pc = all_preds["elo_fresh"], all_preds["elo_carry"]
diffs = []
for _ in range(10000):
    b = [random.randrange(n) for _ in range(n)]
    bf = sum((outcomes[k] - pf[early_idx[k]]) ** 2 for k in range(n)) / n
    bc = sum((outcomes[k] - pc[early_idx[k]]) ** 2 for k in range(n)) / n
    diffs.append(bc - bf)
diffs.sort()
print(f"\nEARLY paired bootstrap (carry - fresh brier, + = carry better): "
      f"mean={sum(diffs)/len(diffs):+.4f} CI95=[{diffs[50]:+.4f}, {diffs[9949]:+.4f}] "
      f"P(carry worse)={sum(1 for d in diffs if d <= 0)/len(diffs):.3f}")
