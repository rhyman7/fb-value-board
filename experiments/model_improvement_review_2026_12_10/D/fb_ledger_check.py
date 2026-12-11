"""Reviewer D: re-settle fb-value-board NFL ledger + Best Bets + Recommended rows from nflverse final scores,
and compare the pick label's line with the graded line. Usage: python fb_ledger_check.py <fb repo> <ext dir>"""
import sys, os, re, collections
import pandas as pd, numpy as np
REPO, EXT = sys.argv[1], sys.argv[2]
g = pd.read_csv(os.path.join(EXT, "games.csv"))
sc = {r.game_id: (r.home_score, r.away_score) for r in g.itertuples() if pd.notna(r.home_score)}

def settle(market, side, line, hs, as_):
    margin, total = hs - as_, hs + as_
    if market == "Team total":
        team, ou = side.split("_"); pts = hs if team == "home" else as_
        diff = (1 if ou == "over" else -1) * (pts - line)
    else:
        s = 1 if side in ("home", "over") else -1
        diff = s * margin + line if market == "Spread" else s * (total - line) if market == "Total" else s * margin
    return "P" if diff == 0 else "L" if diff < 0 else "W"

for name, led, resf in [("ledger", "data/ledger.csv", "data/ledger_results.csv"), ("bestbets", "data/bestbets.csv", "data/bestbets_results.csv")]:
    L = pd.read_csv(os.path.join(REPO, led)); R = pd.read_csv(os.path.join(REPO, resf))
    print(name, "rows", len(L), "results", len(R), "dup result ids", int(R.row_id.duplicated().sum()), "dup ledger ids", int(L.row_id.duplicated().sum()))
    x = L.merge(R, on="row_id")
    c = collections.Counter(); ex = []
    for r in x.itertuples():
        if r.market.startswith("1H"):
            c["1H_skipped"] += 1; continue
        gid = r.data_id
        if gid not in sc:
            c["no_score"] += 1; continue
        hs, as_ = sc[gid]
        if (hs, as_) != (r.home_score, r.away_score):
            c["score_differs"] += 1; ex.append(("score", r.row_id, (hs, as_), (r.home_score, r.away_score)))
        e = settle(r.market, r.side, float(r.line), hs, as_)
        if e == r.result: c["match"] += 1
        else: c["MISMATCH"] += 1; ex.append(("res", r.row_id, e, r.result, r.line))
        # units check
        if r.result == "W":
            o = float(r.odds_net); u = round(o / 100 if o > 0 else 100 / -o, 4)
            if abs(u - r.units) > 1e-3: c["units_off"] += 1
    print(" ", dict(c)); [print("   ", e) for e in ex[:10]]
    # label vs graded line
    if "pick" in L.columns:
        bad = 0; n = 0; exs = []
        for r in L.itertuples():
            m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*$", str(r.pick))
            if r.market not in ("Spread", "Total") or not m: continue
            n += 1
            lab = float(m.group(1)); ln = float(r.line)
            if abs(abs(lab) - abs(ln)) > 1e-9:
                bad += 1; exs.append((r.row_id, r.pick, r.book, ln, r.odds))
        print("  label line != graded line:", bad, "of", n); [print("   ", e) for e in exs[:8]]
