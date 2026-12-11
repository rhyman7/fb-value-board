"""Reviewer D: re-settle the Best Bets record (final card at kickoff) from nflverse scores (NFL) and
compare with bestbets_results.csv. Usage: python fb_bestbets_check.py <fb repo> <ext dir>"""
import sys, os, collections
import pandas as pd
REPO, EXT = sys.argv[1], sys.argv[2]
g = pd.read_csv(os.path.join(EXT, "games.csv"))
sc = {r.game_id: (r.home_score, r.away_score) for r in g.itertuples() if pd.notna(r.home_score)}
df = pd.read_csv(os.path.join(REPO, "data/bestbets.csv"), dtype=str)
ko = dict(zip(df.row_id, df.kickoff))
d = df[[a.replace(" ", "T") < ko[r].replace("Z", "") for r, a in zip(df.row_id, df["at"])]]
f = d.sort_values("at", kind="stable").groupby("row_id", sort=False).tail(1)
f = f[f.on_card.astype(float) == 1]
R = pd.read_csv(os.path.join(REPO, "data/bestbets_results.csv"))
x = f.merge(R, on="row_id")
print("final-card rows", len(f), "graded", len(x), "results file", len(R))
c = collections.Counter()
for r in x.itertuples():
    if r.market.startswith("1H"): c["1H"] += 1; continue
    hs, as_ = sc.get(r.data_id, (None, None))
    if hs is None: c["noscore"] += 1; continue
    line = float(r.line); m, t = hs - as_, hs + as_
    if r.market == "Team total":
        tm, ou = r.side.split("_"); diff = (1 if ou == "over" else -1) * ((hs if tm == "home" else as_) - line)
    else:
        s = 1 if r.side in ("home", "over") else -1
        diff = s * m + line if r.market == "Spread" else s * (t - line) if r.market == "Total" else s * m
    e = "P" if diff == 0 else "L" if diff < 0 else "W"
    c["match" if e == r.result else "MISMATCH"] += 1
    if e != r.result: print(r.row_id, r.line, (hs, as_), r.result, e)
print(dict(c))
