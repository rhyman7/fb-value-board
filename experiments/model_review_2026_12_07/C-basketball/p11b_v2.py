"""Part 11b (Dec 7 rerun): do the live matchup grades predict anything? For each date, the last committed
bb-value-board docs/nba/matchups.json whose own `date` is that day (git history of origin/main, read with
`git show`), cards matched to hoopR 2026-27 box scores (played games only).
Outcome: actual / player's season avg (card's avg) - 1, against the grade pct. Correlation with Fisher-free
SE (1-r^2)/sqrt(n-2) (cards within a night are not independent, so this SE is optimistic) plus a by-game
clustered slope SE. Also: MAE of the applied projection vs proj_before_grade where applied (points, rebounds).
"""
import os, json, math, subprocess
import numpy as np, pandas as pd
REPOS = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7"))
WORK = os.environ.get("REVIEW_WORK", os.path.expanduser("~/review/work"))
R = REPOS + "/bb-value-board"; H = WORK + "/C/hoopr"; OUT = WORK + "/C/matchups"
os.makedirs(OUT, exist_ok=True)
log = subprocess.run(["git", "-C", R, "log", "origin/main", "--format=%H %cI", "--", "docs/nba/matchups.json"], capture_output=True, text=True).stdout.split("\n")
best = {}
for line in log:
    if not line: continue
    h, t = line.split()
    p = f"{OUT}/{h}.json"
    if not os.path.exists(p):
        txt = subprocess.run(["git", "-C", R, "show", f"{h}:docs/nba/matchups.json"], capture_output=True, text=True).stdout
        open(p, "w").write(txt)
    try: d = json.load(open(p))
    except Exception: continue
    k = d.get("date")
    if k and (k not in best or d["generatedAt"] > best[k]["generatedAt"]):
        best[k] = d
pb = pd.read_parquet(f"{H}/nba_player_box_2027.parquet")
pb["threes"] = pb.three_point_field_goals_made
pb = pb[(~pb.did_not_play.fillna(False)) & (pb.minutes.fillna(0) > 0)]
pb["d"] = pb.game_date.astype(str)
box = pb.drop_duplicates(["athlete_id", "d"]).set_index(["athlete_id", "d"])
rows = []
for date, d in best.items():
    for c in d["cards"]:
        k = (c["id"], date)
        if k in box.index:
            rows.append(dict(date=date, gid=box.loc[k, "game_id"], stat=c["stat"], pct=c["pct"], avg=c["avg"], proj=c["proj"],
                             pbg=c.get("proj_before_grade"), applied=c.get("applied"), act=box.loc[k, c["stat"]]))
x = pd.DataFrame(rows)
print("dates with a matchups.json:", sorted(best)); print("cards matched to a played game:", len(x), x.groupby("date").size().to_dict())


def slope_cl(xv, yv, g):
    xv = np.asarray(xv, float); yv = np.asarray(yv, float); xc = xv - xv.mean()
    b = (xc * (yv - yv.mean())).sum() / (xc ** 2).sum(); e = yv - yv.mean() - b * xc
    s = pd.Series(xc * e).groupby(np.asarray(g)).sum(); G = len(s)
    return b, math.sqrt((s ** 2).sum() * G / (G - 1)) / (xc ** 2).sum()


for per, xx in [("all", x), ("Dec 3+ (after the review)", x[x.date >= "2026-12-03"])]:
    print(f"\n== {per}: n={len(xx)}")
    rel_all = xx.act / xx.avg.clip(lower=0.5) - 1
    r = np.corrcoef(xx.pct, rel_all)[0, 1]; n = len(xx)
    b, bse = slope_cl(xx.pct / 100, rel_all, xx.gid)
    print(f"  pooled corr {r:+.3f} +- {(1-r**2)/math.sqrt(n-2):.3f}; slope of (actual/avg-1) on grade {b:+.3f} +- {bse:.3f} (clustered by game; 1 = grade fully realised)")
    for s, g in xx.groupby("stat"):
        rel = g.act / g.avg.clip(lower=0.5) - 1
        r = np.corrcoef(g.pct, rel)[0, 1]; n = len(g)
        b, bse = slope_cl(g.pct / 100, rel, g.gid)
        hi = g[g.pct >= 5]; lo = g[g.pct <= -5]
        print(f"  {s:9s} n={n} corr {r:+.3f} +- {(1-r**2)/math.sqrt(n-2):.3f}; slope {b:+.3f} +- {bse:.3f}; Best (>=+5%) act/avg {(hi.act.sum()/hi.avg.sum()-1)*100:+.1f}% (n={len(hi)}), Toughest (<=-5%) {(lo.act.sum()/lo.avg.sum()-1)*100:+.1f}% (n={len(lo)})")
        gg = g[(g.applied == True) & g.pbg.notna()]
        if len(gg) > 2:
            dd = (gg.proj - gg.act).abs() - (gg.pbg - gg.act).abs()
            s_ = pd.Series(dd.values - dd.mean()).groupby(gg.gid.values).sum(); G = len(s_)
            print(f"            applied: MAE with grade - without {dd.mean():+.4f} +- {math.sqrt((s_**2).sum()*G/(G-1))/len(dd):.4f} (n={len(gg)})")
