"""Part 13: Prop Ladder live play logs (rhyman7/prop-ladder data/plays_log.json = 9-book,
fixed_plays_log.json = Fixed, pin_plays_log.json = Pinnacle; Odds API era from Nov 29, 2026).
Graded plays only. $10 flat at first price, no boost (as track.py). SEs are clustered by
game|player|stat (many rungs and books of one prop are one bet's worth of information).
"""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, math
import numpy as np, pandas as pd

P = REPOS+"/prop-ladder/data"


def imp(a):
    a = float(a)
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def load(f):
    d = pd.DataFrame(json.load(open(f"{P}/{f}")).values())
    return d


def cl_mean_se(x, cl):
    """mean and cluster-robust SE of a mean"""
    x = pd.Series(np.asarray(x, float)); cl = pd.Series(np.asarray(cl))
    m = x.mean(); r = (x - m).groupby(cl.values).sum()
    G = len(r); n = len(x)
    se = math.sqrt((r ** 2).sum() * G / (G - 1)) / n if G > 1 else float("nan")
    return m, se, G


def summ(d, label):
    if len(d) == 0:
        print(f"  {label}: none"); return
    cl = d.game + "|" + d.pid + "|" + d.stat
    roi, se, G = cl_mean_se(d.profit / 10, cl)
    naive = (d.profit / 10).std(ddof=1) / math.sqrt(len(d))
    nb = d[d.result.isin(["win", "loss"])]
    y = (nb.result == "win").astype(float)
    bt = ((nb.first_true - y) ** 2).mean(); bi = ((nb.first_imp - y) ** 2).mean()
    clv, clv_se, _ = cl_mean_se(d.last_imp - d.first_imp, cl)
    print(f"  {label}: plays {len(d)} props {G}  ROI {roi*100:+.1f}% +- {se*100:.1f} (naive SE {naive*100:.1f})  "
          f"won {y.mean()*100:.1f}% vs true said {nb.first_true.mean()*100:.1f}% vs price-implied {nb.first_imp.mean()*100:.1f}%  "
          f"price CLV {clv*100:+.2f} +- {clv_se*100:.2f} pts (price shortened {(d.last_imp>d.first_imp).mean()*100:.0f}%)")


for f, name in [("plays_log.json", "9-book (main pages)"), ("fixed_plays_log.json", "Fixed"), ("pin_plays_log.json", "Pinnacle")]:
    d = load(f)
    g = d[d.status == "graded"].copy()
    g["first_imp"] = g.first_odds.apply(imp)
    g["last_imp"] = g.last_odds.apply(imp)
    print(f"\n===== {name}: logged {len(d)}, graded {len(g)}, void {int((d.status=='void').sum())}, pending {int((d.status=='pending').sum())}; "
          f"games start {g.start.min()} .. {g.start.max()}")
    summ(g, "ALL")
    for s in ["NBA", "NCAAB", "NFL", "CFB"]:
        summ(g[g.sport == s], s)
    for b in ["dk", "fd", "ka"]:
        summ(g[g.book == b], f"book {b}")
    for lo, hi in [(0, .01), (.01, .03), (.03, .05), (.05, 1)]:
        summ(g[(g.first_edge >= lo) & (g.first_edge < hi)], f"edge {lo:.0%}-{hi:.0%}")
    ss = g[(g.first_edge >= .03) & (g.first_edge <= .05) & (g.first_odds <= -100) & (g.first_odds >= -499)]
    summ(ss, "SWEET SPOT (edge 3-5%, -100 to -499)")
    for s in ["NBA", "NCAAB"]:
        summ(ss[ss.sport == s], f"   sweet spot {s}")
    # calibration of first_true on graded plays, by band
    nb = g[g.result.isin(["win", "loss"])].copy(); nb["y"] = (nb.result == "win").astype(float)
    nb["band"] = (nb.first_true * 10).clip(0, 9.999).astype(int)
    cal = nb.groupby("band").agg(n=("y", "size"), said=("first_true", "mean"), won=("y", "mean"))
    cal["gap"] = cal.won - cal.said
    print("  calibration (plays only; selected where true > price, so biased toward overstatement):")
    print("   " + cal.round(3).to_string().replace("\n", "\n   "))
    # Brier: true vs price-implied (with vig) and vs the closing true (last_true)
    y = nb.y
    cl = nb.game + "|" + nb.pid + "|" + nb.stat
    m, se, _ = cl_mean_se((nb.first_true - y) ** 2 - (nb.first_imp - y) ** 2, cl)
    print(f"  Brier first_true {((nb.first_true-y)**2).mean():.4f} vs price-implied {((nb.first_imp-y)**2).mean():.4f}: diff {m:+.4f} +- {se:.4f}")
    m, se, _ = cl_mean_se((nb.last_true - y) ** 2 - (nb.first_true - y) ** 2, cl)
    print(f"  Brier last_true - first_true {m:+.4f} +- {se:.4f}")
    m, se, _ = cl_mean_se(nb.last_true - nb.first_imp, cl)
    print(f"  page's CLV (last true - first implied) {m*100:+.2f} +- {se*100:.2f} pts")
    if name.startswith("9-book"):
        nine = g
    if name == "Fixed":
        fixed = g

# SportsGameOdds era (to Nov 29)
for f in ["plays_log.json", "pin_plays_log.json", "wide_plays_log.json"]:
    d = pd.DataFrame(json.load(open(f"{P}/sgo/{f}")).values())
    g = d[d.status == "graded"].copy()
    if not len(g):
        print(f"\nSGO {f}: no graded"); continue
    g["first_imp"] = g.first_odds.apply(imp); g["last_imp"] = g.last_odds.apply(imp)
    print(f"\n===== SGO era {f}: graded {len(g)} starts {g.start.min()}..{g.start.max()}")
    summ(g, "ALL")
    for s in ["NBA", "NCAAB", "NFL", "CFB"]:
        summ(g[g.sport == s], s)
