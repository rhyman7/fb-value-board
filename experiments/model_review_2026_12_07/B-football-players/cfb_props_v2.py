"""College props, live 2026 weeks 10-13 (graded), from the Props section's own week files
docs/cfb/props/2026_w*.json (one row per prop at its 'priced' snapshot, the system's own grade).
Model (po/(po+pu)) vs raw DK/FD no-vig (power, both sides at that line, books averaged) vs logged fo.
CLV: close no-vig (cfo, same line only) minus priced no-vig, on the model-favoured side. ROI at best DK/FD price.
Re-grade check: system 'res' vs a re-grade from docs/cfb/archive actuals. SE clustered by game."""
import os, json, glob, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7")); B = R + "/fb-value-board/"
rows = []
for fn in sorted(glob.glob(B + "docs/cfb/props/2026_w*.json")):
    d = json.load(open(fn)); rows += [dict(p, week=d["week"]) for p in d["props"]]
P = pd.DataFrame(rows)
print("college prop rows by week:", P.groupby("week").size().to_dict(), "| graded:", P[P.res.notna()].groupby("week").size().to_dict())
print("result counts:", P.res.value_counts(dropna=False).to_dict(), "| flagged:", int(P.fl.notna().sum()), "| why-not:", P.wn.value_counts().to_dict())
def imp(o): o = float(o); return 100/(o+100) if o > 0 else -o/(-o+100)
def power(a, b):
    pa, pb = imp(a), imp(b); lo, hi = .5, 3.
    for _ in range(60):
        k = (lo+hi)/2
        if pa**k+pb**k > 1: lo = k
        else: hi = k
    return pa**k
def raw(bk):
    v = [power(x[0], x[1]) for b, x in (bk or {}).items() if b in ("draftkings", "fanduel") and x[0] is not None and x[1] is not None]
    return np.mean(v) if v else np.nan
def cl(x, g):
    x = pd.Series(np.asarray(x, float)); g = pd.Series(np.asarray(g)); m = x.mean(); s = (x-m).groupby(g).sum(); G = len(s)
    return m, (np.sqrt((s**2).sum())/len(x)*np.sqrt(G/(G-1)) if G > 1 else np.nan), len(x), G
f = lambda t: f"{t[0]:+.4f} ± {t[1]:.4f} (n={t[2]}, games={t[3]})"
P["raw"] = P.bk.map(raw)
m = P[(~P.alt) & P.raw.notna() & P.res.isin(["win", "loss"]) & (P.s != "anytime_td")].copy()
m["y"] = (m.res == "win").astype(float); m["pm"] = m.po/(m.po+m.pu)
m["bm"] = (m.pm-m.y)**2; m["br"] = (m.raw-m.y)**2; m["bf"] = (m.fo-m.y)**2
print(f"\nmain two-sided lines graded: {len(m)}; |fo - raw| mean {abs(m.fo-m.raw).mean():.4f}")
print("ALL: Brier model - raw no-vig", f(cl(m.bm-m.br, m.g)), f"| model {m.bm.mean():.4f} books {m.br.mean():.4f} | p model {m.pm.mean():.3f} books {m.raw.mean():.3f} over {m.y.mean():.3f}")
for st, g in m.groupby("s"):
    print(f"  {st:10s}", f(cl(g.bm-g.br, g.g)), f"p model {g.pm.mean():.3f} books {g.raw.mean():.3f} over {g.y.mean():.3f}")
for w, g in m.groupby("week"): print(f"  week {w}", f(cl(g.bm-g.br, g.g)))
# anytime TD (one-sided): model vs logged fo (assumed margin)
t = P[(P.s == "anytime_td") & P.res.isin(["win", "loss"])].copy(); t["y"] = (t.res == "win").astype(float)
print("anytime TD (one-sided, books' number assumes a margin): Brier model - books", f(cl((t.po-t.y)**2-(t.fo-t.y)**2, t.g)), f"p model {t.po.mean():.3f} books {t.fo.mean():.3f} hit {t.y.mean():.3f}")
# alt rungs over-only
a = P[P.alt & P.res.isin(["win", "loss"])].copy(); a["y"] = (a.res == "win").astype(float)
print("alt rungs: Brier model - books", f(cl((a.po-a.y)**2-(a.fo-a.y)**2, a.g)))
# ROI & CLV on model-favoured side, main lines
s = m.copy()
s["side_over"] = s.pm > s.raw
def best(bk, i):
    v = [x[i] for b, x in (bk or {}).items() if b in ("draftkings", "fanduel") and x[i] is not None]
    return max(v, key=lambda q: q/100 if q > 0 else 100/-q) if v else np.nan
s["price"] = [best(b, 0 if o else 1) for b, o in zip(s.bk, s.side_over)]
s["win"] = np.where(s.side_over, s.y, 1-s.y)
s["dec"] = s.price.map(lambda q: 1+q/100 if q > 0 else 1+100/-q)
s["profit"] = np.where(s.win == 1, s.dec-1, -1.0)
r = cl(s.profit, s.g); print(f"\nROI model-favoured side, best DK/FD price at pricing: {r[0]*100:+.1f}% ± {r[1]*100:.1f} (n={r[2]}, games={r[3]}); $10 units {s.profit.sum()*10:+.0f}")
e = s[(s.pm - s.raw).abs() >= .05]; r = cl(e.profit, e.g); print(f"   edge >= 5 pts: {r[0]*100:+.1f}% ± {r[1]*100:.1f} (n={r[2]})")
c = s[(s.cL == s.L) & s.cfo.notna()].copy()
c["clv"] = np.where(c.side_over, c.cfo-c.fo, c.fo-c.cfo); c2 = c[(c.cfo-c.fo).abs() > 1e-9]; r2 = cl(c2.clv*100, c2.g); print(f"CLV where the close differs from the priced number: {r2[0]:+.3f} ± {r2[1]:.3f} (n={r2[2]}, games={r2[3]})")
r = cl(c.clv*100, c.g); print(f"CLV (no-vig close same line, pts), model-favoured side: {r[0]:+.3f} ± {r[1]:.3f} (n={r[2]}, games={r[3]}); share with a same-line close {len(c)/len(s):.2f}")
cc = P[(~P.alt) & P.cfo.notna()]
print("close == priced (identical cfo & fo): share", round(((cc.cfo - cc.fo).abs() < 1e-9).mean(), 3))
# ---- re-grade from archive actuals
acts = {}
for fn in glob.glob(B + "docs/cfb/archive/2026_w*.json"):
    for g, a in (json.load(open(fn)).get("actuals") or {}).items(): acts[g] = a
AM = {"pass_yds": ["pass_yds"], "pass_td": ["pass_td"], "rush_yds": ["rush_yds"], "rec_yds": ["rec_yds"], "receptions": ["receptions"], "anytime_td": ["rush_td", "rec_td"]}
G = P[P.res.notna()].copy(); mine = []
for r in G.itertuples():
    a = (acts.get(r.g) or {}).get(str(r.id))
    if a is None: mine.append("void"); continue
    v = sum((a.get(k) or 0) for k in AM.get(r.s, [r.s])); mine.append("win" if v > r.L else ("push" if v == r.L else "loss"))
G["mine"] = mine
print("\nre-grade vs system result:", pd.crosstab(G.res, G.mine).to_dict())
