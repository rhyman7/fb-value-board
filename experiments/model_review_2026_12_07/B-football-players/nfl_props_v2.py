"""NFL live props, Dec 7 2026 rerun (extends nfl_props_live.py).
Fixes vs the Dec 3 script: (1) one row per side at its FIRST flag pricing (dedupe);
(2) market = RAW books' no-vig (power method per book, DK/FD averaged, both sides at the same line),
    not the logged `fair`, which since Nov 9 carries the over-lean shade (propshade) on main lines;
    the shaded number is reported alongside; (3) model chance conditioned on no push;
(4) CLV vs the raw no-vig close at the same line; (5) slice: games kicking off Dec 3+ (week 13).
Reads fb-value-board/data/props/prop_log.csv + prop_results.csv. Read-only. SE clustered by game."""
def _prop_log(path):
    """The NFL prop log became weekly files under data/props/prop_log/ on Dec 19, 2026 (review item B1).
    Given the old prop_log.csv path, hand pandas the weekly files joined, header once (same rows,
    same order as nflmodel.proplog.read_log). The old file is used if it still exists."""
    import glob as _g, io as _io, os as _os
    path = str(path)
    if _os.path.exists(path):
        return path
    files = sorted(_g.glob(_os.path.join(path[:-len(".csv")], "*.csv")))
    if not files:
        return path
    parts = []
    for i, f in enumerate(files):
        with open(f, newline="") as fh:
            t = fh.read()
        parts.append(t if i == 0 else t.split("\n", 1)[1] if "\n" in t else "")
    return _io.StringIO("".join(parts))

import os, json, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7"))
D = R + "/fb-value-board/data/props/"
pl = pd.read_csv(_prop_log(D + "prop_log.csv"), low_memory=False, dtype={"player_id": str})
pr = pd.read_csv(D + "prop_results.csv")

def imp(o): o = float(o); return 100/(o+100) if o > 0 else -o/(-o+100)
def power(a, b):
    pa, pb = imp(a), imp(b); lo, hi = 0.5, 3.0
    for _ in range(60):
        k = (lo+hi)/2
        if pa**k + pb**k > 1: lo = k
        else: hi = k
    return pa**k
def raw_fair(bk):
    try: d = json.loads(bk)
    except Exception: return np.nan, 0
    v = [power(x[0], x[1]) for b, x in d.items() if b in ("draftkings", "fanduel") and x[0] is not None and x[1] is not None]
    return (np.mean(v) if v else np.nan), len(v)
def dec(p): p = float(p); return 1+p/100 if p > 0 else 1+100/-p
def cl(x, g):
    d = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(g)}); n = len(d)
    if n < 2: return (d.x.mean() if n else np.nan), np.nan, n, d.g.nunique()
    m = d.x.mean(); s = d.groupby("g").x.apply(lambda v: (v-m).sum()); G = len(s)
    return m, (np.sqrt((s**2).sum())/n*np.sqrt(G/(G-1)) if G > 1 else np.nan), n, G
def fmt(t): m, se, n, G = t; return f"{m:+.4f} ± {se:.4f} (n={n}, games={G}, z={m/se if se else np.nan:+.1f})"

key = ["event_id", "player_id", "market", "line", "side"]
fl = pl[pl.snapshot == "flag"].sort_values("time")
print("flag rows", len(fl), "dupes of key", fl.duplicated(key).sum())
fl = fl.drop_duplicates(key, keep="first").merge(pr, on="row_id", how="left")
fl["alt"] = fl.market.str.contains("alternate")
fl["since_dec3"] = fl.week >= 13
print("flagged rows in whole log:", int(pl.flagged.sum()), " nonzero stake:", int((pl.stake.fillna(0) > 0).sum()),
      " why_not without 'paused':", int((~pl.why_not.fillna("").str.contains("paused")).sum()))
print("results:", fl.result.value_counts(dropna=False).to_dict())

# ---------- main two-sided lines, over side ----------
m = fl[(~fl.alt) & (fl.one_sided == 0) & (fl.side == "over") & fl.result.isin(["win", "loss"])].copy()
rf = m.books.map(raw_fair); m["raw"] = [a for a, b in rf]; m["nb"] = [b for a, b in rf]
m = m[m.raw.notna()].copy()
m["y"] = (m.result == "win").astype(float)
m["pm"] = m.our_p / (1 - m.our_push.fillna(0)).clip(lower=1e-9)
eps = 1e-6
def ll(p, y): p = np.clip(p, eps, 1-eps); return -(y*np.log(p)+(1-y)*np.log(1-p))
m["b_m"] = (m.pm-m.y)**2; m["b_r"] = (m.raw-m.y)**2; m["b_s"] = (m.fair-m.y)**2
m["l_m"] = ll(m.pm, m.y); m["l_r"] = ll(m.raw, m.y)
print("\nshade check: mean(logged fair - raw no-vig) by stat:", m.groupby("stat").apply(lambda g: round((g.fair-g.raw).mean(), 4), include_groups=False).to_dict())
out = {}
for lab, sub in [("ALL wk8-13", m), ("since Dec 3 (wk13)", m[m.since_dec3]), ("before Dec 3 (wk8-12)", m[~m.since_dec3])]:
    print(f"\n== {lab}: Brier model - raw no-vig", fmt(cl(sub.b_m-sub.b_r, sub.game_id)),
          "| logloss", fmt(cl(sub.l_m-sub.l_r, sub.game_id)),
          "| shaded - raw", fmt(cl(sub.b_s-sub.b_r, sub.game_id)))
    print(f"   Brier model {sub.b_m.mean():.4f} raw {sub.b_r.mean():.4f} shaded {sub.b_s.mean():.4f}; mean p model {sub.pm.mean():.3f} raw {sub.raw.mean():.3f} over-rate {sub.y.mean():.3f}")
    out[lab] = dict(zip(["d", "se", "n", "G"], cl(sub.b_m-sub.b_r, sub.game_id)))
rows = []
for st, g in m.groupby("stat"):
    d, se, n, G = cl(g.b_m-g.b_r, g.game_id); dl, sl, _, _ = cl(g.l_m-g.l_r, g.game_id)
    rows.append(dict(stat=st, n=n, games=G, brier_model=round(g.b_m.mean(), 4), brier_raw=round(g.b_r.mean(), 4), diff=round(d, 4), se=round(se, 4), z=round(d/se, 1),
                     dlogloss=round(dl, 4), se_ll=round(sl, 4), p_model=round(g.pm.mean(), 3), p_raw=round(g.raw.mean(), 3), over=round(g.y.mean(), 3)))
print("\nby stat (all weeks):"); print(pd.DataFrame(rows).to_string(index=False))
print("\nby week:"); print(m.groupby("week").apply(lambda g: pd.Series(dict(n=len(g), p_model=g.pm.mean(), p_raw=g.raw.mean(), over=g.y.mean(), d=g.b_m.mean()-g.b_r.mean())), include_groups=False).round(4).to_string())

# ---------- ROI at $10: model-favoured side vs raw no-vig, best DK/FD price at pricing ----------
s = fl[(~fl.alt) & (fl.one_sided == 0) & fl.result.isin(["win", "loss", "push"])].copy()
rf = s.books.map(raw_fair); s["raw_over"] = [a for a, b in rf]
s = s[s.raw_over.notna()].copy()
s["raw_side"] = np.where(s.side == "over", s.raw_over, 1-s.raw_over)
s["pm_side"] = s.our_p / (1 - s.our_push.fillna(0)).clip(lower=1e-9)
s["edge_raw"] = s.pm_side - s.raw_side
s["profit"] = np.where(s.result == "win", s.price.map(dec)-1, np.where(s.result == "push", 0, -1.0))
def roi(g, lab):
    r = cl(g.profit, g.game_id); print(f"  {lab}: ROI {r[0]*100:+.1f}% ± {r[1]*100:.1f} (n={r[2]}, games={r[3]}), $10 units {g.profit.sum()*10:+.0f}")
    return r
print("\nROI at best DK/FD price at pricing (flat $10):")
fav = s[s.edge_raw > 0]
roi(fav, "model-favoured side (raw edge>0), all"); roi(fav[fav.edge_raw >= .05], "raw edge>=5pts")
roi(fav[fav.since_dec3], "model-favoured, since Dec 3"); roi(s[s.side == "under"], "every under (reference)")
wb = fl[(fl.why_not == "paused") & fl.result.isin(["win", "loss", "push"])].copy()
wb["profit"] = np.where(wb.result == "win", wb.price.map(dec)-1, np.where(wb.result == "push", 0, -1.0))
roi(wb, "would-be flags (all gates but pause), main+alt"); roi(wb[wb.since_dec3], "would-be flags since Dec 3")

# ---------- CLV: pricing -> close, same line & side, raw no-vig ----------
c = pl[pl.snapshot == "close"].sort_values("time").drop_duplicates(key, keep="last")[key+["books", "time", "commence"]]
cr = c.books.map(raw_fair); c["close_raw_over"] = [a for a, b in cr]
j = s.merge(c[key+["close_raw_over"]], on=key)
j = j[j.close_raw_over.notna()].copy()
j["close_side"] = np.where(j.side == "over", j.close_raw_over, 1-j.close_raw_over)
j["clv_pts"] = j.close_side - j.raw_side
j["clv_ev"] = j.close_side*j.price.map(dec) - 1
print(f"\nCLV (main two-sided, same line at close): matched {len(j)} of {len(s)} sides; games {j.game_id.nunique()} of {s.game_id.nunique()}")
for lab, g in [("model-favoured side", j[j.edge_raw > 0]), ("raw edge>=5", j[j.edge_raw >= .05]),
               ("model-favoured since Dec 3", j[(j.edge_raw > 0) & j.since_dec3]), ("model-favoured before Dec 3", j[(j.edge_raw > 0) & ~j.since_dec3]),
               ("would-be flags (main)", j[j.why_not == "paused"])]:
    a = cl(g.clv_pts*100, g.game_id); b = cl(g.clv_ev*100, g.game_id)
    print(f"  {lab}: CLV {a[0]:+.2f} pts ± {a[1]:.2f}; EV at close of best price {b[0]:+.2f}% ± {b[1]:.2f} (n={a[2]}, games={a[3]})")
# is close movement toward the model? correlation of model-vs-market gap with close move on over side
o = j[j.side == "over"]
beta = np.polyfit(o.pm_side-o.raw_side, o.close_side-o.raw_side, 1)[0]
print(f"  slope of close move on (model - raw) gap, over side: {beta:+.3f} (n={len(o)})")

# ---------- calibration of the logged chance vs raw no-vig for ALL priced sides incl. alt ----------
json.dump({k: [float(x) for x in v.values()] for k, v in out.items()}, open(os.environ.get("REVIEW_WORK", os.path.expanduser("~/review/work")) + "/B/nfl_props_v2.json", "w"))
# baseline: every under / every over regardless of model
for sd in ["under", "over"]:
    g = j[j.side == sd]; a = cl(g.clv_pts*100, g.game_id); print(f"  baseline every {sd}: CLV {a[0]:+.2f} pts ± {a[1]:.2f} (n={a[2]})")
g = j[(j.edge_raw > 0) & (j.side == "over")]; a = cl(g.clv_pts*100, g.game_id); print(f"  model-favoured overs: CLV {a[0]:+.2f} ± {a[1]:.2f} (n={a[2]})")
g = j[(j.edge_raw > 0) & (j.side == "under")]; a = cl(g.clv_pts*100, g.game_id); print(f"  model-favoured unders: CLV {a[0]:+.2f} ± {a[1]:.2f} (n={a[2]})")
print("share of model-favoured sides that are unders:", round((fav.side == "under").mean(), 3))
