"""NFL frozen board projections (docs/archive/2026_w*.json, weeks with actuals) vs actuals, with
week-13 (Dec 3+) slice; Typical reach vs its 50% target (SE clustered by game); every-game floor
clear rate, and floor-or-below over rungs at DK/FD vs raw no-vig (logged fair, 10% margin for one-sided rungs)."""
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

import os, json, glob, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7")); B = R + "/fb-value-board/"
rows = []
for fn in sorted(glob.glob(B + "docs/archive/2026_w*.json")):
    d = json.load(open(fn))
    for g, pls in d["players"].items():
        act = (d.get("actuals") or {}).get(g)
        if not act: continue
        for p in pls:
            a = act.get(p["id"])
            for st in ["pass_yds", "rush_yds", "rec_yds", "receptions", "carries", "completions", "pass_att", "pass_td"]:
                pj = (p.get("proj") or {}).get(st)
                if pj is None or pj <= 0: continue
                fk = {"pass_yds": "pass", "rush_yds": "rush", "rec_yds": "rec"}.get(st)
                fl = (p.get("floor") or {}).get(fk, {}).get("floor") if fk else None
                rows.append(dict(week=d["week"], game=g, pid=p["id"], pos=p["pos"], stat=st, proj=pj,
                                 typ=(p.get("typical") or {}).get(st), floor=fl, status=p.get("status"),
                                 actual=None if a is None else a.get(st), played=a is not None))
df = pd.DataFrame(rows); p = df[df.played & df.actual.notna()].copy(); p["err"] = p.actual - p.proj
def cl(x, g):
    x = pd.Series(np.asarray(x, float)); g = pd.Series(np.asarray(g)); m = x.mean(); s = (x-m).groupby(g).sum(); G = len(s)
    return m, (np.sqrt((s**2).sum())/len(x)*np.sqrt(G/(G-1)) if G > 1 else np.nan), len(x), G
sig = p[((p.stat == "pass_yds") & (p.proj >= 150)) | ((p.stat == "rec_yds") & (p.proj >= 20)) | ((p.stat == "rush_yds") & (p.proj >= 20)) |
        ((p.stat == "receptions") & (p.proj >= 2)) | ((p.stat == "carries") & (p.proj >= 6)) |
        (p.stat.isin(["completions", "pass_att"]) & (p.proj >= 10)) | ((p.stat == "pass_td") & (p.proj >= 0.8))]
print("archive weeks with actuals:", sorted(p.week.unique()), "rows", len(sig))
for lab, s in [("weeks 6-13 all", sig), ("week 13 (Dec 3+)", sig[sig.week == 13]), ("weeks 6-12", sig[sig.week < 13])]:
    print(f"\n== {lab}: bias (actual - proj), SE by game")
    for st, g in s.groupby("stat"):
        m, se, n, G = cl(g.err, g.game)
        print(f"  {st:12s} n={n:4d} proj {g.proj.mean():6.1f} act {g.actual.mean():6.1f} bias {m:+6.2f} ± {se:5.2f}  MAE {g.err.abs().mean():6.2f}")
ty = sig[sig.typ.notna()].copy(); ty["hit"] = (ty.actual >= ty.typ).astype(float)
print("\nTypical reach (target 0.50):")
for lab, s in [("all", ty), ("week 13", ty[ty.week == 13])]:
    m, se, n, G = cl(s.hit, s.game); print(f"  {lab}: {m:.3f} ± {se:.3f} (n={n}, games={G})")
for st, g in ty.groupby("stat"):
    m, se, n, G = cl(g.hit, g.game); print(f"  {st}: {m:.3f} ± {se:.3f} (n={n})")
for pos, g in ty.groupby("pos"):
    m, se, n, G = cl(g.hit, g.game); print(f"  {pos}: {m:.3f} ± {se:.3f} (n={n})")
fl = sig[sig.floor.notna()].copy(); fl["hit"] = (fl.actual >= fl.floor).astype(float)
m, se, n, G = cl(fl.hit, fl.game); print(f"\nfloor cleared (actual >= floor): {m:.3f} ± {se:.3f} (n={n}, games={G}); week 13: {fl[fl.week==13].hit.mean():.3f} (n={(fl.week==13).sum()})")
# floor vs market: lowest alt over rung >= floor - i.e. rungs at or below floor
pl = pd.read_csv(_prop_log(B + "data/props/prop_log.csv"), low_memory=False, dtype={"player_id": str}); pr = pd.read_csv(B + "data/props/prop_results.csv")
mk = {"player_pass_yds_alternate": "pass_yds", "player_rush_yds_alternate": "rush_yds", "player_reception_yds_alternate": "rec_yds"}
a = pl[(pl.snapshot == "flag") & pl.market.isin(mk) & (pl.side == "over")].merge(pr, on="row_id")
a = a[a.result.isin(["win", "loss"])].assign(stat=lambda x: x.market.map(mk))
j = a.merge(fl[["game", "pid", "stat", "floor"]].rename(columns={"game": "game_id", "pid": "player_id"}), on=["game_id", "player_id", "stat"])
j = j[j.line <= j.floor].copy(); j["y"] = (j.result == "win").astype(float)
dec = j.price.map(lambda q: 1+q/100 if q > 0 else 1+100/-q); j["profit"] = np.where(j.y == 1, dec-1, -1)
m1 = cl(j.y, j.game_id); m2 = cl(j.profit, j.game_id); bd = cl((j.fair-j.y)**2 - 0, j.game_id)
print(f"rungs at/below the floor (DK/FD best price at pricing): n={len(j)} games={j.game_id.nunique()} cleared {m1[0]:.3f} ± {m1[1]:.3f}; books' no-vig {j.fair.mean():.3f}; model {(j.our_p).mean():.3f}; ROI {m2[0]*100:+.1f}% ± {m2[1]*100:.1f}")
