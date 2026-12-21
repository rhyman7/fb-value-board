"""B6 (read-only): the NFL Parlays prop nudge (W_MAIN=0.2 toward the model, capped PULL_MAX) vs no nudge, on EVERY
2026 NFL two-sided main line in data/props/prop_log.csv (not only legs the Parlays page logged). Last row per
(game, player, stat, line) before kickoff ('close' snapshot preferred), over side. Books' number = mean of DK/FD
power no-vig, shaded by nflmodel/propshade (what parlays._nv_main returns); model = our_p of the over row.
Versions: nv (no nudge), cap 0.03, cap 0.075 (live). Brier vs result, push out; paired, SE clustered by game.
Also the model alone (pure our_p) for reference."""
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

import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/fb-value-board")
from nflmodel import odds as O, propshade
P = "/home/claude/fb-value-board/data/props/"
p = pd.read_csv(_prop_log(P + "prop_log.csv"), low_memory=False); r = pd.read_csv(P + "prop_results.csv")
p = p[(p.one_sided == 0) & (p.side == "over") & ~p.market.str.contains("alternate|anytime")]
p = p.merge(r[["row_id", "actual", "result"]], on="row_id"); p = p[p.result.isin(["win", "loss"])]
p["rank"] = p.snapshot.map({"close": 3, "refresh": 2, "flag": 1, "open": 0})
p = p.sort_values(["rank", "time"]).groupby(["game_id", "player_id", "stat", "line"]).tail(1)
def nv(row):
    b = json.loads(row.books); ps = []
    for k in ("draftkings", "fanduel"):
        q = b.get(k)
        if q and q[0] is not None and q[1] is not None: ps.append(O.no_vig_power(float(q[0]), float(q[1]))[0])
    return propshade.apply(float(np.mean(ps)), row.stat, row.pos) if ps else np.nan
p["nv"] = p.apply(nv, axis=1); p = p.dropna(subset=["nv", "our_p"])
pp = p.our_push.fillna(0); base = p.nv * (1 - pp)
y = (p.result == "win").astype(float)
V = {"no nudge": base, "cap .03": base + np.clip(0.2 * (p.our_p - base), -0.03, 0.03),
     "cap .075 (live)": base + np.clip(0.2 * (p.our_p - base), -0.075, 0.075), "model alone": p.our_p}
conf = (p.our_p - base).abs() <= 0.25   # parlays leaves CONFLICT legs out
def pair(a, b, m):
    d = ((a - y) ** 2 - (b - y) ** 2)[m]; g = d.groupby(p.game_id[m]).sum(); n = m.sum(); mu = g.sum() / n
    se = np.sqrt(len(g) / (len(g) - 1) * ((g - p.game_id[m].value_counts().reindex(g.index) * mu) ** 2).sum()) / n
    return f"{mu:+.5f} ± {se:.5f} (z {mu/se:+.2f})"
print(f"lines {len(p)}, games {p.game_id.nunique()}, weeks {p.week.min()}-{p.week.max()}, within CONFLICT {conf.sum()}")
for k in ("cap .03", "cap .075 (live)", "model alone"):
    print(f"Brier {k} - no nudge: {pair(V[k], V['no nudge'], conf)}")
print("Brier cap .075 - cap .03:", pair(V["cap .075 (live)"], V["cap .03"], conf))
print("mean |live - no nudge| =", round(float((V['cap .075 (live)'] - base).abs()[conf].mean()), 4))
for st, m in p[conf].groupby("stat").groups.items():
    mm = p.index.isin(m) & conf.values
    mm = pd.Series(mm, index=p.index)
    print(f"  {st:12s} n={mm.sum():4d} live-nonudge {pair(V['cap .075 (live)'], V['no nudge'], mm)}")
