"""B7 (read-only): do the live rows add up? Latest shadow build per league (with the noop drift control). For each board
number: all_off - live vs the sum over live rows of (row off - live). Reports by kind/qty: share of numbers where
|all_off - live - sum| > 10% of |all_off - live| (interaction), and which pairs of rows move the same numbers
(overlap counts) — 'two shades on one number'. Waiting rows and fitted rows (nfl-totals-cap etc.) are excluded from
the sum unless in all_off (fitted rows are not in all_off? checked by comparing)."""
import sys, json, numpy as np, pandas as pd, itertools
from pathlib import Path
LOG = Path("/home/claude/imprev/work/B/shadow/fb-value-board")
sys.path.insert(0, "/home/claude/fb-value-board/scripts"); import shadow_read as S
wl = json.load(open("/home/claude/fb-value-board/data/whats_live.json"))
applied = {r["id"] for r in wl["applied"]}; fitted = {r["id"] for r in wl["fitted"]}
for lg in ("nfl", "cfb"):
    d = S.read_league(LOG, lg); b = d.built.max(); d = d[d.built == b]
    K = ["kind", "key", "qty"]
    live = d[d.col == "live"].set_index(K).value
    # per-shard baselines
    shard = d[d.col == "shard"].set_index("key").value.to_dict()
    noops = d[d.col.str.startswith("noop@")]
    drift = set(map(tuple, noops[K].values))
    def col(c):
        x = d[d.col == c].set_index(K).value
        k = int(shard.get(c, 1)); base = live.copy()
        if k > 1:
            own = d[d.col == f"live@{k}"].set_index(K).value; base.loc[own.index.intersection(base.index)] = own
        full = base.copy(); full.loc[x.index.intersection(full.index)] = x.loc[x.index.intersection(full.index)]
        return (full - base)
    cols = sorted(set(d.col) & (applied | fitted))
    D = pd.DataFrame({c: col(c) for c in cols}).fillna(0)
    A = col("all_off").fillna(0)
    keep = [i for i in D.index if i not in drift]
    D = D.loc[keep]; A = A.loc[keep]
    print(f"===== {lg} build {b}: numbers {len(D)} (drift-dropped {len(drift)}), rows {len(cols)}; in all_off? fitted rows:",
          {f: bool(((D[f] != 0) & (A == 0)).sum() == 0) for f in fitted & set(cols)})
    ins = [c for c in cols if c in applied or c in fitted]   # all_off also carries the fitted rows' flips (bug, see b8)
    S_ = D[ins].sum(axis=1)
    for (k, q), idx in D.groupby(level=[0, 2]).groups.items():
        a = A.loc[idx]; s = S_.loc[idx]; mv = a != 0
        if mv.sum() == 0: continue
        inter = ((a - s).abs() > 0.1 * a.abs()) & mv
        nrows = (D.loc[idx, ins] != 0).sum(axis=1)
        rel = (a - s).abs()[mv].mean() / a.abs()[mv].mean(); print(f"  [mean abs sum of singles {s.abs()[mv].mean():.4g}; corr(all_off, sum) {np.corrcoef(a[mv], s[mv])[0,1] if mv.sum()>2 else float('nan'):.2f}]", end="")
        print(f"  {k}.{q}: mean|all_off - sum of single rows| / mean|all_off - live| = {rel:.2f};", end="")
        print(f"  {k}.{q}: moved by all_off {int(mv.sum())}/{len(idx)}; mean |all_off-live| {a.abs()[mv].mean():.4g}; "
              f"non-additive {int(inter.sum())} ({inter.sum()/mv.sum():.0%}); rows touching each moved number: median {nrows[mv].median():.0f}, max {nrows[mv].max()}")
    # pairs of applied rows moving the same board-facing numbers
    face = [i for i in D.index if (i[0], i[2]) in {("prop", "p_over"), ("leg", "w"), ("leg", "pm"), ("game", "proj_margin"), ("game", "proj_total"), ("game", "win_adj")}]
    M = (D.loc[face, ins] != 0)
    ov = []
    for a_, b_ in itertools.combinations(ins, 2):
        n = int((M[a_] & M[b_]).sum())
        if n: ov.append((a_, b_, n, int(M[a_].sum()), int(M[b_].sum())))
    ov.sort(key=lambda x: -x[2])
    print("  top overlaps on board-facing numbers (row A, row B, both, A alone total, B total):")
    for o in ov[:12]: print("   ", o)
