"""E2 check 3: what happens to DK/FD closing prices that 'beat Pinnacle's no-vig by >= 1% per $1'
(the boards' price-tier rule, sheet.PRICE_MIN = 0.01) on NFL 2020-2025 closes. Reads
boost_bands_rows_unfiltered.csv (written by e2_boost_bands.py: last close snapshot per game/market/book/side,
Pinnacle power no-vig in the same snapshot, no stale filter). Realized ROI flat $1, pushes refunded;
won-minus-fair; SE clustered by game. By market and by price band, and by size of the claimed edge."""
import numpy as np, pandas as pd
d = pd.read_csv("/home/claude/imprev/work/E2/boost_bands_rows_unfiltered.csv")
def dec(o): return 1+o/100 if o > 0 else 1+100/-o
d["dec"] = d.price.map(dec); d["ev"] = d.p*d.dec - 1
d["roi"] = np.where(d.out == 1, d.dec-1, np.where(d.out == 0.5, 0.0, -1.0))
d["res"] = np.where(d.out == 0.5, np.nan, d.out - d.p)
def cl(x, g):
    t = pd.DataFrame({"x": x, "g": g}).dropna(); m = t.x.mean(); s = t.groupby("g").x.apply(lambda v: (v-m).sum()); G = len(s)
    return f"{m:+.3f} ± {np.sqrt((s**2).sum()*G/(G-1))/len(t) if G > 1 else float('nan'):.3f}"
f = d[d.ev >= 0.01]
print(f"NFL 2020-2025 closes: {len(d):,} DK/FD prices; flagged (EV vs Pinnacle >= 1%): {len(f):,} ({f.game.nunique()} games)")
for mkt, x in f.groupby("mkt"):
    print(f"  {mkt:7s} n={len(x):4d} claimed EV {x.ev.mean():+.3f} | realized ROI {cl(x.roi.values, x.game.values)} | won-fair {cl(x.res.values, x.game.values)}")
x = f[f.mkt == "h2h"]
for lo, hi in [(-10000, -150), (-150, 200), (200, 10000)]:
    y = x[(x.price > lo) & (x.price <= hi)]
    print(f"  h2h ({lo:+},{hi:+}] n={len(y):4d} claimed {y.ev.mean():+.3f} realized {cl(y.roi.values, y.game.values)} won-fair {cl(y.res.values, y.game.values)}")
for lo, hi in [(0.01, 0.03), (0.03, 0.06), (0.06, 9)]:
    y = f[(f.ev >= lo) & (f.ev < hi)]
    print(f"  claimed EV {lo:.2f}-{hi:.2f}: n={len(y):4d} realized {cl(y.roi.values, y.game.values)} won-fair {cl(y.res.values, y.game.values)}")
print(f"  all DK/FD prices (not flagged): realized {cl(d.roi.values, d.game.values)} claimed {d.ev.mean():+.3f}")
