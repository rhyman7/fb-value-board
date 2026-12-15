"""E2 check 1b: are NFL moneyline underdogs' Pinnacle no-vig chances (power method) too high at the close?
Reads boost_bands_rows.csv written by e2_boost_bands.py. One row per game per side (DK row only, to avoid
double counting the same outcome). SE of (won - fair p) clustered by game; by band and by season."""
import numpy as np, pandas as pd
d = pd.read_csv("/home/claude/imprev/work/E2/boost_bands_rows.csv")
def imp(o): return 100/(o+100) if o > 0 else -o/(-o+100)
q = d.p / d.price.map(imp); d = d[(q >= 0.8) & (q <= 1.15)]
h = d[(d.mkt == "h2h") & (d.out != 0.5)].sort_values("book").drop_duplicates(["game", "side"])
h["res"] = h.out - h.p
def cl(g):
    m = g.res.mean(); s = g.groupby("game").res.apply(lambda v: (v-m).sum()); G = len(s)
    return m, np.sqrt((s**2).sum()*G/(G-1))/len(g)
for lo, hi in [(-10000, -300), (-300, -150), (-150, 100), (100, 200), (200, 400), (400, 10000)]:
    g = h[(h.price > lo) & (h.price <= hi)]; m, se = cl(g)
    print(f"({lo:+},{hi:+}] n={len(g):4d} fair p {g.p.mean():.3f} won {g.out.mean():.3f}  won-fair {m:+.3f} ± {se:.3f}")
dog = h[h.price > 200]
for s, g in dog.groupby("season"):
    m, se = cl(g); print(f"  +200 and longer, season {s}: n={len(g)} won-fair {m:+.3f} ± {se:.3f}")
m, se = cl(dog); print(f"  +200 and longer, all: n={len(dog)} won-fair {m:+.3f} ± {se:.3f}  (fair {dog.p.mean():.3f}, won {dog.out.mean():.3f})")
