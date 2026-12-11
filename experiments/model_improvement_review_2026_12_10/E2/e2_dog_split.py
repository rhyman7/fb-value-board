"""E2 check 1e: is the NFL dog gap about the price band or about where DK/FD sit vs Pinnacle?
Reads boost_bands_rows.csv. h2h, one DK row per game side (FD if no DK). Bands by Pinnacle fair p, then
within +200-or-longer book prices split by whether the book's implied chance is below Pinnacle's fair
(book longer than Pinnacle = 'book longer') or not. SE clustered by game."""
import numpy as np, pandas as pd
d = pd.read_csv("/home/claude/imprev/work/E2/boost_bands_rows.csv")
def imp(o): return 100/(o+100) if o > 0 else -o/(-o+100)
h = d[(d.mkt == "h2h") & (d.out != 0.5)].sort_values("book").drop_duplicates(["game", "side"]).copy()
h["bi"] = h.price.map(imp); h["res"] = h.out - h.p
def cl(g):
    m = g.res.mean(); s = g.groupby("game").res.apply(lambda v: (v-m).sum()); G = len(s)
    return f"n={len(g):4d} won-fair {m:+.3f} ± {np.sqrt((s**2).sum()*G/(G-1))/len(g):.3f}"
for lo, hi in [(0, .2), (.2, .33), (.33, .67), (.67, .8), (.8, 1)]:
    print(f"Pinnacle fair {lo:.2f}-{hi:.2f}", cl(h[(h.p > lo) & (h.p <= hi)]))
dog = h[h.price > 200]
print("+200 or longer, book longer than Pinnacle fair:", cl(dog[dog.bi < dog.p]))
print("+200 or longer, book shorter/equal:           ", cl(dog[dog.bi >= dog.p]))
print("all +200 or longer, gap book implied minus Pinnacle fair, mean:", round((dog.bi - dog.p).mean(), 4))
