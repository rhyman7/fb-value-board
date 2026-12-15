"""E2 check 4: promo targeting table from NFL 2020-2025 DK/FD closes (pre-kickoff) vs Pinnacle power no-vig.
Reads boost_bands_rows_unfiltered.csv (from e2_boost_bands.py). Per $1, fair EV of:
  profit boost b (25%/50%) = p*(dec-1)*(1+b) - (1-p);
  a free bet (stake not returned) = p*(dec-1)  ('conversion rate');
  a no-sweat bet refunded as a free bet = (p*dec - 1) + (1-p)*FB, FB = best band's free-bet conversion.
Then parlay-only boosts: EV by number of independent legs, each leg at the median spread-market leg
(fair p and DK/FD price from the same rows). SE: clustered by game for the band means."""
import numpy as np, pandas as pd
d = pd.read_csv("/home/claude/imprev/work/E2/boost_bands_rows_unfiltered.csv")
def dec(o): return 1+o/100 if o > 0 else 1+100/-o
d["dec"] = d.price.map(dec)
def cl(x, g):
    t = pd.DataFrame({"x": x, "g": g}); m = t.x.mean(); s = t.groupby("g").x.apply(lambda v: (v-m).sum()); G = len(s)
    return m, np.sqrt((s**2).sum()*G/(G-1))/len(t)
bands = [("h2h", -10000, -300), ("h2h", -300, -150), ("h2h", -150, 100), ("h2h", 100, 200), ("h2h", 200, 400), ("h2h", 400, 10000), ("spreads", -150, 100), ("totals", -150, 100)]
fb = {}
print("market band              n    boost25        boost50        free-bet conv")
for mkt, lo, hi in bands:
    x = d[(d.mkt == mkt) & (d.price > lo) & (d.price <= hi)]
    b25 = cl((x.p*(x.dec-1)*1.25 - (1-x.p)).values, x.game.values); b50 = cl((x.p*(x.dec-1)*1.5 - (1-x.p)).values, x.game.values)
    f = cl((x.p*(x.dec-1)).values, x.game.values); fb[(mkt, lo, hi)] = f[0]
    print(f"{mkt:7s} ({lo:+6d},{hi:+6d}] {len(x):5d}  {b25[0]:+.3f}±{b25[1]:.3f}  {b50[0]:+.3f}±{b50[1]:.3f}  {f[0]:.3f}±{f[1]:.3f}")
FB = max(fb.values())
print(f"\nNo-sweat bet refunded as a free bet worth {FB:.3f} per $1 (best band):")
for mkt, lo, hi in bands:
    x = d[(d.mkt == mkt) & (d.price > lo) & (d.price <= hi)]
    v = cl(((x.p*x.dec - 1) + (1-x.p)*FB).values, x.game.values)
    print(f"  {mkt:7s} ({lo:+6d},{hi:+6d}] EV per $1 staked {v[0]:+.3f} ± {v[1]:.3f}")
s = d[d.mkt == "spreads"]; p, D = s.p.median(), s.dec.median()
print(f"\nParlay-only profit boost, legs like a median spread leg (fair p {p:.3f}, price {D:.3f} decimal):")
for b in (0.2, 0.25, 0.33, 0.5, 1.0):
    print(f"  boost {int(b*100):3d}%: " + "  ".join(f"{n} legs {p**n*(D**n-1)*(1+b) - (1-p**n):+.3f}" for n in range(1, 6)))
