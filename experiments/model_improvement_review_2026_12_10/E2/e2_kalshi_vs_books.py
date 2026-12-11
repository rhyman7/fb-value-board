"""E2 check 2: where Kalshi (after the taker or maker fee) beats the better of DK/FD, by price band, 2026.
Reads fb-value-board/data/market/{nfl,cfb}_2026-*.csv. Last snapshot at least 20 minutes before kickoff per
game/market/side. Kalshi price is converted with Kalshi's fee 7% p(1-p) taker / 1.75% maker as in nflmodel/odds.py.
Compares, per side: EV per $1 vs Pinnacle power no-vig (same line) at Kalshi-net vs best DK/FD. No results needed.
SE clustered by game."""
import os, glob, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude")
M = R + "/fb-value-board/data/market/"
def imp(o): return 100/(o+100) if o > 0 else -o/(-o+100)
def dec(o): return 1+o/100 if o > 0 else 1+100/-o
def power(a, b):
    pa, pb = imp(a), imp(b); lo, hi = 0.5, 3.0
    for _ in range(50):
        k = (lo+hi)/2
        if pa**k + pb**k > 1: lo = k
        else: hi = k
    return pa**k
OTHER = {"home": "away", "away": "home", "over": "under", "under": "over"}
out = []
for lg in ("nfl", "cfb"):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(M + f"{lg}_2026-*.csv"))])
    d["snap"] = pd.to_datetime(d.snapshot, utc=True); d["ko"] = pd.to_datetime(d.commence, utc=True)
    d = d[d.snap <= d.ko - pd.Timedelta(minutes=20)]
    d = d.sort_values("snap").drop_duplicates(["event_id", "book", "market", "side", "line"] if False else ["event_id", "book", "market", "side"], keep="last")
    for (eid, mkt), e in d.groupby(["event_id", "market"]):
        pin = e[e.book == "pinnacle"]; k = e[e.book == "kalshi"]
        if len(pin) < 2 or len(k) < 1: continue
        for s in k.itertuples():
            pl = pin[pin.side == s.side]; po = pin[pin.side == OTHER[s.side]]
            if not len(pl) or not len(po): continue
            if mkt != "h2h" and not (np.isclose(pl.line.iloc[0], s.line)): continue
            p = power(pl.price.iloc[0], po.price.iloc[0])
            c = imp(s.price)
            if not (0.02 <= c <= 0.98): continue
            ev_t = p / (c + 0.07*c*(1-c)) - 1; ev_m = p / (c + 0.0175*c*(1-c)) - 1
            rb = e[e.book.isin(["draftkings", "fanduel"]) & (e.side == s.side)]
            if mkt != "h2h": rb = rb[np.isclose(rb.line, s.line)]
            ev_r = (p*rb.price.map(dec) - 1).max() if len(rb) else np.nan
            out.append(dict(lg=lg, game=eid, mkt=mkt, c=c, p=p, ev_t=ev_t, ev_m=ev_m, ev_r=ev_r))
df = pd.DataFrame(out).dropna(subset=["ev_r"])
def cl(x, g):
    t = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(g)}); m = t.x.mean(); s = t.groupby("g").x.apply(lambda v: (v-m).sum()); G = len(s)
    return m, (np.sqrt((s**2).sum()*G/(G-1))/len(t) if G > 1 else np.nan)
print(f"2026 sides with Kalshi, Pinnacle and DK/FD at the same line: {len(df):,} ({df.game.nunique():,} games)")
for mkt in ("h2h", "spreads", "totals"):
    for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1)]:
        x = df[(df.mkt == mkt) & (df.c > lo) & (df.c <= hi)]
        if len(x) < 30: continue
        a = cl(x.ev_t - x.ev_r, x.game); b = cl(x.ev_m - x.ev_r, x.game)
        print(f"{mkt:7s} Kalshi {int(lo*100):2d}-{int(hi*100):3d}c n={len(x):4d} EV: Kalshi taker {x.ev_t.mean():+.3f} maker {x.ev_m.mean():+.3f} best DK/FD {x.ev_r.mean():+.3f} | "
              f"taker-DK/FD {a[0]:+.3f}±{a[1]:.3f} (Kalshi better {np.mean(x.ev_t > x.ev_r):.0%}) maker-DK/FD {b[0]:+.3f}±{b[1]:.3f}")
