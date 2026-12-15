"""E2 check 1c: the same underdog check on college moneylines (out-of-sample sport for check 1b).
Reads fb-value-board/data/market/history/cfb/<season>/close_*.csv and data/cfb/cache/games_<season>.csv.
Match: same kickoff minute (UTC) and the Odds API home name starting with CFBD's home name. Last close
snapshot per game. Pinnacle power no-vig; DK/FD realized ROI with 0/25/50% profit boost. SE clustered by game."""
import os, glob, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude")
H = R + "/fb-value-board/data/market/history/cfb/"
def imp(o): return 100/(o+100) if o > 0 else -o/(-o+100)
def dec(o): return 1+o/100 if o > 0 else 1+100/-o
def power(a, b):
    pa, pb = imp(a), imp(b); lo, hi = 0.5, 3.0
    for _ in range(50):
        k = (lo+hi)/2
        if pa**k + pb**k > 1: lo = k
        else: hi = k
    return pa**k
rows = []
for season in range(2020, 2026):
    gf = R + f"/fb-value-board/data/cfb/cache/games_{season}.csv"
    if not os.path.exists(gf): continue
    g = pd.read_csv(gf); g = g[g.home_score.notna()]
    g["ko"] = pd.to_datetime(g.kickoff, utc=True).dt.floor("min")
    byko = {k: v for k, v in g.groupby("ko")}
    files = sorted(glob.glob(H + f"{season}/close_*.csv"))
    if not files: continue
    d = pd.concat([pd.read_csv(f).assign(snap=f) for f in files])
    d = d[(d.market == "h2h") & (pd.to_datetime(d.snapshot, utc=True) < pd.to_datetime(d.commence, utc=True))]
    d = d.sort_values("snap").drop_duplicates(["event_id", "book", "side"], keep="last")
    for eid, e in d.groupby("event_id"):
        pin = e[e.book == "pinnacle"]
        if len(pin) != 2: continue
        ko = pd.to_datetime(e.commence.iloc[0], utc=True).floor("min"); hn = e.home_name.iloc[0]
        c = byko.get(ko)
        if c is None: continue
        c = c[[hn.startswith(str(t) + " ") for t in c.home_team]]
        if len(c) != 1: continue
        r = c.iloc[0]
        if r.home_score == r.away_score: continue
        ph = power(pin[pin.side == "home"].price.iloc[0], pin[pin.side == "away"].price.iloc[0])
        for side, p in (("home", ph), ("away", 1-ph)):
            won = float((r.home_score > r.away_score) == (side == "home"))
            for bk in ("draftkings", "fanduel"):
                b = e[(e.book == bk) & (e.side == side)]
                if len(b): rows.append(dict(season=season, game=eid, side=side, book=bk, price=b.price.iloc[0], p=p, out=won))
df = pd.DataFrame(rows)
q = df.p / df.price.map(imp); df = df[(q >= 0.8) & (q <= 1.15)]
df["dec"] = df.price.map(dec)
def cl(x, gg):
    t = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(gg)}); m = t.x.mean(); s = t.groupby("g").x.apply(lambda v: (v-m).sum()); G = len(s)
    return m, np.sqrt((s**2).sum()*G/(G-1))/len(t)
one = df.sort_values("book").drop_duplicates(["game", "side"])
print(f"CFB closes {sorted(df.season.unique())}: {df.game.nunique():,} games, {len(df):,} DK/FD prices")
for lo, hi in [(-100000, -300), (-300, -150), (-150, 100), (100, 200), (200, 400), (400, 100000)]:
    o = one[(one.price > lo) & (one.price <= hi)]; x = df[(df.price > lo) & (df.price <= hi)]
    if len(o) < 50: continue
    m, se = cl(o.out - o.p, o.game)
    line = f"({lo:+},{hi:+}] sides={len(o):5d} fair {o.p.mean():.3f} won {o.out.mean():.3f} won-fair {m:+.3f} ± {se:.3f} |"
    for b in (0, 0.25, 0.5):
        pay = np.where(x.out == 1, (x.dec-1)*(1+b), -1.0); fe = (x.p*(x.dec-1)*(1+b) - (1-x.p)).mean()
        mm, ss = cl(pay, x.game); line += f" b{int(b*100):02d} fair {fe:+.3f} real {mm:+.3f}±{ss:.3f}"
    print(line)
dog = one[one.price > 200]
for s, o in dog.groupby("season"):
    m, se = cl(o.out - o.p, o.game); print(f"  +200 and longer, {s}: n={len(o)} won-fair {m:+.3f} ± {se:.3f}")
