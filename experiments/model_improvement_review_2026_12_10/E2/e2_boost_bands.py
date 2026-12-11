"""E2 check 1: where a profit boost is worth most, on our stored NFL closing prices.
Reads fb-value-board/data/market/history/nfl/<season>/close_*.csv (Pinnacle, DraftKings, FanDuel
closes, 2020-2025) and nflverse games.csv (public, downloaded to $E2_DL) for results. Read-only.
For each DK/FD closing price with a Pinnacle quote on the same market and line in the same snapshot:
 fair p = Pinnacle no-vig (power method, push-free); EV(b) = p*(dec-1)*(1+b) - (1-p) per $1 (b = boost).
 Also realized ROI with the boost from results (pushes refunded), SE clustered by game.
Bands by the book's American price. Markets: h2h, spreads, totals."""
import os, glob, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude")
DL = os.environ.get("E2_DL", "/home/claude/imprev/work/E2/dl")
H = R + "/fb-value-board/data/market/history/nfl/"
NICK = {"Cardinals":"ARI","Falcons":"ATL","Ravens":"BAL","Bills":"BUF","Panthers":"CAR","Bears":"CHI","Bengals":"CIN",
 "Browns":"CLE","Cowboys":"DAL","Broncos":"DEN","Lions":"DET","Packers":"GB","Texans":"HOU","Colts":"IND","Jaguars":"JAX",
 "Chiefs":"KC","Raiders":"LV","Chargers":"LAC","Rams":"LA","Dolphins":"MIA","Vikings":"MIN","Patriots":"NE","Saints":"NO",
 "Giants":"NYG","Jets":"NYJ","Eagles":"PHI","Steelers":"PIT","49ers":"SF","Seahawks":"SEA","Buccaneers":"TB","Titans":"TEN",
 "Commanders":"WAS","Team":"WAS"}
def ab(n): return NICK.get(n.split()[-1])
def imp(o): return 100/(o+100) if o > 0 else -o/(-o+100)
def dec(o): return 1+o/100 if o > 0 else 1+100/-o
def power(a, b):
    pa, pb = imp(a), imp(b); lo, hi = 0.5, 3.0
    for _ in range(50):
        k = (lo+hi)/2
        if pa**k + pb**k > 1: lo = k
        else: hi = k
    return pa**k

g = pd.read_csv(DL + "/games.csv")
g = g[g.season.between(2020, 2025) & g.home_score.notna()]
g["date"] = pd.to_datetime(g.gameday)
res = {(r.home_team, r.date): r for r in g.itertuples()}

rows = []
for season in range(2020, 2026):
    for f in sorted(glob.glob(H + f"{season}/close_*.csv")):
        d = pd.read_csv(f)
        d = d[pd.to_datetime(d.snapshot, utc=True) < pd.to_datetime(d.commence, utc=True)]  # pre-kickoff only (later clusters' files carry live odds)
        for (eid, mkt), e in d.groupby(["event_id", "market"]):
            pin = e[e.book == "pinnacle"]
            if len(pin) < 2: continue
            home = ab(e.home_name.iloc[0]); ko = pd.to_datetime(e.commence.iloc[0]).tz_convert("US/Eastern").tz_localize(None).normalize()
            r = res.get((home, ko))
            if r is None: continue
            for bk in ("draftkings", "fanduel"):
                b = e[e.book == bk]
                for s in b.itertuples():
                    other = "home" if s.side == "away" else "away" if s.side == "home" else ("under" if s.side == "over" else "over")
                    pl = pin[pin.side == s.side]; po = pin[pin.side == other]
                    if not len(pl) or not len(po): continue
                    if mkt != "h2h" and not np.isclose(pl.line.iloc[0], s.line): continue
                    p = power(pl.price.iloc[0], po.price.iloc[0])
                    # outcome
                    hm, aw = r.home_score, r.away_score
                    if mkt == "h2h":
                        if hm == aw: out = 0.5
                        else: out = float((hm > aw) == (s.side == "home"))
                    elif mkt == "spreads":
                        m = (hm - aw) if s.side == "home" else (aw - hm)
                        out = 0.5 if m + s.line == 0 else float(m + s.line > 0)
                    else:
                        t = hm + aw
                        out = 0.5 if t == s.line else float((t > s.line) == (s.side == "over"))
                    rows.append(dict(season=season, snap=f, game=f"{home}{ko.date()}", mkt=mkt, book=bk, side=s.side, price=s.price, p=p, out=out))
df = pd.DataFrame(rows).sort_values("snap").drop_duplicates(["game", "mkt", "book", "side"], keep="last")
df.to_csv(os.environ.get("E2_OUT", "/home/claude/imprev/work/E2") + "/boost_bands_rows_unfiltered.csv", index=False)
q = df.p / df.price.map(imp); bad = (q < 0.8) | (q > 1.15)
print("dropped (fair/implied outside 0.80-1.15, stale/mismatch):", int(bad.sum()))
print("(not dropped; reported only)")
df["dec"] = df.price.map(dec)
def cl(x, gg):
    d = pd.DataFrame({"x": x.values, "g": gg.values}); m = d.x.mean(); s = d.groupby("g").x.apply(lambda v: (v-m).sum()); G = len(s)
    return m, np.sqrt((s**2).sum()*G/(G-1))/len(d)
bands = [(-10000, -300), (-300, -150), (-150, 100), (100, 200), (200, 400), (400, 10000)]
print(f"NFL closes 2020-2025, DK+FD prices with a Pinnacle quote at the same line: {len(df):,} prices, {df.game.nunique():,} games")
for mkt in ("h2h", "spreads", "totals"):
    for lo, hi in bands:
        x = df[(df.mkt == mkt) & (df.price > lo) & (df.price <= hi)]
        if len(x) < 100: continue
        line = f"{mkt:7s} ({lo:+},{hi:+}] n={len(x):5d} fairEV"
        for b in (0, 0.25, 0.5):
            ev = x.p*(x.dec-1)*(1+b) - (1-x.p)
            line += f" b{int(b*100):02d} {ev.mean():+.3f}"
        for b in (0, 0.25, 0.5):
            pay = np.where(x.out == 1, (x.dec-1)*(1+b), np.where(x.out == 0.5, 0.0, -1.0))
            m, se = cl(pd.Series(pay), x.game.reset_index(drop=True))
            line += f" | real b{int(b*100):02d} {m:+.3f}±{se:.3f}"
        print(line)
df.to_csv(os.environ.get("E2_OUT", "/home/claude/imprev/work/E2") + "/boost_bands_rows.csv", index=False)
