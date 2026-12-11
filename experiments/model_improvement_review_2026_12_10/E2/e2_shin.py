"""E2 check 1d: does Shin's method (Shin 1993; Strumbelj 2014 IJF) remove the underdog gap that the power
method leaves? Needs Pinnacle's two prices, so it re-reads the NFL and CFB close files (as e2_boost_bands /
e2_dog_calib_cfb). No fitting: Shin's z is solved per game from the two prices. One row per game side."""
import os, glob, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude"); DL = os.environ.get("E2_DL", "/home/claude/imprev/work/E2/dl")
def imp(o): return 100/(o+100) if o > 0 else -o/(-o+100)
def power(pa, pb):
    lo, hi = 0.5, 3.0
    for _ in range(50):
        k = (lo+hi)/2
        if pa**k + pb**k > 1: lo = k
        else: hi = k
    return pa**k
def shin(pa, pb):
    B = pa + pb; lo, hi = 0.0, 0.4
    f = lambda z: sum((np.sqrt(z*z + 4*(1-z)*q*q/B) - z) / (2*(1-z)) for q in (pa, pb)) - 1
    for _ in range(60):
        z = (lo+hi)/2
        if f(z) > 0: lo = z
        else: hi = z
    return (np.sqrt(z*z + 4*(1-z)*pa*pa/B) - z) / (2*(1-z))
NICK = {"Cardinals":"ARI","Falcons":"ATL","Ravens":"BAL","Bills":"BUF","Panthers":"CAR","Bears":"CHI","Bengals":"CIN","Browns":"CLE","Cowboys":"DAL","Broncos":"DEN","Lions":"DET","Packers":"GB","Texans":"HOU","Colts":"IND","Jaguars":"JAX","Chiefs":"KC","Raiders":"LV","Chargers":"LAC","Rams":"LA","Dolphins":"MIA","Vikings":"MIN","Patriots":"NE","Saints":"NO","Giants":"NYG","Jets":"NYJ","Eagles":"PHI","Steelers":"PIT","49ers":"SF","Seahawks":"SEA","Buccaneers":"TB","Titans":"TEN","Commanders":"WAS","Team":"WAS"}
rows = []
g = pd.read_csv(DL + "/games.csv"); g = g[g.season.between(2020, 2025) & g.home_score.notna()]
res = {(r.home_team, pd.Timestamp(r.gameday)): r for r in g.itertuples()}
for lg in ("nfl", "cfb"):
    for season in range(2020, 2026):
        files = sorted(glob.glob(R + f"/fb-value-board/data/market/history/{lg}/{season}/close_*.csv"))
        if not files: continue
        d = pd.concat([pd.read_csv(f).assign(snap=f) for f in files]); d = d[(d.market == "h2h") & (d.book == "pinnacle") & (pd.to_datetime(d.snapshot, utc=True) < pd.to_datetime(d.commence, utc=True))]
        d = d.sort_values("snap").drop_duplicates(["event_id", "side"], keep="last")
        if lg == "cfb":
            cg = pd.read_csv(R + f"/fb-value-board/data/cfb/cache/games_{season}.csv"); cg = cg[cg.home_score.notna()]
            cg["ko"] = pd.to_datetime(cg.kickoff, utc=True).dt.floor("min"); byko = {k: v for k, v in cg.groupby("ko")}
        for eid, e in d.groupby("event_id"):
            if len(e) != 2: continue
            hn = e.home_name.iloc[0]; ko = pd.to_datetime(e.commence.iloc[0], utc=True)
            if lg == "nfl":
                r = res.get((NICK.get(hn.split()[-1]), ko.tz_convert("US/Eastern").tz_localize(None).normalize()))
                if r is None: continue
                hs, as_ = r.home_score, r.away_score
            else:
                c = byko.get(ko.floor("min"))
                if c is None: continue
                c = c[[hn.startswith(str(t) + " ") for t in c.home_team]]
                if len(c) != 1: continue
                hs, as_ = c.home_score.iloc[0], c.away_score.iloc[0]
            if hs == as_: continue
            ph_, pa_ = imp(e[e.side == "home"].price.iloc[0]), imp(e[e.side == "away"].price.iloc[0])
            for side, a, b in (("home", ph_, pa_), ("away", pa_, ph_)):
                rows.append(dict(lg=lg, season=season, game=f"{lg}{eid}", pin=1/a*0+ (100/a-100 if a < .5 else -100*a/(1-a)),
                                 p_pow=power(a, b), p_shin=shin(a, b), won=float((hs > as_) == (side == "home"))))
df = pd.DataFrame(rows)
def cl(x, g):
    t = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(g)}); m = t.x.mean(); s = t.groupby("g").x.apply(lambda v: (v-m).sum()); G = len(s)
    return m, np.sqrt((s**2).sum()*G/(G-1))/len(t)
for lg, x0 in df.groupby("lg"):
    print(f"{lg}: {x0.game.nunique()} games")
    for lo, hi in [(0, .2), (.2, .33), (.33, .67), (.67, .8), (.8, 1)]:
        x = x0[(x0.p_pow > lo) & (x0.p_pow <= hi)]
        a = cl(x.won - x.p_pow, x.game); b = cl(x.won - x.p_shin, x.game)
        print(f"  power chance {lo:.2f}-{hi:.2f} n={len(x):4d} won-power {a[0]:+.3f}±{a[1]:.3f}  won-Shin {b[0]:+.3f}±{b[1]:.3f}")
    for nm in ("p_pow", "p_shin"):
        print(f"  Brier {nm}: {((x0.won - x0[nm])**2).mean():.5f}")
