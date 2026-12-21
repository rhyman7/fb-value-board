"""Share of NFL and college games with a closing prop snapshot, by week, before vs after Dec 3, 2026.
NFL: prop_log.csv snapshot=='close' (minutes before kickoff from commence); games = events with a flag snapshot.
College: cfb_prop_log.csv 'snapshot' (time the books' prices were taken) per game; last snapshot minutes before kickoff."""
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

import os, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7")); D = R + "/fb-value-board/data/props/"
pl = pd.read_csv(_prop_log(D + "prop_log.csv"), low_memory=False, usecols=["snapshot", "week", "game_id", "event_id", "commence", "time"])
ko = pl.dropna(subset=["commence"]).groupby("game_id").commence.first()
ko = pd.to_datetime(ko, utc=True)
games = pl[pl.snapshot == "flag"].groupby("game_id").week.first().to_frame()
games["ko"] = games.index.map(ko)
c = pl[pl.snapshot == "close"].copy(); c["t"] = pd.to_datetime(c.time).dt.tz_localize("UTC")
last = c.groupby("game_id").t.max(); games["close_t"] = games.index.map(last)
games["min_before"] = (games.ko - games.close_t).dt.total_seconds()/60
games["has_close"] = games.close_t.notna(); games["close_5_30"] = games.min_before.between(5, 30)
games["played"] = games.ko < pd.Timestamp("2026-12-07 23:30", tz="UTC")
g = games[games.played]
print("NFL by week:"); print(g.groupby("week").agg(games=("has_close", "size"), with_close=("has_close", "sum"), close_5_30=("close_5_30", "sum"), med_min=("min_before", "median")).to_string())
for lab, s in [("kickoff before Dec 3", g[g.ko < pd.Timestamp("2026-12-03", tz="UTC")]), ("kickoff Dec 3+", g[g.ko >= pd.Timestamp("2026-12-03", tz="UTC")])]:
    print(f"  {lab}: {s.has_close.sum()}/{len(s)} with a close ({s.has_close.mean():.0%}); 5-30 min before: {s.close_5_30.sum()}/{len(s)}")
print("  Dec 3+ games without a close:", list(g[(g.ko >= pd.Timestamp('2026-12-03', tz='UTC')) & ~g.has_close].index))
cf = pd.read_csv(D + "cfb_prop_log.csv", low_memory=False, usecols=["snapshot", "week", "game_id", "commence"])
cf["ko"] = pd.to_datetime(cf.commence, utc=True); cf["t"] = pd.to_datetime(cf.snapshot, utc=True)
x = cf.groupby("game_id").agg(week=("week", "first"), ko=("ko", "first"), last=("t", "max"), n_snap=("t", "nunique"))
x["min_before"] = (x.ko - x["last"]).dt.total_seconds()/60
x["close5h"] = x.min_before.between(0, 300); x["close1h"] = x.min_before.between(0, 60)
print("\nCollege by week (a 'close' = a snapshot in the last 5 hours, the status page's rule):")
print(x.groupby("week").agg(games=("ko", "size"), close_5h=("close5h", "sum"), close_1h=("close1h", "sum"), med_min=("min_before", "median"), snaps=("n_snap", "median")).to_string())
for lab, s in [("before Dec 3", x[x.ko < pd.Timestamp("2026-12-03", tz="UTC")]), ("Dec 3+", x[x.ko >= pd.Timestamp("2026-12-03", tz="UTC")])]:
    print(f"  {lab}: {s.close5h.sum()}/{len(s)} within 5 h ({s.close5h.mean():.0%}); within 1 h {s.close1h.sum()}")
