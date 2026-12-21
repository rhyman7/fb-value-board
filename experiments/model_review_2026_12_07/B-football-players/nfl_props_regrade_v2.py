"""Re-grade every NFL prop pricing row (prop_log flag) from the board caches with the documented rules
(PROPS.md, fix B1 Dec 4): void if inactive; active + no box line: void if the game's snap counts are in and he
has no snap of any kind; 'wait' if counts not in and <7 days; zero otherwise. Compare to prop_results.
Also classify active-no-stat player-games by offensive vs special-teams-only snaps, and check
prop_results CLV fields (close_fair/clv_fair) against the log's close snapshot."""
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

import os, json, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7")); B = R + "/fb-value-board/data/"
pl = pd.read_csv(_prop_log(B + "props/prop_log.csv"), low_memory=False, dtype={"player_id": str}); pr = pd.read_csv(B + "props/prop_results.csv")
pg = pd.read_csv(B + "cache/player_games_2026.csv", dtype={"player_id": str}); av = pd.read_csv(B + "cache/player_avail_2026.csv", dtype={"player_id": str})
sn = pd.read_csv(B + "cache/snaps_2026.csv", dtype={"player_id": str}); bio = pd.read_csv(B + "cache/bio.csv", dtype={"player_id": str})
cols = {"rec_yds": ["rec_yds"], "receptions": ["receptions"], "rush_yds": ["rush_yds", "kneel_yds"], "carries": ["carries", "kneels"], "pass_yds": ["pass_yds"],
        "pass_att": ["pass_att"], "completions": ["completions"], "pass_td": ["pass_td"], "ints": ["ints"], "anytime_td": ["rec_td", "rush_td"]}
f = pl[pl.snapshot == "flag"].merge(pr, on="row_id", how="left")
box = pg.set_index(["game_id", "player_id"])
a1 = av[av.active == 1]; active = set(zip(a1.season, a1.week, a1.team, a1.player_id))
pairs = set(zip(sn.game_id, sn.player_id)); sgames = set(sn.game_id); ids = set(bio.loc[bio.pfr_id.notna(), "player_id"])
offs = sn.set_index(["game_id", "player_id"]).offense_snaps.to_dict()
now = pd.Timestamp("2026-12-07 23:12", tz="UTC"); finished = set(pg.game_id)
out = []
for r in f.itertuples():
    key = (r.game_id, r.player_id); inbox = key in box.index; act = (int(r.season), int(r.week), r.team, r.player_id) in active
    cls = ""
    if r.game_id not in finished: exp = None; cls = "game not in box scores"
    elif not inbox and not act: exp = "void"; cls = "inactive"
    else:
        if not inbox:
            if key in pairs: cls = "active, no stats, ST-only snaps" if (offs.get(key) or 0) == 0 else "active, no stats, offensive snaps"
            elif r.player_id not in ids: cls = "active, no stats, no pfr id (unmatchable)"
            elif r.game_id in sgames: cls = "active, no stats, no snap"
            else: cls = "active, no stats, snap counts not in"
        if cls == "active, no stats, no snap": exp = "void"
        elif cls == "active, no stats, snap counts not in":
            ko = pd.to_datetime(r.commence, utc=True, errors="coerce")
            exp = None if (pd.isna(ko) or now - ko < pd.Timedelta(days=7)) else "zero"
        else: exp = "graded"
        if exp in ("graded", "zero"):
            y = float(box.loc[[key], [c for c in cols[r.stat] if c in box.columns]].sum(axis=1).sum()) if inbox else 0.0
            exp = "push" if y == r.line else ("win" if ((y > r.line) if r.side == "over" else (y < r.line)) else "loss")
    out.append((r.row_id, r.week, r.game_id, r.player, r.stat, r.side, r.result, exp, cls, r.market))
o = pd.DataFrame(out, columns=["row_id", "week", "game_id", "player", "stat", "side", "sys", "mine", "cls", "market"])
o["sys"] = o.sys.fillna("(none)"); o["mine"] = o.mine.fillna("(wait)")
print("rows", len(o)); print(pd.crosstab(o.sys, o.mine))
mm = o[(o.sys != o.mine) & ~((o.sys == "(none)") & (o.mine == "(wait)"))]
print("\nmismatches:", len(mm)); print(mm.groupby(["cls", "sys", "mine"]).size().to_string())
print(mm.drop_duplicates(["game_id", "player"])[["week", "game_id", "player", "cls", "sys", "mine"]].head(20).to_string(index=False))
pgm = o[o.cls != ""].drop_duplicates(["game_id", "player"])
print("\nactive/no-stat or inactive player-games by class:", pgm.cls.value_counts().to_dict())
print("rows by class and system result:"); print(pd.crosstab(o[o.cls.str.startswith("active")].cls, o[o.cls.str.startswith("active")].sys))
print("\nungraded rows by week:", o[o.sys == "(none)"].groupby("week").size().to_dict(), "| their class:", o[o.sys == "(none)"].cls.value_counts().to_dict())
# ---- CLV fields in prop_results
r = pr[pr.close_fair.notna()]
print(f"\nprop_results rows with close_fair: {len(r)} of {len(pr)}; clv_fair filled {pr.clv_fair.notna().sum()}; clv_ev filled {pr.clv_ev.notna().sum()}")
k = ["event_id", "player_id", "market", "line", "side"]
fl = pl[pl.snapshot == "flag"][["row_id"]+k+["fair", "price"]]
cl = pl[pl.snapshot == "close"].sort_values("time").drop_duplicates(k, keep="last")[k+["fair"]].rename(columns={"fair": "fair_close_log"})
j = fl.merge(pr, on="row_id").merge(cl, on=k)
j = j[j.close_fair.notna() & (j.clv_note == "same line")]
d = (j.close_fair - j.fair_close_log).abs()
print(f"same-line rows: recorded close_fair vs log close 'fair': n={len(j)}, mean |diff| {d.mean():.5f}, >0.005: {(d>0.005).sum()}")
dd = (j.clv_fair - (j.close_fair - j.fair)).abs(); print(f"clv_fair == close_fair - fair at pricing? mean |diff| {dd.mean():.5f}, >0.001: {(dd>0.001).sum()}")
dec = j.price.map(lambda q: 1+q/100 if q > 0 else 1+100/-q); de = (j.clv_ev - (j.close_fair*dec - 1)).abs()
print(f"clv_ev == close_fair*decimal - 1? mean |diff| {de.mean():.5f}, >0.002: {(de>0.002).sum()}")
o.to_csv(os.environ.get("REVIEW_WORK", os.path.expanduser("~/review/work")) + "/B/nfl_regrade_rows.csv", index=False)
