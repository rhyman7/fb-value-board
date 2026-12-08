"""Part 14 (Dec 7 rerun): did each game reach the board, with a line and (NBA) prop lines and picks, before vs after
the Dec 4 schedule fixes (C4 pre-tip freeze, C5 tip-time builds; merged Dec 4 ~07:45 UTC)? And Past-nights snapshot age.
Schedule: hoopR 2026-27 schedules (NBA; college: games where both teams are in hoopR's D-I team box for the season).
Board: bb-value-board docs/archive/<lg>/<date>.json (Past nights: the last snapshot before tip), docs/players/nba_log.csv
(projections with the logged consensus prop lines), docs/lines/nba_prop_picks.csv, docs/nba/props_coverage.json.
Dates are the archive's (ET) dates; hoopR game_date is used for the schedule (ET date of tip for nearly all games).
"""
import os, json, glob
import numpy as np, pandas as pd
REPOS = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7"))
WORK = os.environ.get("REVIEW_WORK", os.path.expanduser("~/review/work"))
R = REPOS + "/bb-value-board"; H = WORK + "/C/hoopr"
pd.set_option("display.width", 250)


def arch(lg):
    rows = []
    for f in glob.glob(f"{R}/docs/archive/{lg}/2026-*.json"):
        rows += list(json.load(open(f))["games"].values())
    a = pd.DataFrame(rows); a["id"] = a.id.astype(str); return a


def sched(lg):
    if lg == "nba":
        s = pd.read_parquet(f"{H}/nba_nba_schedule_2027.parquet")
    else:
        s = pd.read_parquet(f"{H}/mbb_mbb_schedule_2027.parquet")
        tb = pd.read_parquet(f"{H}/mbb_team_box_2027.parquet")
        d1 = set(tb.team_id.astype(str))
        s = s[s.home_id.astype(str).isin(d1) & s.away_id.astype(str).isin(d1)]
    s["tipdt"] = pd.to_datetime(s.date if "date" in s else s.game_date_time, utc=True, errors="coerce")
    s["d"] = s.tipdt.dt.tz_convert("America/New_York").dt.date.astype(str)
    s["id"] = s.game_id.astype(str)
    return s[(s.d >= "2026-11-17") & (s.d <= "2026-12-07")]


for lg in ["nba", "cbb"]:
    s = sched(lg); a = arch(lg)
    s["arch"] = s.id.isin(set(a.id))
    s["line"] = s.id.isin(set(a[a.mkt_spread.notna()].id))
    if lg == "nba":
        L = pd.read_csv(f"{R}/docs/players/nba_log.csv", dtype={"game_id": str})
        withprops = set(L[L[["line_points", "line_rebounds", "line_assists", "line_threes"]].notna().any(axis=1)].game_id)
        pk = pd.read_csv(f"{R}/docs/lines/nba_prop_picks.csv", dtype={"game_id": str})
        s["props"] = s.id.isin(withprops); s["picks"] = s.id.isin(set(pk.game_id))
    s["era"] = np.where(s.d < "2026-12-04", "A: Nov 17-Dec 3", "B: Dec 4-7")
    cols = ["arch", "line"] + (["props", "picks"] if lg == "nba" else [])
    t = s.groupby("d")[cols].sum().astype(int); t.insert(0, "sched", s.groupby("d").size())
    print(f"\n===== {lg.upper()} by date\n" + t.T.to_string())
    e = s.groupby("era")[cols].agg(["sum"]); e.columns = cols; e.insert(0, "sched", s.groupby("era").size())
    for c in cols: e[c + "%"] = (e[c] / e.sched * 100).round(1)
    print(e.to_string())
    miss = s[~s.arch]
    if lg == "nba" and len(miss): print("NBA games missing from Past nights:\n" + miss[["d", "id", "away_abbreviation", "home_abbreviation", "tipdt"]].to_string(index=False))
    if lg == "cbb":
        m = miss.copy(); m["hourET"] = m.tipdt.dt.tz_convert("America/New_York").dt.hour
        print("college games missing, by era and ET tip hour:\n" + m.groupby(["era", "hourET"]).size().unstack(0).fillna(0).astype(int).T.to_string())
    # snapshot age
    a["tipdt"] = pd.to_datetime(a.tip, utc=True); a["fz"] = pd.to_datetime(a.frozenAt, utc=True, format="mixed")
    a["age_h"] = (a.tipdt - a.fz).dt.total_seconds() / 3600
    a["era"] = np.where(a.date < "2026-12-04", "A: Nov 17-Dec 3", "B: Dec 4-7")
    if "frozenBy" not in a: a["frozenBy"] = np.nan
    print("snapshot age (tip - frozenAt, hours):")
    print(a.groupby("era").age_h.describe(percentiles=[.5, .9]).round(2).to_string())
    print(a.groupby("era").apply(lambda x: pd.Series({"<=0.75h": (x.age_h <= 0.75).mean(), ">3h": (x.age_h > 3).mean(), ">6h": (x.age_h > 6).mean(), "negative": (x.age_h < 0).sum()})).round(3).to_string())
    print("frozenBy (Dec 4-7):", a[a.era.str.startswith("B")].frozenBy.value_counts(dropna=False).to_dict())

pc = json.load(open(f"{R}/docs/nba/props_coverage.json"))
print("\nprops_coverage.json keys:", list(pc)[:10])
print(json.dumps(pc)[:1500])
