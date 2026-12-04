"""Part 14: how many scheduled games reached the archive (board frozen before tip), had prop lines and
picks. hoopR schedules vs bb-value-board docs/archive and docs/players logs."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import pandas as pd, json, glob
R=REPOS+"/bb-value-board"; H=WORK+"/C-basketball/hoopr"
for lg_, sch in [("nba","nba_nba_schedule_2027.parquet"),("cbb","mbb_mbb_schedule_2027.parquet")]:
    s=pd.read_parquet(f"{H}/{sch}")
    s["d"]=s.game_date.astype(str)
    s=s[(s.d>="2026-11-17")&(s.d<="2026-12-03")]
    arch=set()
    for f in glob.glob(f"{R}/docs/archive/{lg_}/2026-*.json"):
        arch|=set(json.load(open(f))["games"].keys())
    s["in_arch"]=s.game_id.astype(str).isin(arch)
    if lg_=="cbb":
        # board covers D-I vs D-I only? count games where both teams D-I (have ids in team box)
        pass
    t=s.groupby("d").agg(sched=("game_id","size"),archived=("in_arch","sum"))
    print(lg_, "total scheduled", len(s), "archived", int(s.in_arch.sum()))
    print(t.T.to_string())
    if lg_=="nba":
        miss=s[~s.in_arch][["d","game_id","away_abbreviation","home_abbreviation","game_date_time"]]
        print(miss.to_string())

# how stale the archived "last build before tip" snapshot is
for lg_ in ["nba", "cbb"]:
    rows = [g for f in glob.glob(f"{R}/docs/archive/{lg_}/2026-*.json") for g in json.load(open(f))["games"].values()]
    a = pd.DataFrame(rows); h = (pd.to_datetime(a.tip, utc=True) - pd.to_datetime(a.frozenAt, utc=True)).dt.total_seconds() / 3600
    print(lg_, len(a), "hours frozen before tip: median %.1f, >3h %d (%.0f%%), >6h %d, >12h %d" % (h.median(), (h > 3).sum(), (h > 3).mean() * 100, (h > 6).sum(), (h > 12).sum()))

# pre-tip loop rows per night (docs/lines/nba_pretip.csv)
p = pd.read_csv(f"{R}/docs/lines/nba_pretip.csv")
p["d"] = pd.to_datetime(p.fetched_at, utc=True).dt.tz_convert("America/New_York").dt.date.astype(str)
print(p.groupby("d").agg(rows=("game_id", "size"), games=("game_id", "nunique")).T.to_string())
