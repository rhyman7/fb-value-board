"""C8: College availability coverage. Share of board games (forecast log, weeks 10-14) where a team has an official
conference report that week (conf_log) vs Covers only; and when Covers changes reach us (covers_log `seen`, ET weekday/hour)
and how old Covers' own `updated` date is when a change is first seen."""
import os, json, subprocess, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude") + "/fb-value-board/"
W = os.environ.get("REVIEW_WORK", "/home/claude/imprev/work") + "/C/"
c = pd.read_csv(R + "data/cfb/availability/2026/conf_log.csv")
g6 = pd.read_csv(W + "c6_gameday.csv")  # has team names; abbr map rebuilt cheaply from C6's mapping is not saved, so use teams per date
f = pd.read_csv(R + "data/forecast_log/cfb_2026.csv").sort_values("at").drop_duplicates("game_id", keep="last")
f = f[(f.week >= 10) & (f.week <= 14)]
def git(*a): return subprocess.run(["git", "-C", R, *a], capture_output=True, text=True).stdout
abbr = {}
for h in git("log", "origin/main", "--format=%H", "--", "docs/cfb/availability.json").split()[::6][:80]:
    try: t = json.loads(git("show", f"{h}:docs/cfb/availability.json")).get("teams", {})
    except Exception: continue
    for s, v in t.items(): abbr.setdefault(s, v.get("abbr"))
c["abbr"] = c.team.map(abbr)
f["d"] = pd.to_datetime(f.kickoff, utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
rep = set(zip(c.abbr, c.game_date))
f["home_rep"] = [(h, d) in rep for h, d in zip(f.home, f.d)]; f["away_rep"] = [(a, d) in rep for a, d in zip(f.away, f.d)]
print(f"college board games weeks 10-14: {len(f)}; both teams with an official report: {(f.home_rep & f.away_rep).mean():.2f}; one: {(f.home_rep ^ f.away_rep).mean():.2f}; neither (Covers only): {(~f.home_rep & ~f.away_rep).mean():.2f}")
cv = pd.read_csv(R + "data/cfb/availability/2026/covers_log.csv")
cv["seen"] = pd.to_datetime(cv.seen, utc=True).dt.tz_convert("America/New_York")
cv["age_days"] = (cv.seen.dt.tz_localize(None).dt.normalize() - pd.to_datetime(cv.updated, errors="coerce")).dt.days
nw = cv[cv.change != "removed"] if "removed" in set(cv.change) else cv
print("Covers change rows:", len(cv), cv.change.value_counts().to_dict())
print("Covers changes first seen by ET weekday:", nw.seen.dt.day_name().str[:3].value_counts().to_dict())
print("Saturday changes by ET hour:", nw[nw.seen.dt.dayofweek == 5].seen.dt.hour.value_counts().sort_index().to_dict())
print("age of Covers' 'updated' date when first seen (days):", nw.age_days.describe().round(1).to_dict())
