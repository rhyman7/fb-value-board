"""Reviewer D: Prop Ladder NFL rows graded as 0 (player missing from ESPN box): did the player really play
(exact-name snap>0 in nflverse snap counts)? Usage: python pl_nfl_zeros.py <repo> <ext> [log]"""
import csv, json, sys, os, collections
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.dirname(__file__))
from pl_spotcheck_norm import norm
REPO, EXT = sys.argv[1], sys.argv[2]
LOGNAME = sys.argv[3] if len(sys.argv) > 3 else "plays_log.json"
ET = timezone(timedelta(hours=-5)); T = {"LAR": "LA", "WSH": "WAS"}
sched = {(g["gameday"], t): g["game_id"] for g in csv.DictReader(open(os.path.join(EXT, "games.csv"))) if g["season"] == "2026" for t in (g["home_team"], g["away_team"])}
snaps = collections.defaultdict(dict); loaded = set()
for r in csv.DictReader(open(os.path.join(EXT, "snap_counts_2026.csv"))):
    loaded.add(r["game_id"])
    snaps[(r["game_id"], r["team"])][norm(r["player"])] = sum(float(r.get(k) or 0) for k in ("offense_snaps", "defense_snaps", "st_snaps"))
stats = set()
for r in csv.DictReader(open(os.path.join(EXT, "nfl_week_2026.csv"))):
    stats.add((r["game_id"], r["team"], norm(r["player_display_name"])))
log = json.load(open(os.path.join(REPO, "data", LOGNAME)))
c = collections.Counter(); ex = collections.Counter(); usd = 0.0
for row in log.values():
    if row["sport"] != "NFL" or row["status"] != "graded" or row.get("actual") != 0.0:
        continue
    day = datetime.fromisoformat(row["start"].replace("Z", "+00:00")).astimezone(ET).date().isoformat()
    t = T.get(row.get("team"), row.get("team")); gid = sched.get((day, t)); nn = norm(row["player"])
    if (gid, t, nn) in stats:
        continue  # had some stat: ESPN path
    s = snaps[(gid, t)].get(nn)
    if s and s > 0:
        c["played_ok"] += 1
    else:
        c["NOT_PLAYED_graded0"] += 1; ex[(row["player"], t, day)] += 1
        usd += -(row.get("profit") or 0)
print(dict(c), "$ to undo (void instead):", round(usd, 2))
for k, v in ex.most_common(20):
    print(k, v)
