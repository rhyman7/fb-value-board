"""Reviewer D: check Prop Ladder NFL voids against nflverse snap counts (any snap = played).
Usage: python pl_nfl_voids.py <prop-ladder repo> <ext dir> [log name]"""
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
    s = sum(float(r.get(k) or 0) for k in ("offense_snaps", "defense_snaps", "st_snaps"))
    snaps[(r["game_id"], r["team"])][norm(r["player"])] = s
log = json.load(open(os.path.join(REPO, "data", LOGNAME)))
c = collections.Counter(); ex = []
for row in log.values():
    if row["sport"] != "NFL" or row["status"] != "void" or "longest" in row["stat"]:
        continue
    day = datetime.fromisoformat(row["start"].replace("Z", "+00:00")).astimezone(ET).date().isoformat()
    t = T.get(row.get("team"), row.get("team")); gid = sched.get((day, t))
    if gid not in loaded:
        c["no_snaps_yet"] += 1; continue
    nn = norm(row["player"]); s = snaps[(gid, t)].get(nn)
    if s is None:
        c["not_in_snaps(sat)"] += 1
    elif s > 0:
        c["PLAYED_but_void"] += 1; ex.append((row["player"], day, row["stat"], row["line"], row["side"], row["book"], s))
    else:
        c["zero_snaps"] += 1
print(dict(c))
for e in sorted(set(ex))[:30]:
    print(e)
