"""Reviewer D: spot-check Prop Ladder graded/void rows against independent box scores.
NFL: nflverse stats_player_week_2026 (+ schedules games.csv); NBA: hoopR player_box_2027.
Usage: python pl_spotcheck.py <prop-ladder repo> <ext dir> [log file name]
Read-only. Prints mismatch counts and $ impact (Prop Ladder's own $10 flat profit field).
"""
import csv, json, sys, os, re, unicodedata, collections
from datetime import datetime, timedelta, timezone
import pandas as pd

REPO, EXT = sys.argv[1], sys.argv[2]
LOGNAME = sys.argv[3] if len(sys.argv) > 3 else "plays_log.json"
ET = timezone(timedelta(hours=-5))
NFLTEAM = {"LAR": "LA", "WSH": "WAS"}


def norm(name):
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", " ", s.replace("-", " ").replace("'", ""))
    words = [w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv", "v")]
    lead = 0
    while lead < len(words) - 1 and len(words[lead]) == 1:
        lead += 1
    out = (["".join(words[:lead])] if lead > 1 else words[:lead]) + words[lead:]
    return " ".join(out)


def f(x):
    try:
        return float(x)
    except Exception:
        return 0.0


def nfl_stats(r):
    g = lambda k: f(r.get(k))
    py, ry, rcy = g("passing_yards"), g("rushing_yards"), g("receiving_yards")
    return {"passing_yards": py, "passing_touchdowns": g("passing_tds"), "passing_interceptions": g("passing_interceptions"),
            "passing_completions": g("completions"), "passing_attempts": g("attempts"),
            "rushing_yards": ry, "rushing_attempts": g("carries"), "receiving_yards": rcy,
            "receiving_receptions": g("receptions"), "rushing+receiving_yards": ry + rcy, "passing+rushing_yards": py + ry,
            "touchdowns": g("rushing_tds") + g("receiving_tds") + g("special_teams_tds") + g("def_tds") + g("fumble_recovery_tds"),
            "touchdowns_espn_style": g("rushing_tds") + g("receiving_tds") + g("special_teams_tds") + g("def_tds"),
            "defense_combinedTackles": g("def_tackles_solo") + g("def_tackle_assists"),
            "defense_soloTackles": g("def_tackles_solo"), "defense_sacks": g("def_sacks"),
            "defense_interceptions": g("def_interceptions"), "fieldGoals_made": g("fg_made"),
            "extraPoints_kicksMade": g("pat_made"), "kicking_totalPoints": 3 * g("fg_made") + g("pat_made")}


def nba_stats(r):
    g = lambda k: f(r.get(k))
    p, rb, a, s, b = g("points"), g("rebounds"), g("assists"), g("steals"), g("blocks")
    return {"points": p, "rebounds": rb, "assists": a, "steals": s, "blocks": b, "turnovers": g("turnovers"),
            "threePointersMade": g("three_point_field_goals_made"), "points+rebounds": p + rb, "points+assists": p + a,
            "rebounds+assists": rb + a, "points+rebounds+assists": p + rb + a, "blocks+steals": b + s}


# --- NFL reference
sched = {}
for g in csv.DictReader(open(os.path.join(EXT, "games.csv"))):
    if g["season"] == "2026":
        for t in (g["home_team"], g["away_team"]):
            sched[(g["gameday"], t)] = g["game_id"]
nfl = {}
nfl_by_game_last = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(EXT, "nfl_week_2026.csv"))):
    nn = norm(r["player_display_name"])
    nfl[(r["game_id"], r["team"], nn)] = nfl_stats(r)
    nfl_by_game_last[(r["game_id"], r["team"])].append(nn)
nfl_games = {k[0] for k in nfl}

# --- NBA reference
nb = pd.read_parquet(os.path.join(EXT, "nba_pb_2027.parquet"))
nba = {}
nba_dnp = set()
for r in nb.to_dict("records"):
    key = (str(r["game_date"])[:10], norm(r["athlete_display_name"]))
    played = (not r.get("did_not_play")) and f(r.get("minutes")) > 0
    if played:
        nba[key] = nba_stats(r)
    else:
        nba_dnp.add(key)
nba_dates = {k[0] for k in nba}

log = json.load(open(os.path.join(REPO, "data", LOGNAME)))
cnt = collections.Counter()
bad = []
for row in log.values():
    if row["status"] not in ("graded", "void"):
        continue
    sp = row["sport"]
    day = datetime.fromisoformat(row["start"].replace("Z", "+00:00")).astimezone(ET).date().isoformat()
    nn = norm(row["player"])
    ref = None
    if sp == "NFL":
        t = NFLTEAM.get(row.get("team"), row.get("team"))
        gid = sched.get((day, t))
        if not gid or gid not in nfl_games:
            cnt[(sp, "no_ref_game")] += 1
            continue
        ref = nfl.get((gid, t, nn))
        if ref is None:
            same = [n for n in nfl_by_game_last[(gid, t)] if n.split()[-1:] == nn.split()[-1:] and n[:1] == nn[:1]]
            ref = nfl.get((gid, t, same[0])) if len(same) == 1 else None
        refstate = "played" if ref is not None else "absent"   # nflverse lists only players with a stat
    elif sp == "NBA":
        if day not in nba_dates:
            cnt[(sp, "no_ref_game")] += 1
            continue
        ref = nba.get((day, nn))
        refstate = "played" if ref is not None else ("dnp" if (day, nn) in nba_dnp else "absent")
    else:
        continue
    stat = row["stat"]
    if ref is not None and stat not in ref:
        cnt[(sp, "stat_not_checked")] += 1
        continue
    ln = float(row["line"])
    if ref is not None:
        v = ref[stat]
        exp = "push" if v == ln else ("win" if (v > ln) == (row["side"] == "o") else "loss")
    else:
        exp = None
    got = row["result"]
    if row["status"] == "void":
        if ref is not None:
            # played per reference but voided
            cnt[(sp, "void_but_played")] += 1
            bad.append(("void_but_played", row, ref.get(stat), exp))
        else:
            cnt[(sp, "void_ok")] += 1
        continue
    if ref is None:
        if sp == "NFL" and row.get("actual") == 0.0:
            cnt[(sp, "zero_ok_absent_in_ref")] += 1   # nflverse omits zero-stat players
        else:
            cnt[(sp, "graded_but_ref_absent")] += 1
            bad.append(("graded_but_ref_absent", row, None, None))
        continue
    if exp == got:
        cnt[(sp, "match")] += 1
        if row.get("actual") is not None and abs(float(row["actual"]) - ref[stat]) > 1e-6:
            cnt[(sp, "same_result_diff_stat")] += 1
    else:
        cnt[(sp, "MISMATCH")] += 1
        bad.append(("mismatch", row, ref[stat], exp))

for k in sorted(cnt):
    print(k, cnt[k])
# $ impact of mismatches (profit at the logged price)
imp = collections.defaultdict(lambda: [0, 0.0])
for kind, row, v, exp in bad:
    pr = 10 * (row["first_odds"] / 100 if row["first_odds"] > 0 else 100 / -row["first_odds"])
    true = pr if exp == "win" else -10.0 if exp == "loss" else 0.0
    cur = row.get("profit", 0.0) or 0.0
    imp[(row["sport"], kind)][0] += 1
    imp[(row["sport"], kind)][1] += true - cur if exp else 0.0
for k, (n, d) in sorted(imp.items()):
    print("impact", k, n, "rows; $ (true - logged) =", round(d, 2))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "work", "D", f"pl_bad_{LOGNAME}.json")
json.dump([{"kind": k, "player": r["player"], "team": r.get("team"), "start": r["start"], "stat": r["stat"], "line": r["line"],
            "side": r["side"], "book": r["book"], "status": r["status"], "result": r.get("result"), "actual": r.get("actual"),
            "ref": v, "exp": e, "profit": r.get("profit")} for k, r, v, e in bad], open(out, "w"), indent=0)
print("wrote", out)
