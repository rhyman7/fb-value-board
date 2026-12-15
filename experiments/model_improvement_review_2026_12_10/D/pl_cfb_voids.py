"""Reviewer D: Prop Ladder CFB voids (player not in ESPN football box) vs fb-value-board's cfbfastR-based
player_games cache (players with any play, incl. tackles/targets). Usage: python pl_cfb_voids.py <prop-ladder> <fb repo>"""
import sys, json, os, collections
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from pl_spotcheck_norm import norm
PL, FB = sys.argv[1], sys.argv[2]
log = json.load(open(f"{PL}/data/plays_log.json"))
idx = json.load(open(f"{PL}/data/games_index.json"))
idx = idx.get("games", idx)
pg = pd.read_csv(f"{FB}/data/cfb/cache/player_games_2026.csv", dtype={"game_id": str, "player_id": str})
pi = pd.read_csv(f"{FB}/data/cfb/cache/player_info_2026.csv", dtype={"player_id": str})
pg = pg.merge(pi[["player_id", "name"]], on="player_id", how="left")
pg["nn"] = pg["name"].map(lambda s: norm(str(s)))
by = pg.groupby("game_id")
games = set(pg.game_id)
gm = pd.read_csv(f"{FB}/data/cfb/cache/games_2026.csv", dtype={"game_id": str, "home_id": str, "away_id": str})
gmap = {}
for x in gm.itertuples():
    for d in (str(x.kickoff)[:10], (pd.Timestamp(x.kickoff)).strftime("%Y-%m-%d")):
        gmap[(x.home_id, x.away_id, d)] = x.game_id
c = collections.Counter(); ex = []
def p10(a): return a / 10 if a > 0 else 1000 / -a
usd_played = 0.0
for r in log.values():
    if r["sport"] != "CFB" or r["status"] != "void":
        continue
    g = idx.get(r["game"]) or {}
    eid = str(g.get("espn") or "") or gmap.get((str(g.get("home")), str(g.get("away")), (g.get("start") or "")[:10]), "")
    if eid not in games:
        c["game_not_in_cfbfastR"] += 1; continue
    sub = by.get_group(eid)
    nn = norm(r["player"])
    hit = sub[sub.nn == nn]
    if len(hit) == 0:
        last = sub[sub.nn.str.split().str[-1] == nn.split()[-1]]
        hit = last[last.nn.str[:1] == nn[:1]] if len(last) else last
    if len(hit) == 0:
        c["not_in_pbp (likely DNP)"] += 1
    else:
        h = hit.iloc[0]
        c["IN_pbp (played)"] += 1
        stat_any = h[["carries", "receptions", "targets", "pass_att", "rush_td", "rec_td"]].sum()
        ex.append((r["player"], r["start"][:10], r["stat"], r["line"], r["side"], h["name"], h.targets, h.receptions, h.rec_yds, h.carries, h.rush_td + h.rec_td))
        usd_played += -10 if r["side"] == "o" else p10(r["first_odds"])
print(dict(c))
print("$ change if the 'played' rows were graded on their (zero) stat instead of void:", round(usd_played, 2))
seen = set()
for e in ex:
    if e[:2] in seen: continue
    seen.add(e[:2]); print(e)
