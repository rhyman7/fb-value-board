"""Reviewer D: recompute bb-value-board NBA prop-pick record from docs/lines/nba_prop_picks.csv and hoopR
player_box_2027 (independent download), compare with docs/nba/prop_picks.json.
Usage: python bb_proppicks_check.py <bb repo> <hoopR parquet>"""
import sys, json, collections
import pandas as pd, numpy as np
REPO, PB = sys.argv[1], sys.argv[2]
lg = pd.read_csv(f"{REPO}/docs/lines/nba_prop_picks.csv", dtype={"game_id": str})
pb = pd.read_parquet(PB)
pb["game_id"] = pb.game_id.astype(str)
pb["played"] = (~pb.did_not_play.fillna(False).astype(bool)) & (pd.to_numeric(pb.minutes, errors="coerce").fillna(0) > 0)
pb["threes"] = pb.three_point_field_goals_made
statmap = {"points": "points", "rebounds": "rebounds", "assists": "assists", "threes": "threes", "steals": "steals", "blocks": "blocks", "turnovers": "turnovers"}
print("stats in log:", lg.stat.value_counts().to_dict())
key = pb.set_index(["game_id", "athlete_id"])
c = collections.Counter(); prof = []; ex = []
for r in lg.itertuples():
    k = (r.game_id, int(r.athlete_id))
    if r.game_id not in set(pb.game_id):
        c["game_not_in_box"] += 1; continue
    if k not in key.index:
        c["player_not_in_box"] += 1; ex.append(("absent", r.name, r.date, r.stat)); continue
    row = key.loc[k]
    if isinstance(row, pd.DataFrame): row = row.iloc[0]
    if not row.played:
        c["dnp_void"] += 1; continue
    col = statmap.get(r.stat)
    if col is None:
        c["unmapped:" + r.stat] += 1; continue
    a = float(row[col]); res = np.sign(a - r.line) if r.side == "over" else np.sign(r.line - a)
    d = 1 + (r.price / 100 if r.price > 0 else 100 / -r.price)
    prof.append((r.date, r.book, res, d - 1 if res > 0 else (-1.0 if res < 0 else 0.0)))
    c["graded"] += 1
print(dict(c))
p = pd.DataFrame(prof, columns=["date", "book", "res", "profit"])
mine = p.book.isin(["DraftKings", "FanDuel", "Kalshi"])
for nm, s in (("season", p), ("mine", p[mine]), ("other", p[~mine])):
    print(nm, len(s), "W", int((s.res > 0).sum()), "L", int((s.res < 0).sum()), "P", int((s.res == 0).sum()), "units", round(s.profit.sum(), 2))
j = json.load(open(f"{REPO}/docs/nba/prop_picks.json"))["record"]
print("json season:", j["season"]["picks"], j["season"]["w"], j["season"]["l"], j["season"]["units"])
print("absent examples:", ex[:10])

# Record at Ryan's own price (DK/FD/Kalshi, my_price) vs the best-any-book price
lg2 = lg.copy()
rows = []
for r in lg2.itertuples():
    k = (r.game_id, int(r.athlete_id))
    if k not in key.index: continue
    row = key.loc[k]
    if isinstance(row, pd.DataFrame): row = row.iloc[0]
    if not row.played or r.stat not in statmap: continue
    a = float(row[statmap[r.stat]]); res = np.sign(a - r.line) if r.side == "over" else np.sign(r.line - a)
    dec = lambda p: 1 + (p / 100 if p > 0 else 100 / -p)
    best = dec(r.price) - 1 if res > 0 else (-1.0 if res < 0 else 0.0)
    mine = (dec(r.my_price) - 1 if res > 0 else (-1.0 if res < 0 else 0.0)) if pd.notna(r.my_price) else np.nan
    rows.append((r.date, r.game_id, res, best, mine, r.my_edge, r.edge))
q = pd.DataFrame(rows, columns=["date", "game", "res", "best", "mine", "my_edge", "edge"])
h = q[q.mine.notna()]
min_edge = json.load(open(f"{REPO}/docs/nba/prop_picks.json"))["min_edge"]
for nm, s in (("all picks with a DK/FD/Kalshi price, at best price", h.best), ("same picks at Ryan's price", h.mine),
              ("only picks still >= min_edge at Ryan's price", h[h.my_edge >= min_edge].mine)):
    g = q.loc[s.index, "game"]; cs = (s - s.mean()).groupby(g).sum(); G = len(cs)
    se = np.sqrt(G / (G - 1) * (cs ** 2).sum()) / len(s)
    print(f"{nm}: n={len(s)} units={s.sum():+.2f} roi={s.mean():+.3f} +/- {se:.3f} (clustered by game)")
