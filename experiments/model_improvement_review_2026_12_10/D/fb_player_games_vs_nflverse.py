"""Reviewer D: fb-value-board data/cache/player_games_2026.csv (the box scores props are graded on)
vs nflverse stats_player_week_2026. Usage: python fb_player_games_vs_nflverse.py <fb repo> <ext dir>"""
import sys, os
import pandas as pd
REPO, EXT = sys.argv[1], sys.argv[2]
pg = pd.read_csv(os.path.join(REPO, "data/cache/player_games_2026.csv"), dtype={"player_id": str})
nv = pd.read_csv(os.path.join(EXT, "nfl_week_2026.csv"), low_memory=False)
pg = pg.add_prefix("pg_").rename(columns={"pg_game_id": "game_id", "pg_player_id": "player_id"})
m = pg.merge(nv, on=["game_id", "player_id"], how="inner")
print("rows joined", len(m), "of", len(pg))
pairs = [("pass_att", "attempts"), ("completions", "completions"), ("pass_yds", "passing_yards"), ("pass_td", "passing_tds"),
         ("ints", "passing_interceptions"), ("receptions", "receptions"), ("rec_yds", "receiving_yards"),
         ("rec_td", "receiving_tds")]
m["carries_settle"] = m["pg_carries"] + m["pg_kneels"].fillna(0)
m["rush_settle"] = m["pg_rush_yds"] + m["pg_kneel_yds"].fillna(0)
pairs += [("carries_settle", "carries"), ("rush_settle", "rushing_yards"), ("rush_td", "rushing_tds")]
pairs = [("pg_" + a if not a.endswith("_settle") else a, b) for a, b in pairs]
for a, b in pairs:
    sub = m[(m[a].fillna(0) > 0) | (m[b].fillna(0) > 0)]
    d = sub[a].fillna(0) - sub[b].fillna(0)
    print(f"{a:15s} vs {b:22s} n={len(sub):5d} differ={int((d.abs()>1e-9).sum()):4d} mean_diff={d.mean():+.4f}  "
          f"neg={int((d<0).sum())} pos={int((d>0).sum())}")
qb = m[m.pg_pass_att > 0]
d = qb.pg_pass_att - qb.attempts
print("QB-games with pass_att below official:", int((d < 0).sum()), "of", len(qb[qb.attempts >= 10]), "(attempts>=10:", int(((d<0)&(qb.attempts>=10)).sum()), ")")
