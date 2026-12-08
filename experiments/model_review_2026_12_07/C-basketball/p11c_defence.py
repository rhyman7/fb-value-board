"""Part 11c: matchup page's 'X allow to guards/forwards/centers' table (bb-value-board docs/nba/matchups.json
`defence`) recomputed from hoopR 2026-27 player box: per opponent team and position group (hoopR
athlete_position_abbreviation: G/PG/SG -> G, F/SF/PF -> F, C -> C; ESPN's position groups, may differ from the
board's), sum per game of each stat by players with 10+ minutes, through the day before matchups.json's date."""
import os, json
import numpy as np, pandas as pd
REPOS = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7"))
WORK = os.environ.get("REVIEW_WORK", os.path.expanduser("~/review/work"))
R = REPOS + "/bb-value-board"; H = WORK + "/C/hoopr"
m = json.load(open(f"{R}/docs/nba/matchups.json"))
pb = pd.read_parquet(f"{H}/nba_player_box_2027.parquet")
pb = pb[(pb.game_date.astype(str) < m["date"]) & (pb.minutes.fillna(0) >= 10)]
pos = pb.athlete_position_abbreviation.fillna("")
pb["grp"] = np.where(pos.str.contains("C"), "C", np.where(pos.str.contains("F"), "F", np.where(pos.str.contains("G"), "G", "?")))
print("position groups:", pb.grp.value_counts().to_dict())
agg = pb.groupby(["opponent_team_abbreviation", "grp", "game_id"]).agg(pts=("points", "sum"), reb=("rebounds", "sum"), ast=("assists", "sum"), tpm=("three_point_field_goals_made", "sum")).reset_index()
per = agg.groupby(["opponent_team_abbreviation", "grp"]).agg(pts=("pts", "mean"), reb=("reb", "mean"), ast=("ast", "mean"), tpm=("tpm", "mean"), games=("game_id", "nunique"))
rows = []
for team, d in m["defence"].items():
    for g, v in d.items():
        k = (team, g)
        if k in per.index:
            q = per.loc[k]
            rows.append(dict(team=team, grp=g, pts_board=v["pts"][0], pts_box=q.pts, reb_board=v["reb"][0], reb_box=q.reb,
                             ast_board=v["ast"][0], ast_box=q.ast, g_board=v["games"], g_box=q.games))
x = pd.DataFrame(rows)
print("team-position cells matched:", len(x), "of", sum(len(d) for d in m["defence"].values()))
for s in ["pts", "reb", "ast", "g"]:
    dd = x[f"{s}_board"] - x[f"{s}_box"]
    print(f"  {s}: mean diff {dd.mean():+.2f}, median |diff| {dd.abs().median():.2f}, corr {np.corrcoef(x[f'{s}_board'], x[f'{s}_box'])[0,1]:.3f}")
