"""Part 12b: college player projections (bb-value-board docs/players/cbb_log.csv) vs hoopR mbb 2026-27 box scores,
and the published college backtest numbers (docs/cbb/backtest.json) for reference."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, numpy as np, pandas as pd
R=REPOS+"/bb-value-board"; H=WORK+"/C-basketball/hoopr"
pb=pd.read_parquet(f"{H}/mbb_player_box_2027.parquet")
pb["threes"]=pb.three_point_field_goals_made
pb=pb[(~pb.did_not_play.fillna(False))&(pb.minutes.fillna(0)>0)]
box=pb.drop_duplicates(["game_id","athlete_id"]).set_index(["game_id","athlete_id"])[["points","rebounds","assists","threes","minutes"]]
lg=pd.read_csv(f"{R}/docs/players/cbb_log.csv")
j=lg.join(box,on=["game_id","athlete_id"],how="inner")
print("cbb log rows",len(lg),"matched played",len(j), "dates", j.date.min(), j.date.max())
for s in ["points","rebounds","assists","threes"]:
    em=(j[f"p_{s}"]-j[s]).abs(); ea=(j[f"avg_{s}"]-j[s]).abs(); d=em-ea
    print(f"{s:9s} MAE proj {em.mean():.3f} season-avg {ea.mean():.3f} diff {d.mean():+.3f} +- {d.std(ddof=1)/np.sqrt(len(d)):.3f}; bias proj-actual {(j[f'p_{s}']-j[s]).mean():+.2f}")
    dl=j.dropna(subset=[f"line_{s}"])
    if len(dl): print(f"   with a prop line n={len(dl)}: MAE proj {(dl[f'p_{s}']-dl[s]).abs().mean():.3f} line {(dl[f'line_{s}']-dl[s]).abs().mean():.3f}")
b=json.load(open(f"{R}/docs/cbb/backtest.json"))
print({k:b[k] for k in list(b)[:12] if not isinstance(b[k],(list,)) and k not in ("seasons","coefficients","spots","by_season")})
