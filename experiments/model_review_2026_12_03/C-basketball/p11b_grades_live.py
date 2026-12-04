"""Part 11b: do the live matchup grades predict anything? Last committed matchups.json per date (git history),
cards for Nov 30 and Dec 1 (hoopR box ends Dec 1). Outcome: actual stat / player's season avg - 1 vs grade pct.
"""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, glob, numpy as np, pandas as pd
H=WORK+"/C-basketball/hoopr"
pb=pd.read_parquet(f"{H}/nba_player_box_2027.parquet")
pb["threes"]=pb.three_point_field_goals_made
pb=pb[(~pb.did_not_play.fillna(False))&(pb.minutes.fillna(0)>0)]
pb["d"]=pb.game_date.astype(str)
box=pb.drop_duplicates(["athlete_id","d"]).set_index(["athlete_id","d"])
best={}
for f in glob.glob(WORK+"/C-basketball/matchups/*.json"):
    d=json.load(open(f))
    if d["date"]<="2026-12-01" and (d["date"] not in best or d["generatedAt"]>best[d["date"]][0]):
        best[d["date"]]=(d["generatedAt"],d)
rows=[]
for date,(_,d) in best.items():
    for c in d["cards"]:
        k=(c["id"],date)
        if k in box.index:
            rows.append(dict(date=date,stat=c["stat"],pct=c["pct"],sd=c["sd"],avg=c["avg"],proj=c["proj"],pbg=c.get("proj_before_grade"),act=box.loc[k,c["stat"]]))
x=pd.DataFrame(rows)
print("cards matched to a played game:",len(x), x.groupby("date").size().to_dict())
for s,g in x.groupby("stat"):
    rel=g.act/g.avg.clip(lower=0.5)-1
    r=np.corrcoef(g.pct,rel)[0,1]
    n=len(g); se=(1-r**2)/np.sqrt(n-2)
    hi=g[g.pct>=5]; lo=g[g.pct<=-5]
    print(f"{s:9s} n={n} corr(grade %, actual vs avg) {r:+.3f} +- {se:.3f}; good grades (>=+5%) actual/avg {(hi.act.sum()/hi.avg.sum()-1)*100:+.1f}% (n={len(hi)}), tough (<=-5%) {(lo.act.sum()/lo.avg.sum()-1)*100:+.1f}% (n={len(lo)})")
    if g.pbg.notna().any():
        gg=g.dropna(subset=["pbg"])
        print(f"          MAE with grade {(gg.proj-gg.act).abs().mean():.3f} without {(gg.pbg-gg.act).abs().mean():.3f} (n={len(gg)})")
