"""Part 11: check the matchup page's shot-zone numbers (bb-value-board docs/nba/matchups.json, built Dec 3)
against hoopR's 2026-27 player box scores: each player's zone attempts/makes summed vs his box-score FGA/FGM/3PA/3PM
over the season. Also the size of the live matchup adjustment (proj vs proj_before_grade)."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, numpy as np, pandas as pd
R=REPOS+"/bb-value-board"; H=WORK+"/C-basketball/hoopr"
m=json.load(open(f"{R}/docs/nba/matchups.json"))
pb=pd.read_parquet(f"{H}/nba_player_box_2027.parquet")
pb=pb[pb.season_type==2] if (pb.season_type==2).any() else pb
tot=pb.groupby("athlete_id").agg(fga=("field_goals_attempted","sum"),fgm=("field_goals_made","sum"),
    tpa=("three_point_field_goals_attempted","sum"),tpm=("three_point_field_goals_made","sum"),
    gp=("minutes",lambda x:(x.fillna(0)>0).sum()))
Z=m["zones"]["zones"]; threes=["c3_l","c3_r","w3_l","top3","w3_r"]
rows=[]
for pid,p in m["zones"]["players"].items():
    att=sum(p[z]["att"] for z in Z if z in p); made=sum(p[z]["made"] for z in Z if z in p)
    a3=sum(p[z]["att"] for z in threes if z in p); m3=sum(p[z]["made"] for z in threes if z in p)
    rows.append(dict(pid=int(pid),shots=p["shots"],att=att,made=made,a3=a3,m3=m3,games=p["games"]))
z=pd.DataFrame(rows).join(tot,on="pid")
print("players with zones:",len(z),"matched to box:",z.fga.notna().sum(), "box data through", pb.game_date.max(), "matchups built", m["generatedAt"])
z=z.dropna(subset=["fga"])
for a,b in [("att","fga"),("made","fgm"),("a3","tpa"),("m3","tpm"),("games","gp")]:
    d=z[a]-z[b]
    print(f"{a} vs box {b}: mean diff {d.mean():+.2f}, median {d.median():+.1f}, |diff|>5% of box: {(d.abs()>0.05*z[b].clip(lower=1)).sum()} of {len(z)}; ratio {z[a].sum()/z[b].sum():.4f}")
print("league zone shares sum:", round(sum(v["share"] for v in m["zones"]["league"].values()),1))
# grade adjustment size
c=pd.DataFrame(m["cards"])
a=c[c.applied==True]
r=a.proj/a.proj_before_grade
print("cards",len(c),"applied",len(a), a.stat.value_counts().to_dict(), "multiplier range", r.min().round(4), r.max().round(4), "mean |proj change|", (a.proj-a.proj_before_grade).abs().mean().round(3))
print("grade pct range", c.pct.min(), c.pct.max(), "sd range", c.sd.min(), c.sd.max(), "evidence", c.evidence.value_counts().to_dict())
