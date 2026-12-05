"""Fix C9 (Dec 5, 2026), checks behind the plan (a look, not a test; writes nothing but /tmp caches).

    PFF_DATA_DIR=<pff-data clone> python experiments/cfb_live_rush_gap_seasons.py

1. Each season 2021-2026: the bet-time rows projected with the calibration fitted on the bet-time
   table (the fix) against the same rows with the calibration fitted on the game-day table (what the
   live build does): bias and squared miss, clustered by game.
2. Posted players at the 2023-25 DK/FD main lines, the same two versions.
Project doc: claude/c9-cfb-live-rush-gap-2026-12-05.md.
"""
# --- part 1 ---
import sys,warnings,io,contextlib;warnings.filterwarnings("ignore")
sys.path.insert(0,'.');sys.path.insert(0,'experiments')
import numpy as np,pandas as pd
import cfb_shutout_test as X, cfb_bettime_widths_test as W, cfb_props_real_lines as R
from cfbmodel import players as PL
t,pinfo,games=X.G.table(); tb=X.tables(t,True)
A=PL.walk_forward(tb,first_test=2021)
res=[]
for S in (2021,2022,2023,2024,2025,2026):
    H=PL.walk_forward(pd.concat([t[t.season<S],tb[tb.season==S]],ignore_index=True),first_test=S); H=H[H.season==S]
    k=['game_id','player_id']
    j=A[A.season==S].merge(H[k+[c+'_proj' for c in ('rush_yds','rec_yds','pass_yds','carries','receptions')]],on=k,suffixes=('_A','_H'))
    j=j[j.played.astype(bool)&(j.appeared==1)]
    for nm,sel,st in (('RB rushing',(j.group=='RB')&(j.rush_yds_proj_A>=20),'rush_yds'),('QB rushing',(j.group=='QB')&(j.rush_yds_proj_A>=20),'rush_yds'),('WR receiving',(j.group=='WR')&(j.rec_yds_proj_A>=20),'rec_yds'),('TE receiving',(j.group=='TE')&(j.rec_yds_proj_A>=20),'rec_yds'),('QB passing',(j.group=='QB')&(j.att_share==1),'pass_yds')):
        y=j[sel]; eA=y[st+'_proj_A']-y[st]; eH=y[st+'_proj_H']-y[st]
        d,se=W.cl(eA**2-eH**2,y.game_id)
        res.append(dict(season=S,piece=nm,n=len(y),bias_live_fit=eH.mean(),bias_fixed=eA.mean(),sq_better_by=d,se=se))
r=pd.DataFrame(res); pd.set_option('display.width',200)
print(r.round(2).to_string(index=False))


# --- part 2 ---
A=PL.walk_forward(tb,first_test=2023)
for s in (2023,2024,2025):
    H=PL.walk_forward(pd.concat([t[t.season<s],tb[tb.season==s]],ignore_index=True),first_test=s); H=H[H.season==s]
    bt=A[A.season==s].merge(H[['game_id','player_id','rush_yds_proj','rec_yds_proj']].rename(columns={'rush_yds_proj':'rH','rec_yds_proj':'cH'}),on=['game_id','player_id'])
    w,_=W.main_lines(s,games); R.set_season(s)
    with contextlib.redirect_stdout(io.StringIO()): fr=R.player_frame(bt,pinfo)
    for st,grp,hc in (('rush_yds','RB','rH'),('rec_yds','WR','cH'),('rec_yds','TE','cH')):
        xx=w[w.stat==st].merge(fr,on=['game_id','nname'],how='inner')
        y=xx[(xx['group']==grp)&(xx.appeared==1)]
        y=y[y[st]!=y.line]
        a=W.cl(y[st]-y[st+'_proj'],y.game_id); h=W.cl(y[st]-y[hc],y.game_id); d=W.cl((y[st+'_proj']-y[st])**2-(y[hc]-y[st])**2,y.game_id)
        hitA=((y[st+'_proj']>y.line)==(y[st]>y.line)).mean(); hitH=((y[hc]>y.line)==(y[st]>y.line)).mean()
        print(f'{s} {grp} {st} main lines n={len(y)} result-fixed {a[0]:+.2f}±{a[1]:.2f} result-livefit {h[0]:+.2f}±{h[1]:.2f}  sq fixed-live {d[0]:+.1f}±{d[1]:.1f}  lean right: fixed {hitA:.3f} live {hitH:.3f}')
