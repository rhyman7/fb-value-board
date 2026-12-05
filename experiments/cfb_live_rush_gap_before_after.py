"""Fix C9 (Dec 5, 2026): before and after on the current college slate. Build the board offline twice
(git worktrees; one with the fix), then compare:

    git worktree add ../wt_before HEAD && git worktree add ../wt_after <fix branch>
    (cd ../wt_X && PFF_DATA_DIR=... python run_cfb.py --no-refresh --no-backtest --offline)   # X = before, after
    python experiments/cfb_live_rush_gap_before_after.py ../wt_before ../wt_after

Prints projections, Typical and the model's prop chances at the slate's DK/FD lines, before and after.
"""
import sys,json,warnings;warnings.filterwarnings("ignore")
sys.path.insert(0,'.')
import numpy as np,pandas as pd
from nflmodel import cfbpropboard as CB, props as P, parlays as PL
def load(path):
    d=json.load(open(path)); rows=[]
    for p in d['players']['players']:
        r=dict(game=p['game'],id=p['id'],name=p['name'],team=p['team'],pos=p['pos'],status=p.get('status'))
        for k in ('rush_yds','carries','rec_yds','receptions','pass_yds'): r[k]=p['proj'].get(k)
        for k,v in (p.get('typical') or {}).items(): r['typ_'+k]=v
        rows.append(r)
    return d,pd.DataFrame(rows)
db,b=load(sys.argv[1]+'/docs/cfb/data.json'); da,a=load(sys.argv[2]+'/docs/cfb/data.json'); dl,l=load('docs/cfb/data.json')
m=b.merge(a,on=['game','id','name','team','pos'],suffixes=('_b','_a'),how='outer')
print('players before',len(b),'after',len(a),'matched',m[['rush_yds_b','rush_yds_a']].notna().all(1).sum())
ml=l.merge(b,on=['game','id'],suffixes=('_live','_b'))
print('sanity: offline before vs live board, rushing rows',len(ml),'mean diff',(ml.rush_yds_b-ml.rush_yds_live).mean().round(2),'corr',np.corrcoef(ml.rush_yds_b.fillna(0),ml.rush_yds_live.fillna(0))[0,1].round(4))
for st,floor in (('rush_yds',20),('carries',6),('rec_yds',20),('receptions',2),('pass_yds',120)):
    x=m[(m[st+'_b']>=floor)]
    d=x[st+'_a']-x[st+'_b']
    print(f'{st}: n={len(x)} mean change {d.mean():+.2f}  median {d.median():+.2f}  range {d.min():+.1f} to {d.max():+.1f}')
    for pos,y in x.groupby('pos_b' if 'pos_b' in x else 'pos'):
        if len(y)>=5: print(f'    {pos}: n={len(y)} {(y[st+"_a"]-y[st+"_b"]).mean():+.2f}')
for k in ('typ_rush_yds','typ_rec_yds','typ_pass_yds'):
    x=m[m[k+'_b'].notna()&m[k+'_a'].notna()]; print(k,'n',len(x),'mean change',(x[k+'_a']-x[k+'_b']).mean().round(2))
# prop chances at the slate's DK/FD lines
model=P.PropModel.load(PL.prop_params_path('cfb'))
s=CB.snapshots(2026)
outs=[]
for nm,d in (('before',db),('after',da)):
    pay=CB.with_target_share(d); gid=PL._cfb_games(pay,s); lines=CB._lines(s[s.event_id.isin(gid)],gid)
    x=CB._chances(lines,pay,model); x['v']=nm; outs.append(x)
x=outs[0].merge(outs[1],on=['game_id','player_id','market','line'],suffixes=('_b','_a'))
x=x[x.stat_b!='anytime_td']
print('prop lines priced:',len(x),'games',x.game_id.nunique())
for (st,alt),y in x.groupby(['stat_b','alt_b']):
    dp=(y.p_over_a-y.p_over_b)*100
    print(f'  {st} {"rungs" if alt else "main"}: n={len(y)} model P(over) {y.p_over_b.mean():.3f} -> {y.p_over_a.mean():.3f} (mean {dp.mean():+.2f} pts, largest {dp.abs().max():.1f}); books no-vig {y.fair_over_b.mean():.3f}')
# biggest rushing movers
mm=m[m.rush_yds_b>=20].assign(d=lambda z:z.rush_yds_a-z.rush_yds_b).sort_values('d')
print(mm[['game','name','team','pos','rush_yds_b','rush_yds_a','typ_rush_yds_b','typ_rush_yds_a']].head(5).to_string(index=False)); print(mm[['game','name','team','pos','rush_yds_b','rush_yds_a','typ_rush_yds_b','typ_rush_yds_a']].tail(5).to_string(index=False))
