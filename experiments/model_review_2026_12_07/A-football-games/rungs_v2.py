"""Alternate-rung chances. NFL: data/props/prop_log.csv one-sided alternate rungs (earliest 'flag' snapshot per
game/player/stat/line), graded in prop_results.csv. College: data/props/cfb_prop_log.csv *_alternate rows (earliest
logged per game/player/stat/line), graded here from docs/cfb/archive/<wk>.json 'actuals' (player missing = skipped).
Each DK/FD price is a row; SEs clustered by game. Compares Brier of RUNG_CAL / CFB_RUNG_CAL (the code's tables, read
from nflmodel/parlays.py), implied/1.10 (flat 10% margin), raw implied; bias = mean(hit - chance) by band."""
def _prop_log(path):
    """The NFL prop log became weekly files under data/props/prop_log/ on Dec 19, 2026 (review item B1).
    Given the old prop_log.csv path, hand pandas the weekly files joined, header once (same rows,
    same order as nflmodel.proplog.read_log). The old file is used if it still exists."""
    import glob as _g, io as _io, os as _os
    path = str(path)
    if _os.path.exists(path):
        return path
    files = sorted(_g.glob(_os.path.join(path[:-len(".csv")], "*.csv")))
    if not files:
        return path
    parts = []
    for i, f in enumerate(files):
        with open(f, newline="") as fh:
            t = fh.read()
        parts.append(t if i == 0 else t.split("\n", 1)[1] if "\n" in t else "")
    return _io.StringIO("".join(parts))

import os, sys, json, glob, numpy as np, pandas as pd
REPO=os.environ.get('REVIEW_REPOS',os.path.expanduser('~/rhyman7'))+'/fb-value-board'
sys.path.insert(0,REPO)
src=open(REPO+'/nflmodel/parlays.py').read()
ns={}; 
for name in ['RUNG_CAL','CFB_RUNG_CAL']:
    i=src.index('\n'+name+' = ')+1; j=src.index(']',src.index('(1.0,',i))+1; exec(src[i:j],ns)
def imp(a): a=float(a); return 100/(a+100) if a>0 else -a/(-a+100)
def dec(a): a=float(a); return 1+a/100 if a>0 else 1+100/-a
def cl(v,g):
    d=pd.DataFrame({'v':v,'g':g}).dropna(); m=d.v.mean(); s=d.groupby('g').v.apply(lambda x:(x-m).sum()); G=len(s)
    return m, np.sqrt((s**2).sum()*G/(G-1))/len(d), len(d), G
def rep(x,cal_name,lab):
    xs,ys=zip(*ns[cal_name]); x=x.copy(); x['cal']=np.interp(x.imp,xs,ys); x['flat']=x.imp/1.10
    print(f'  [{lab}] {len(x)} prices, {x.g.nunique()} games, weeks {x.week.min()}-{x.week.max()}, hit {x.y.mean():.3f}, mean cal {x.cal.mean():.3f}, flat {x.flat.mean():.3f}, implied {x.imp.mean():.3f}')
    for c in ['imp','cal','flat']:
        print(f'     Brier {c:4s} {((x[c]-x.y)**2).mean():.5f}')
    m,se,n,G=cl(((x.cal-x.y)**2)-((x.flat-x.y)**2),x.g); print(f'     {cal_name} - flat10%: {m:+.5f} ± {se:.5f}')
    m,se,n,G=cl(x.y-x.cal,x.g); print(f'     bias hit - {cal_name}: {m:+.4f} ± {se:.4f} (clustered)')
    x['roi']=np.where(x.y==1,x.price.map(dec)-1,-1.0); m,se,n,G=cl(x.roi,x.g); print(f'     flat ROI betting every rung over: {m:+.4f} ± {se:.4f}')
    x['band']=pd.cut(x.imp,[0,.1,.2,.35,.5,.65,.8,.9,1])
    t=x.groupby('band',observed=True).apply(lambda b: pd.Series(dict(n=len(b),implied=b.imp.mean(),cal=b.cal.mean(),hit=b.y.mean(),bias_se=cl(b.y-b.cal,b.g)[1])),include_groups=False)
    print(t.round(3).to_string().replace('\n','\n     '))
# NFL
a=pd.read_csv(_prop_log(REPO+'/data/props/prop_log.csv'),low_memory=False); r=pd.read_csv(REPO+'/data/props/prop_results.csv')
a=a[(a.one_sided==1)&a.market.str.endswith('_alternate')&(a.snapshot=='flag')].merge(r[['row_id','result']],on='row_id')
a=a[a.result.isin(['win','loss'])].sort_values('time').drop_duplicates(['game_id','player_id','stat','line','side'])
rows=[]
for t in a.itertuples():
    for b,v in json.loads(t.books).items():
        if b in('draftkings','fanduel') and v and v[0] is not None:
            rows.append(dict(g=t.game_id,week=t.week,stat=t.stat,book=b,price=v[0],imp=imp(v[0]),y=1.0*(t.result=='win')))
x=pd.DataFrame(rows); print('NFL alternate rungs (RUNG_CAL fitted on 2025; 2026 is out of sample)')
rep(x,'RUNG_CAL','season'); rep(x[x.week>=13],'RUNG_CAL','week 13 (since Dec 3)')
x.to_csv(os.environ.get('REVIEW_WORK',os.path.expanduser('~/review/work'))+'/A/nfl_rungs_v2.csv',index=False)
# CFB
EXCL0=os.environ.get('EXCL0','1')=='1'
act={}
for f in glob.glob(REPO+'/docs/cfb/archive/2026_w*.json'):
    d=json.load(open(f))
    for gid,pl in (d.get('actuals') or {}).items():
        for pid,st in pl.items(): act[(gid,str(pid))]=st
c=pd.read_csv(REPO+'/data/props/cfb_prop_log.csv',low_memory=False)
c=c[c.market.str.endswith('_alternate')].sort_values('logged').drop_duplicates(['game_id','player_id','stat','line'])
rows=[]
for t in c.itertuples():
    st=act.get((t.game_id,str(t.player_id)))
    if not st or t.stat not in st: continue
    if EXCL0 and all(float(v)==0 for v in st.values()): continue  # player with an all-zero line: likely did not play
    y=1.0*(st[t.stat]>t.line)
    for b,v in json.loads(t.books).items():
        if b in('draftkings','fanduel') and v and v[0] is not None:
            rows.append(dict(g=t.game_id,week=t.week,stat=t.stat,book=b,price=v[0],imp=imp(v[0]),y=y))
z=pd.DataFrame(rows); print(f'CFB alternate rungs: {len(c)} rungs logged, {len(z)} graded prices (players found in archive actuals)')
if len(z): rep(z,'CFB_RUNG_CAL','season (all-zero players dropped)' if EXCL0 else 'season (all-zero players kept as losses)')
