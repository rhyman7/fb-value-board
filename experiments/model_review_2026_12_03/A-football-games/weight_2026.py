"""2026 earned blend weight, out of sample: from data/forecast_log/<lg>_2026.csv rows (what the board showed),
results from the live archive results (docs/archive, docs/cfb/archive). For each game: the first logged row
(the earliest board view; mostly an early line) and the last row before kickoff. Least-squares w in
result - line = w*(model - line), with SE; and MAE of the blend actually shown vs the line itself."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, numpy as np, pandas as pd
B=REPOS+'/fb-value-board/'
def results(path):
    ix=json.load(open(path+'/index.json')); out={}
    for w in ix['weeks']:
        d=json.load(open(path+'/'+w['file']))
        for gid,r in d['results'].items():
            if r.get('home_score') is not None: out[gid]=r['home_score']-r['away_score']
    return out
def wfit(d,y):
    w=(d@y)/(d@d); r=y-w*d; se=np.sqrt((r@r)/(len(d)-1)/(d@d)); return w,se
for lg,arc in [('nfl','docs/archive'),('cfb','docs/cfb/archive')]:
    res=results(B+arc)
    f=pd.read_csv(B+f'data/forecast_log/{lg}_2026.csv'); f['at']=pd.to_datetime(f['at']); f['ko']=pd.to_datetime(f.kickoff).dt.tz_localize(None)
    kb=pd.read_csv(B+'data/forecast_log/known_bad.csv'); 
    bad=set(pd.to_datetime(kb[kb.league==lg]['at'])) if len(kb) else set()
    f=f[~f['at'].isin(bad)&(f['at']<f.ko)&f.market_spread.notna()]
    f['res']=f.game_id.map(res); f=f[f.res.notna()]
    for snap,g in [('first row',f.sort_values('at').groupby('game_id').head(1)),('last row',f.sort_values('at').groupby('game_id').tail(1))]:
        for lab,s in [('all',g),('early=1',g[g.early==1]),('early=0',g[g.early!=1])]:
            if len(s)<15: continue
            d=(s.model_margin-s.market_spread).to_numpy(); y=(s.res-s.market_spread).to_numpy()
            w,se=wfit(d,y)
            mae_l=np.abs(s.res-s.market_spread); mae_p=np.abs(s.res-s.proj_margin); dd=mae_p-mae_l
            print(f'{lg} {snap:9s} {lab:7s} n={len(s):4d} earned w={w:+.3f} ± {se:.3f} | shown weight mean {s.weight.mean():.3f} | MAE line {mae_l.mean():.2f} shown {mae_p.mean():.2f} diff {dd.mean():+.3f} ± {dd.std(ddof=1)/np.sqrt(len(dd)):.3f}')
    if lg=='nfl':
        s=f.sort_values('at').groupby('game_id').tail(1); s=s[(s.ko>='2026-11-19')&(s.early!=1)]
        for w in [0,0.156,0.29]:
            p=s.market_spread+w*(s.model_margin-s.market_spread)
            print(f'  NFL current-line games after Nov 19 (n={len(s)}) weight {w}: MAE {np.abs(s.res-p).mean():.3f}')
    if lg=='cfb':
        s=f.sort_values('at').groupby('game_id').tail(1); s=s[(s.ko>='2026-11-20')&(s.early!=1)]
        print(f'  CFB current-line games after Nov 19 with results: n={len(s)}')
# paired SE for the Friday-weight recheck stretch
res=results(B+'docs/archive')
f=pd.read_csv(B+'data/forecast_log/nfl_2026.csv'); f['at']=pd.to_datetime(f['at']); f['ko']=pd.to_datetime(f.kickoff).dt.tz_localize(None)
f=f[(f['at']<f.ko)&f.market_spread.notna()]; f['res']=f.game_id.map(res); f=f[f.res.notna()]
s=f.sort_values('at').groupby('game_id').tail(1); s=s[(s.ko>='2026-11-19')&(s.early!=1)]
e=lambda w: np.abs(s.res-(s.market_spread+w*(s.model_margin-s.market_spread)))
for a,b in [(0.156,0.29),(0.156,0)]:
    d=e(a)-e(b); print(f'NFL post-Nov19 n={len(d)} MAE w{a} - w{b} = {d.mean():+.3f} ± {d.std(ddof=1)/np.sqrt(len(d)):.3f}')
