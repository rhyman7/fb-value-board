"""NFL current-line games (last forecast-log row before kickoff, early=0): MAE at weight 0 / 0.156 / 0.29, paired, for
kickoff >= Nov 19 and >= Dec 3. Results from docs/archive. Same inputs as weight_2026.py."""
import json, numpy as np, pandas as pd, os
B=os.environ.get('REVIEW_REPOS',os.path.expanduser('~/rhyman7'))+'/fb-value-board/'
ix=json.load(open(B+'docs/archive/index.json')); res={}
for w in ix['weeks']:
    d=json.load(open(B+'docs/archive/'+w['file']))
    for gid,r in d['results'].items():
        if r.get('home_score') is not None: res[gid]=r['home_score']-r['away_score']
f=pd.read_csv(B+'data/forecast_log/nfl_2026.csv'); f['at']=pd.to_datetime(f['at']); f['ko']=pd.to_datetime(f.kickoff).dt.tz_localize(None)
f=f[(f['at']<f.ko)&f.market_spread.notna()]; f['res']=f.game_id.map(res); f=f[f.res.notna()]
s0=f.sort_values('at').groupby('game_id').tail(1); s0=s0[s0.early!=1]
for cut in ['2026-11-19','2026-12-03']:
    s=s0[s0.ko>=cut]; e=lambda w: np.abs(s.res-(s.market_spread+w*(s.model_margin-s.market_spread)))
    for a,b in [(0.156,0.29),(0.156,0)]:
        d=e(a)-e(b); print(f'NFL ko>={cut} n={len(d)} MAE w{a}-w{b} {d.mean():+.3f} ± {d.std(ddof=1)/np.sqrt(len(d)):.3f}; shown weights {sorted(s.weight.round(3).unique())}')
