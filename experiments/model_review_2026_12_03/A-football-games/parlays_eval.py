"""Parlays page record (data/parlays/<lg>_log.csv + _results.csv): flat 1-unit bets on every logged leg/p2/p3.
ROI with SE; calibration of the logged chance (chance_v = what value was scored on) vs the result, vs the book's
own implied chance (vig in) and a vig-removed proxy (implied/1.045 for two-sided legs is NOT available per leg,
so the book comparator is the raw implied chance; for parlays the product of leg implieds)."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import pandas as pd, numpy as np, json
D=REPOS+'/fb-value-board/data/parlays/'
def imp(a):
    a=float(a); return 100/(a+100) if a>0 else -a/(-a+100)
def st(s):
    s=pd.Series(s).dropna(); 
    return f'{s.mean():+.4f} ± {s.std(ddof=1)/np.sqrt(len(s)):.4f} (n={len(s)})' if len(s)>1 else f'n={len(s)}'
for lg in ['nfl','cfb']:
    a=pd.read_csv(D+f'{lg}_log.csv'); b=pd.read_csv(D+f'{lg}_results.csv')
    x=a.merge(b[['key','result','units','legs_void']],on='key',how='inner')
    x['mkt']=np.where(x.kind=='leg',x.key.str.split('|').str[2],x.kind)
    x['legsj']=x.legs.map(json.loads)
    x['src']=x.legsj.map(lambda L:'prop' if any(l['m']=='prop' for l in L) else 'game')
    x['imp']=x.legsj.map(lambda L: np.prod([imp(l['price']) for l in L]))
    print(f'==== {lg}: {len(x)} graded rows')
    for (k,m),g in x.groupby(['kind','mkt' ]):
        if len(g)<20: continue
        gg=g[g.result.isin(['W','L'])]; y=(gg.result=='W').astype(float)
        bc=((gg.chance_v-y)**2); bi=((gg.imp-y)**2)
        print(f' {k:4s} {m:7s} ROI {st(g.units)} | mean chance {gg.chance_v.mean():.3f} book implied {gg.imp.mean():.3f} won {y.mean():.3f} | Brier chance-implied {st(bc-bi)}')
    for k,g in x.groupby('kind'):
        print(f' {k} ALL ROI {st(g.units)}   (prop-containing: {st(g[g.src=="prop"].units)}; game-only: {st(g[g.src=="game"].units)})')
