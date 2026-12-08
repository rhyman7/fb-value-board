"""Parlays page record (data/parlays/<lg>_log.csv + _results.csv) and same-game pairs record (<lg>_sgp_log/_results).
Legs: ROI, claimed value vs realised, Brier of chance_v vs the book's own implied (vig in) and vs implied/1.045
(a rough no-vig proxy for two-sided DK/FD lines); SE clustered by game. Parlays (p2/p3): ROI vs claimed value.
Same-game pairs: Brier of the joint chance vs the plain product of leg chances, paired, n. Since-Dec-3 slices by ko."""
import os, json, numpy as np, pandas as pd
D=os.environ.get('REVIEW_REPOS',os.path.expanduser('~/rhyman7'))+'/fb-value-board/data/parlays/'
def imp(a): a=float(a); return 100/(a+100) if a>0 else -a/(-a+100)
def cl(v,g):
    d=pd.DataFrame({'v':v,'g':g}).dropna()
    if len(d)<3: return f'n={len(d)}'
    m=d.v.mean(); s=d.groupby('g').v.apply(lambda x:(x-m).sum()); G=len(s)
    return f'{m:+.4f} ± {np.sqrt((s**2).sum()*G/(G-1))/len(d):.4f} (n={len(d)}, clusters={G})'
for lg in ['nfl','cfb']:
    a=pd.read_csv(D+f'{lg}_log.csv'); b=pd.read_csv(D+f'{lg}_results.csv')
    x=a.merge(b[['key','result','units']],on='key',how='inner'); x['L']=x.legs.map(json.loads)
    x['g']=x.L.map(lambda L:'+'.join(sorted({l['g'] for l in L})))
    x['mkt']=np.where(x.kind=='leg',x.key.str.split('|').str[2],x.kind)
    x['imp']=x.L.map(lambda L: np.prod([imp(l['price']) for l in L]))
    x['ko']=pd.to_datetime(x.ko,utc=True)
    print(f'==== {lg}: {len(x)} graded logged rows')
    for lab,s0 in [('season',x),('ko >= Dec 3',x[x.ko>=pd.Timestamp('2026-12-03',tz='UTC')])]:
        for (k,m),g in s0.groupby(['kind','mkt']):
            if len(g)<10: continue
            gg=g[g.result.isin(['W','L'])].copy(); y=(gg.result=='W').astype(float)
            line=f' [{lab}] {k:4s} {m:7s} ROI {cl(g.units,g.g)} | claimed value {g.value.mean():+.4f}'
            if k=='leg': line+=f' | Brier chance-implied {cl((gg.chance_v-y)**2-(gg.imp-y)**2,gg.g)} | chance-(implied/1.045) {cl((gg.chance_v-y)**2-(gg.imp/1.045-y)**2,gg.g)}'
            print(line)
    # same-game pairs
    try:
        s=pd.read_csv(D+f'{lg}_sgp_log.csv'); r=pd.read_csv(D+f'{lg}_sgp_results.csv')
    except FileNotFoundError:
        s=pd.read_csv(D+f'{lg}_sgp_log.csv'); print(f' SGP {lg}: {len(s)} logged, no results file'); continue
    z=s.merge(r[['key','result']],on='key'); z=z[z.result.isin(['W','L'])]; y=(z.result=='W').astype(float)
    print(f' SGP {lg}: logged {len(s)}, graded W/L {len(z)}, both won {y.mean():.3f}, mean joint {z.chance.mean():.3f}, product {z["product"].mean():.3f}; Brier joint-product {cl((z.chance-y)**2-(z["product"]-y)**2,z.game)}')
    for k,gk in z.groupby('kind'):
        yk=(gk.result=='W').astype(float); print(f'    {k:5s} n={len(gk)} won {yk.mean():.2f} joint {gk.chance.mean():.3f} product {gk["product"].mean():.3f} Brier diff {cl((gk.chance-yk)**2-(gk["product"]-yk)**2,gk.game)}')
