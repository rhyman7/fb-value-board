"""Recommended list, each track: curve CLV (clv), raw Pinnacle no-vig CLV (close_novig, only where the close is at the
pick's own line or a moneyline), ROI at $10 units at the published book/price; SEs clustered by game.
Slices: whole season, kickoff >= 2026-12-03. Reads data/recommended/*.csv (live, append-only)."""
import os, pandas as pd, numpy as np
R=os.environ.get('REVIEW_REPOS',os.path.expanduser('~/rhyman7'))+'/fb-value-board/data/recommended/'
def dec(o): o=float(o); return 1+o/100 if o>0 else 1+100/-o
def cl(v,g):
    d=pd.DataFrame({'v':v,'g':g}).dropna()
    if len(d)<2: return np.nan,np.nan,len(d),d.g.nunique()
    m=d.v.mean(); s=d.groupby('g').v.apply(lambda x:(x-m).sum()); G=len(s)
    se=np.sqrt((s**2).sum()*G/(G-1))/len(d) if G>1 else np.nan
    return m,se,len(d),G
def fmt(t): m,se,n,G=t; return f'{m:+.4f} ± {se:.4f} (n={n}, games={G})' if n>1 else f'n={n}'
for lg in ['nfl','cfb']:
    p=pd.read_csv(R+f'{lg}_picks.csv'); r=pd.read_csv(R+f'{lg}_results.csv')
    x=p.merge(r,on='row_id',how='left'); x['ko']=pd.to_datetime(x.kickoff,utc=True)
    x['dec']=x.odds.map(dec)
    cl_b=np.where((x.market=='Spread')&(x.side=='home'),-x.close_line,x.close_line)  # close_line is home-margin oriented for spreads
    same=(x.market=='Moneyline')|(np.abs(cl_b-x.line)<1e-9)
    x['clv_raw']=np.where(same&x.close_novig.notna(), x.close_novig*x.dec-1, np.nan)
    x['g']=x.game_id
    for t,g0 in x.groupby('track'):
        for lab,g in [('season',g0),('since Dec 3',g0[g0.ko>=pd.Timestamp('2026-12-03',tz='UTC')])]:
            gr=g[g.result.isin(['W','L','P'])]
            if not len(gr): print(f'{lg} {t:16s} [{lab}] graded 0 (published {len(g)})'); continue
            print(f'{lg} {t:16s} [{lab}] published {len(g)} graded {len(gr)} W-L-P {(gr.result=="W").sum()}-{(gr.result=="L").sum()}-{(gr.result=="P").sum()}'
                  f'\n     ROI/unit {fmt(cl(gr.units,gr.g))} = ${10*gr.units.sum():+.0f} at $10'
                  f'\n     CLV curve {fmt(cl(gr.clv,gr.g))}\n     CLV raw Pinnacle no-vig (same line/ML) {fmt(cl(gr.clv_raw,gr.g))}; rows with close_novig {gr.close_novig.notna().sum()}')
