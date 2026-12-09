"""Board vs archive-time market (and vs close where same line) by anchor and by period, from games_eval.py's CSVs
(WORK/A-football-games/<LG>_archive_games.csv). Brier and log loss differences, paired by game (one row per game)."""
import os, numpy as np, pandas as pd
W=os.environ.get('REVIEW_WORK',os.path.expanduser('~/review/work'))+'/A-football-games/'
def pr(a,b):
    d=np.asarray(a)-np.asarray(b); return f'{d.mean():+.4f} ± {d.std(ddof=1)/np.sqrt(len(d)):.4f}' if len(d)>1 else 'n<2'
ll=lambda p,y: -(y*np.log(np.clip(p,1e-4,1-1e-4))+(1-y)*np.log(np.clip(1-p,1e-4,1-1e-4)))
for lg,cut in [('NFL',13),('CFB',14)]:
    g=pd.read_csv(W+f'{lg}_archive_games.csv')
    print('==',lg,'anchors',g.anchor.value_counts().to_dict(),'weights',g.weight.round(3).value_counts().head(5).to_dict())
    for lab,s0 in [('all',g),('pinnacle',g[g.anchor=='pinnacle']),('not pinnacle',g[g.anchor!='pinnacle']),(f'week>={cut} (since Dec 3)',g[g.week>=cut])]:
        out=[f' [{lab}] games {len(s0)}']
        for mk in ['Spread','Total','Moneyline']:
            s=s0.dropna(subset=[mk+'_p',mk+'_y',mk+'_mkt'])
            if len(s)<2: out.append(f'{mk} n={len(s)}'); continue
            y=s[mk+'_y']
            out.append(f'{mk} n={len(s)} Brier b-m {pr((s[mk+"_p"]-y)**2,(s[mk+"_mkt"]-y)**2)} LL b-m {pr(ll(s[mk+"_p"],y),ll(s[mk+"_mkt"],y))} raw-m {pr((s[mk+"_raw"]-y)**2,(s[mk+"_mkt"]-y)**2)}')
        print('\n   '.join(out))
