"""Same-game side/total correlation (data/parlay_corr.json, data/cfb/parlay_corr.json; fitted 2013/2015-2025)
checked on 2026's live archived games (out of sample). Event A: favourite covers the archived line; B: over.
With ~50% marginals, the Gaussian-copula joint P(A and B) = 1/4 + asin(rho)/(2*pi). Compare observed
P(both) with the table's implied value and with independence (rho=0); implied 2026 rho = sin(2*pi*(p11-1/4))."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, numpy as np, pandas as pd
B=REPOS+'/fb-value-board/'
W=WORK+'/A-football-games/'
def bucket(s): s=abs(s); return '0-3' if s<=3 else '3.5-7' if s<=7 else '7.5+'
def cfbb(s): s=abs(s); return '0-3' if s<=3 else '3.5-7' if s<=7 else '7.5-13' if s<=13 else '13.5-20.5' if s<=20.5 else '21+'
for lg,corr,bf in [('NFL','data/parlay_corr.json',bucket),('CFB','data/cfb/parlay_corr.json',cfbb)]:
    C=json.load(open(B+corr))['pairs']
    g=pd.read_csv(W+f'{lg}_archive_games.csv')
    fav_home=g.mkt_s>=0
    ats=np.where(fav_home,g.hm-g.mkt_s,-(g.hm)-(-g.mkt_s))  # favourite's margin minus spread
    ou=g.tot-g.mkt_t
    ok=(ats!=0)&(ou!=0)&(g.mkt_s!=0)
    x=pd.DataFrame({'A':ats[ok]>0,'Bv':ou[ok]>0,'b':[bf(s) for s in g.mkt_s[ok]]})
    print(f'== {lg}: {len(x)} games')
    tot_obs=[];tot_tab=[]
    for b,y in x.groupby('b'):
        r=C.get(f'gg|fav|over|{b}',[0,0])[0]
        p11=(y.A&y.Bv).mean(); se=np.sqrt(p11*(1-p11)/len(y))
        print(f'  {b:10s} n={len(y):3d} obs P(both) {p11:.3f} ± {se:.3f} | table rho {r:+.3f} -> {0.25+np.arcsin(r)/(2*np.pi):.3f} | indep 0.250 | implied 2026 rho {np.sin(2*np.pi*(p11-0.25)):+.2f}')
