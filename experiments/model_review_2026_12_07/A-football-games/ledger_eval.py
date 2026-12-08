"""Live 2026 ledger (every flagged game-line bet at the price first flagged, graded vs the close).
CLV (EV at the closing no-vig chance, share of stake), ROI (units per 1-unit bet, flat), by league/tier/market,
for rows Ryan could bet (DraftKings/FanDuel/Kalshi) and all counted rows. Also the Best Bets record."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import pandas as pd, numpy as np
D=REPOS+'/fb-value-board/data/'
MY={'draftkings','fanduel','kalshi'}
def stat(s):
    s=pd.to_numeric(s,errors='coerce').dropna()
    if len(s)<2: return f'n={len(s)}'
    return f'{s.mean():+.4f} ± {s.std(ddof=1)/np.sqrt(len(s)):.4f} (n={len(s)}, t={s.mean()/(s.std(ddof=1)/np.sqrt(len(s))):+.1f})'
def load(led,res,status=None):
    a=pd.read_csv(D+led); b=pd.read_csv(D+res)
    x=a.merge(b,on='row_id',how='left')
    x['tier']=x['tier'].fillna('model')
    x.loc[(x.tier=='price')&(x.anchor.astype(str).str.lower()=='consensus'),'tier']='price_cons'
    x=x[x.book.astype(str).str.lower()!='consensus']
    return x
for lg,led,res in [('NFL','ledger.csv','ledger_results.csv'),('CFB','cfb/ledger.csv','cfb/ledger_results.csv')]:
    x=load(led,res)
    g=x[x.result.isin(['W','L','P'])]
    print(f'==== {lg} ledger: {len(x)} counted rows, {len(g)} graded, flagged {x.flagged_at.min()} .. {x.flagged_at.max()}')
    for nm,sub in [('all books',g),('DK/FD/Kalshi',g[g.book.str.lower().isin(MY)])]:
        print(f' [{nm}] CLV {stat(sub.clv)} | ROI/unit {stat(sub.units)} | W-L-P {(sub.result=="W").sum()}-{(sub.result=="L").sum()}-{(sub.result=="P").sum()} | claimed EV {sub.ev.mean():+.4f}')
        for k,y in sub.groupby('tier'):
            print(f'    tier {k:11s} CLV {stat(y.clv)} | ROI {stat(y.units)} | claimed EV {y.ev.mean():+.4f} | staked rows {(y.stake>0).sum()}')
        for k,y in sub.groupby('market'):
            print(f'    mkt  {k:11s} CLV {stat(y.clv)} | ROI {stat(y.units)}')
        # staked-weighted return
        st=sub[sub.stake>0]
        if len(st): print(f'    staked rows {len(st)}: stake-weighted return {(st.stake*st.units).sum()/st.stake.sum():+.4f}, CLV {stat(st.clv)}')
    # calibration on flagged bets: model prob implied by ev and odds vs close_prob (no pushes)
    def dec(o): o=float(o); return 1+ (o/100 if o>0 else 100/-o)
    h=g[g.result.isin(['W','L'])&g.close_prob.notna()&g.market.isin(['Spread','Total','Moneyline'])].copy()
    h['p']=[(1+e)/dec(o) for e,o in zip(h.ev,h.odds_net)]
    h['y']=(h.result=='W').astype(float)
    bp=(h.p-h.y)**2; bc=(h.close_prob-h.y)**2
    d=bp-bc
    print(f'  flagged-bet calibration (n={len(h)}): mean model p {h.p.mean():.3f}, close p {h.close_prob.mean():.3f}, win rate {h.y.mean():.3f}; Brier model {bp.mean():.4f} close {bc.mean():.4f} diff {d.mean():+.4f} ± {d.std(ddof=1)/np.sqrt(len(d)):.4f}')
    h.to_csv(WORK+f'/A-football-games/{lg}_ledger_graded.csv',index=False)
