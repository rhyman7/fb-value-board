"""Live ledger (data/ledger*.csv, data/cfb/ledger*.csv): counted rows (book != consensus) graded W/L/P.
CLV through the key-number curve (clv) and raw Pinnacle no-vig CLV (close_novig*dec-1, only moneylines and rows whose
close_line equals the bet line), ROI per unit at the logged book/net price. SE clustered by game.
By market, by tier, DK/FD/Kalshi only, whole season and kickoff >= Dec 3. Also: does any moneyline close_line remain?"""
import os, pandas as pd, numpy as np
D=os.environ.get('REVIEW_REPOS',os.path.expanduser('~/rhyman7'))+'/fb-value-board/data/'
MY={'draftkings','fanduel','kalshi'}
def dec(o): o=float(o); return 1+o/100 if o>0 else 1+100/-o
def cl(v,g):
    d=pd.DataFrame({'v':pd.to_numeric(v,errors='coerce'),'g':g}).dropna()
    if len(d)<2: return f'n={len(d)}'
    m=d.v.mean(); s=d.groupby('g').v.apply(lambda x:(x-m).sum()); G=len(s)
    se=np.sqrt((s**2).sum()*G/(G-1))/len(d)
    return f'{m:+.4f} ± {se:.4f} (n={len(d)}, g={G}, t={m/se:+.1f})'
for lg,pre in [('NFL',''),('CFB','cfb/')]:
    a=pd.read_csv(D+pre+'ledger.csv'); b=pd.read_csv(D+pre+'ledger_results.csv')
    print(f'== {lg} results rows {len(b)}; close_novig filled {b.close_novig.notna().sum()}; close_book {b.close_book.value_counts(dropna=False).to_dict()}')
    x=a.merge(b,on='row_id',how='inner')
    ml=x[x.market=='Moneyline']; print(f'   moneyline rows {len(ml)}, with close_line non-blank: {ml.close_line.notna().sum()}')
    x=x[x.book.astype(str).str.lower()!='consensus']
    x.loc[(x.tier=='price')&(x.anchor.astype(str).str.lower()=='consensus'),'tier']='price_cons'
    x=x[x.result.isin(['W','L','P'])&x.market.isin(['Spread','Total','Moneyline'])].copy()
    x['ko']=pd.to_datetime(x.kickoff,utc=True)
    cl_b=np.where((x.market=='Spread')&(x.side=='home'),-x.close_line,x.close_line)  # close_line is home-margin oriented for spreads
    same=(x.market=='Moneyline')|(np.abs(cl_b-x.line)<1e-9)
    x['clv_raw']=np.where(same&x.close_novig.notna(), x.close_novig*x.odds_net.map(dec)-1, np.nan)
    for lab,s0 in [('season',x),('since Dec 3',x[x.ko>=pd.Timestamp('2026-12-03',tz='UTC')])]:
        for bk,s in [('all books',s0),('DK/FD/Kalshi',s0[s0.book.str.lower().isin(MY)])]:
            print(f' [{lab}][{bk}] n={len(s)} CLV curve {cl(s.clv,s.game_id)} | CLV raw {cl(s.clv_raw,s.game_id)} | ROI {cl(s.units,s.game_id)}')
            if lab=='season' and bk=='DK/FD/Kalshi':
                for k,y in s.groupby('market'): print(f'     mkt {k:9s} CLV curve {cl(y.clv,y.game_id)} | raw {cl(y.clv_raw,y.game_id)} | ROI {cl(y.units,y.game_id)}')
                for k,y in s.groupby('tier'): print(f'     tier {k:10s} CLV curve {cl(y.clv,y.game_id)} | raw {cl(y.clv_raw,y.game_id)} | ROI {cl(y.units,y.game_id)}')
                for k,y in s.groupby(s.book.str.lower()): print(f'     book {k:10s} CLV curve {cl(y.clv,y.game_id)} | ROI {cl(y.units,y.game_id)}')
