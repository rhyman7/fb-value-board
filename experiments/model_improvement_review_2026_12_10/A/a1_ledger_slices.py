"""A1: live game-line ledgers (NFL + CFB, Oct 30 - Dec 10 2026) sliced by market, tier, book, segment.
CLV = ledger's clv (EV of price at Pinnacle's close no-vig). SE clustered by game. Read-only."""
import pandas as pd, numpy as np, os
R=os.environ.get('REVIEW_REPOS','/home/claude')
def cl(df,col):
    d=df.dropna(subset=[col]); 
    if len(d)<2: return (len(d),np.nan,np.nan)
    g=d.groupby('game_id')[col].sum(); n=len(d); m=d[col].mean()
    k=len(g); res=d[col]-m; gs=res.groupby(d.game_id).sum()
    se=np.sqrt((gs**2).sum())/n*np.sqrt(k/(k-1)) if k>1 else np.nan
    return (n,m,se)
out=[]
for lg,p in [('nfl','data/'),('cfb','data/cfb/')]:
    L=pd.read_csv(f'{R}/fb-value-board/{p}ledger.csv'); Rr=pd.read_csv(f'{R}/fb-value-board/{p}ledger_results.csv')
    d=L.merge(Rr,on='row_id'); d=d[d.result.isin(['W','L','P'])]; d=d[d.book!='consensus']; d=d[~((d.tier=='price')&(d.anchor.astype(str).str.lower()=='consensus'))]
    d['abs_spread']=d.anchor_spread.abs()
    def show(name,df):
        a=cl(df,'clv'); b=cl(df,'units')
        print(f'{lg:4s} {name:38s} n={a[0]:4d} CLV {a[1]*100:+6.2f}% ±{a[2]*100:4.2f}  ROI {b[1]*100:+6.1f}% ±{b[2]*100:4.1f}')
    show('ALL',d)
    for c in ['market','tier','book']:
        for v,g in d.groupby(c): show(f'{c}={v}',g)
    for (m,t),g in d.groupby(['market','tier']): show(f'{m}/{t}',g)
    show('spread |anchor|>=10',d[d.abs_spread>=10]); show('spread |anchor|<10',d[d.abs_spread<10])
    show('total anchor<=45',d[d.anchor_total<=45]); show('total anchor>45',d[d.anchor_total>45])
    show('week<=11',d[d.week<=11]); show('week>=12',d[d.week>=12])
