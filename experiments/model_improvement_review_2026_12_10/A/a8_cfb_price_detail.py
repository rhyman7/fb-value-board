"""A8: live CFB + NFL ledger price tier: CLV by claimed-EV bucket and book; and Pinnacle's own move from flag to
close (ledger_discovery `disc`: CLV at close minus EV at flag vs Pinnacle). SE clustered by game."""
import os, numpy as np, pandas as pd
R = os.environ.get('REVIEW_REPOS', '/home/claude') + '/fb-value-board/data/'
def se(v, g):
    v = np.asarray(v, float); n = len(v)
    if n < 3: return np.nan
    s = pd.Series(v - v.mean()).groupby(np.asarray(g)).sum(); k = len(s)
    return float(np.sqrt((s**2).sum() * k / (k - 1)) / n)
for lg, p in (('nfl', ''), ('cfb', 'cfb/')):
    L = pd.read_csv(R + p + 'ledger.csv'); Rr = pd.read_csv(R + p + 'ledger_results.csv'); D = pd.read_csv(R + p + 'ledger_discovery.csv')
    x = L.merge(Rr, on='row_id').merge(D[['row_id', 'flag_prob', 'disc']], on='row_id', how='left')
    x = x[x.anchor.astype(str).str.lower() != 'consensus']
    x = x[x.result.isin(['W', 'L', 'P']) & (x.tier == 'price') & x.book.isin(['draftkings', 'fanduel', 'kalshi'])].dropna(subset=['clv'])
    x['eb'] = pd.cut(x.ev, [-1, .02, .04, .08, 1], labels=['<2%', '2-4%', '4-8%', '8%+'])
    print('=====', lg)
    for (b, e), y in x.groupby(['book', 'eb'], observed=True):
        if len(y) < 5: continue
        dd = y.dropna(subset=['disc'])
        print(f'{b:10s} claimed {e:5s} n={len(y):4d} claimed {y.ev.mean()*100:5.2f}%  CLV {y.clv.mean()*100:+6.2f}% ±{se(y.clv,y.game_id)*100:4.2f}  Pinnacle move vs us {dd.disc.mean()*100:+6.2f}% (n={len(dd)})  ret {y.units.mean()*100:+6.1f}% ±{se(y.units,y.game_id)*100:4.1f}')
    for (b, m), y in x.groupby(['book', 'market']):
        print(f'{b:10s} {m:10s} n={len(y):4d} claimed {y.ev.mean()*100:5.2f}%  CLV {y.clv.mean()*100:+6.2f}% ±{se(y.clv,y.game_id)*100:4.2f}')
