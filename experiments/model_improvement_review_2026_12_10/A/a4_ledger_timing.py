"""A4: live ledgers, price tier (and all tiers): claimed EV vs CLV by hours between flag and kickoff, and by book.
SE clustered by game."""
import os, numpy as np, pandas as pd
R = os.environ.get('REVIEW_REPOS', '/home/claude') + '/fb-value-board/data/'
def se(v, g):
    v = np.asarray(v, float); n = len(v)
    if n < 3: return np.nan
    s = pd.Series(v - v.mean()).groupby(np.asarray(g)).sum(); k = len(s)
    return float(np.sqrt((s**2).sum() * k / (k - 1)) / n)
def line(name, x):
    x = x.dropna(subset=['clv'])
    if len(x) < 3: return
    print(f'{name:46s} n={len(x):4d} claimed {x.ev.mean()*100:5.2f}%  CLV {x.clv.mean()*100:+6.2f}% ±{se(x.clv,x.game_id)*100:4.2f}  ret {x.units.mean()*100:+6.1f}% ±{se(x.units,x.game_id)*100:4.1f}')
A = []
for lg, p in (('nfl', ''), ('cfb', 'cfb/')):
    L = pd.read_csv(R + p + 'ledger.csv'); Rr = pd.read_csv(R + p + 'ledger_results.csv')
    d = L.merge(Rr, on='row_id'); d = d[d.result.isin(['W', 'L', 'P'])].copy(); d['lg'] = lg
    A.append(d)
d = pd.concat(A, ignore_index=True)
d = d[d.book != 'consensus']
d = d[~((d.tier == 'price') & (d.anchor.astype(str).str.lower() == 'consensus'))]   # price_cons: not 'price beats Pinnacle' (ledger.summary)
d['hrs'] = (pd.to_datetime(d.kickoff, utc=True) - pd.to_datetime(d.flagged_at, utc=True)).dt.total_seconds() / 3600
d['hb'] = pd.cut(d.hrs, [-1, 6, 24, 72, 1e4], labels=['<6h', '6-24h', '1-3d', '3d+'])
for lg in ('nfl', 'cfb', 'both'):
    x = d if lg == 'both' else d[d.lg == lg]
    print('=====', lg)
    line('all bettable (no consensus)', x)
    line('price tier', x[x.tier == 'price'])
    for h, y in x[x.tier == 'price'].groupby('hb', observed=True): line(f'price tier flagged {h} before', y)
    for b, y in x[x.tier == 'price'].groupby('book'): line(f'price tier {b}', y)
    for h, y in x.groupby('hb', observed=True): line(f'all tiers flagged {h} before', y)
    line('DK+FD only', x[x.book.isin(['draftkings', 'fanduel'])])
    line('Kalshi only', x[x.book == 'kalshi']); line('BetMGM only', x[x.book == 'betmgm'])
    for m, y in x[x.book == 'kalshi'].groupby('market'): line(f'Kalshi {m}', y)
