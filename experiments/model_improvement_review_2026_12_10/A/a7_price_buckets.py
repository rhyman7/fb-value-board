"""A7: from work/A/a3_quotes.csv.gz (live log, every quote matched to Pinnacle at the same snapshot and line):
average EV vs Pinnacle (unselected) and CLV by book and implied-price bucket; moneylines only, both leagues.
Shows where each book is cheapest relative to Pinnacle (favourite-longshot pattern) and whether it holds to the close."""
import os, numpy as np, pandas as pd
W = os.environ.get('REVIEW_WORK', '/home/claude/imprev/work') + '/A'
R = pd.read_csv(f'{W}/a3_quotes.csv.gz')
R = R[R.market == 'h2h']
def se(v, g):
    v = np.asarray(v, float); n = len(v)
    if n < 3: return np.nan
    s = pd.Series(v - v.mean()).groupby(np.asarray(g)).sum(); k = len(s)
    return float(np.sqrt((s**2).sum() * k / (k - 1)) / n)
R['pb'] = pd.cut(R.pin, [0, .15, .3, .45, .55, .7, .85, 1], labels=['<15%', '15-30', '30-45', '45-55', '55-70', '70-85', '85%+'])
# one row per event-side-book: the quote ~24h before kickoff (closest to 24h) to avoid weighting by snapshot count
R['d24'] = (R.hrs - 24).abs()
X = R.sort_values('d24').groupby(['lg', 'event_id', 'side', 'book']).first().reset_index()
print('Unselected moneyline quotes nearest 24h before kickoff: EV vs Pinnacle now | EV vs Pinnacle close')
for b in ('draftkings', 'fanduel', 'kalshi'):
    for pb, y in X[X.book == b].groupby('pb', observed=True):
        if len(y) < 30: continue
        print(f'{b:10s} Pinnacle {pb:6s} n={len(y):4d}  EV now {y.ev.mean()*100:+5.2f}% ±{se(y.ev,y.event_id)*100:4.2f}  EV at close {y.clv.mean()*100:+5.2f}% ±{se(y.clv,y.event_id)*100:4.2f}')
