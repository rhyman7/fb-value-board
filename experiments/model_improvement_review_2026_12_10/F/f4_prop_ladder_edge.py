"""F4: Prop Ladder: does a bigger claimed edge mean a bigger real edge? Which books/prices/sports to skip?
Reads prop-ladder/data/plays_log.json (graded plays, $10 flat at the first price; profit in $). Read-only.
Claimed edge = first_edge. Realised: ROI = profit/10; CLV vs Pinnacle close = pin_p(side) * dec(first_odds) - 1 where
line == pin_l (as review p13_v2.py). SE clustered by game. Only books dk, fd, ka (Ryan's) unless noted.
"""
import os, json, numpy as np, pandas as pd
R = os.environ.get('REVIEW_REPOS', '/home/claude')
d = pd.DataFrame(json.load(open(R + '/prop-ladder/data/plays_log.json')).values())
d = d[d.status == 'graded'].copy()
def dec(a): a = float(a); return 1 + a/100 if a > 0 else 1 + 100/-a
def cl(v, g):
    x = pd.DataFrame({'v': pd.to_numeric(v, errors='coerce'), 'g': g}).dropna()
    if len(x) < 5: return f'n={len(x)}'
    m = x.v.mean(); s = x.groupby('g').v.apply(lambda y: (y-m).sum()); G = len(s)
    se = np.sqrt((s**2).sum()*G/(G-1))/len(x)
    return f'{m:+.4f} ± {se:.4f} (n={len(x)}, g={G})'
d['roi'] = d.profit/10
d['D'] = d.first_odds.map(dec)
ps = np.where(d.side == 'o', d.pin_p, 1 - d.pin_p)
d['clv'] = np.where((d.line == d.pin_l) & d.pin_p.notna(), ps*d.D - 1, np.nan)
print('books:', d.book.value_counts().to_dict())
my = d[d.book.isin(['dk', 'fd', 'ka'])].copy()
print(f'== DK/FD/Kalshi graded plays n={len(my)}; first_seen {my.first_seen.min()[:10]}..{my.first_seen.max()[:10]}')
my['eb'] = pd.cut(my.first_edge, [-1, 0.02, 0.04, 0.07, 0.10, 0.15, 9])
my['pb'] = pd.cut(my.first_odds, [-100000, -300, -150, -105, 105, 200, 500, 100000])
def show(by, x=my):
    for k, y in x.groupby(by, observed=True):
        print(f'  {str(k):28s} claimed {y.first_edge.mean():+.4f} | ROI {cl(y.roi, y.game)} | CLV {cl(y.clv, y.game)}')
print('== by claimed edge'); show('eb')
print('== by price'); show('pb')
print('== by book'); show('book')
print('== by sport'); show('sport')
print('== by sport x claimed edge'); show(['sport', 'eb'])
x = my.dropna(subset=['clv'])
X = np.c_[np.ones(len(x)), x.first_edge]; b = np.linalg.lstsq(X, x.clv, rcond=None)[0]
print(f'== OLS clv ~ claimed edge (point, unclustered): intercept {b[0]:+.4f}, slope {b[1]:+.3f}, n={len(x)}')
X = np.c_[np.ones(len(my)), my.first_edge]; b = np.linalg.lstsq(X, my.roi, rcond=None)[0]
print(f'== OLS roi ~ claimed edge (point, unclustered): intercept {b[0]:+.4f}, slope {b[1]:+.3f}, n={len(my)}')
print('== claimed edge thresholds (DK/FD/Kalshi)')
for t in [0.02, 0.03, 0.04, 0.05]:
    y = my[my.first_edge > t]; z = my[my.first_edge <= t]
    print(f'  edge > {t:.2f}: ROI {cl(y.roi, y.game)} | edge <= {t:.2f}: ROI {cl(z.roi, z.game)}')
y = my[my.first_edge > 0.04]
print('== edge > 4% by price'); show('pb', y)
print('== edge > 4% by book'); show('book', y)
print('== edge > 4% by side'); show('side', y)
print('== edge > 4% by day first seen'); show(y.first_seen.str[:10], y)
