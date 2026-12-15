"""A5: Prop Ladder Pinnacle copy (data/pin_plays_log.json): every logged play priced off Pinnacle's no-vig line,
split by sport, book, rung position vs Pinnacle's line, price, edge. ROI per $1 and Pinnacle CLV (implied-prob
points, only where the rung is Pinnacle's line), SE clustered by game. Kalshi first_odds have no fee in them;
a fee-adjusted ROI is shown too (taker fee 0.07 p(1-p) per contract)."""
import json, os, numpy as np, pandas as pd
R = os.environ.get('REVIEW_REPOS', '/home/claude')
d = pd.DataFrame(json.load(open(f'{R}/prop-ladder/data/pin_plays_log.json')).values())
d = d[d.result.isin(['win', 'loss'])].copy()
def dec(a): a = np.asarray(a, float); return np.where(a > 0, 1 + a / 100, 1 + 100 / np.abs(a))
d['dec'] = dec(d.first_odds); d['imp'] = 1 / d.dec
d['ret'] = np.where(d.result == 'win', d.dec - 1, -1.0)
# Kalshi: buying at price p costs p + fee, payout 1
fee = 0.07 * d.imp * (1 - d.imp)
d['dec_net'] = np.where(d.book == 'ka', 1 / (d.imp + fee), d.dec)
d['ret_net'] = np.where(d.result == 'win', d.dec_net - 1, -1.0)
d['pclv'] = np.where(d.pin_l.astype(float) == d.line.astype(float), np.where(d.side == 'o', d.pin_p, 1 - d.pin_p) - d.imp, np.nan)
d['date'] = pd.to_datetime(d.start).dt.date
# rung position: distance of rung from Pinnacle's line, toward the side's easy direction (+ = easier than main)
d['pos'] = np.where(d.side == 'o', d.pin_l.astype(float) - d.line.astype(float), d.line.astype(float) - d.pin_l.astype(float))
def se(v, g):
    v = np.asarray(v, float); n = len(v)
    if n < 3: return np.nan
    s = pd.Series(v - v.mean()).groupby(np.asarray(g)).sum(); k = len(s)
    return float(np.sqrt((s**2).sum() * k / (k - 1)) / n)
def line(name, x):
    if len(x) < 30: return
    c = x.dropna(subset=['pclv'])
    pc = f'pCLV {c.pclv.mean()*100:+5.2f}±{se(c.pclv,c.game)*100:4.2f} (n={len(c)})' if len(c) >= 30 else ''
    print(f'{name:40s} n={len(x):6d} games={x.game.nunique():4d} ret {x.ret_net.mean()*100:+6.2f}% ±{se(x.ret_net,x.game)*100:4.2f}  {pc}')
print('dates', d.date.min(), d.date.max())
line('ALL', d)
for s, x in d.groupby('sport'):
    line(f'{s}', x)
    for b, y in x.groupby('book'): line(f'{s} {b}', y)
    x = x.assign(pb=pd.cut(x.imp, [0, .2, .35, .5, .65, .8, 1.0], labels=['<20%', '20-35', '35-50', '50-65', '65-80', '80%+']))
    for b, y in x.groupby('pb', observed=True): line(f'{s} implied {b}', y)
    x = x.assign(rb=pd.cut(x.pos, [-1e3, -0.01, 0.01, 1e3], labels=['harder than Pin line', 'AT Pin line', 'easier (low rung)']))
    for b, y in x.groupby('rb', observed=True): line(f'{s} rung {b}', y)
    for b, y in x.groupby('side'): line(f'{s} side {b}', y)
    x = x.assign(eb=pd.cut(x.first_edge, [0, .02, .05, .1, 1], labels=['0-2pt', '2-5pt', '5-10pt', '10pt+']))
    for b, y in x.groupby('eb', observed=True): line(f'{s} edge {b}', y)
print('--- book x rung position (fee-adjusted return)')
d['rb'] = pd.cut(d.pos, [-1e3, -0.01, 0.01, 1e3], labels=['harder', 'at Pin line', 'low rung'])
d['pb'] = pd.cut(d.imp, [0, .5, .65, .8, 1.0], labels=['<50%', '50-65', '65-80', '80%+'])
for (s, r, b), y in d[d.sport.isin(['NBA', 'NFL'])].groupby(['sport', 'rb', 'book'], observed=True): line(f'{s} {r} {b}', y)
for (s, r, b), y in d[d.sport.isin(['NBA', 'NFL']) & (d.rb == 'low rung')].groupby(['sport', 'pb', 'book'], observed=True): line(f'{s} low rung {r} {b}', y)
