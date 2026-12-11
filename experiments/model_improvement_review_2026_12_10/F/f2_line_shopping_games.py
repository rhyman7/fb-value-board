"""F2: Line shopping on football game lines, DK vs FD vs Kalshi (taker fee), Nov 1 - Dec 10, 2026.
Reads fb-value-board/data/market/{nfl,cfb}_2026-1[12].csv (every stored snapshot of book quotes). Read-only.
Unit: one (snapshot, event, market, side, line) quote where DK, FD and Kalshi all quote the same line.
Kalshi price net of the taker fee 7% x p x (1-p) (odds.kalshi_effective_odds). Prices compared in implied
probability points (cents per $1 payout). Pinnacle fair = proportional no-vig of its two sides at the same line
(only where Pinnacle quotes that line). Clustered by event.
Two windows: every snapshot; and the last snapshot within 6 h before kickoff (bet-time proxy).
"""
import os, glob, pandas as pd, numpy as np
R = os.environ.get('REVIEW_REPOS', '/home/claude')
M = R + '/fb-value-board/data/market/'
def ip(o): o = np.asarray(o, float); return np.where(o > 0, 100/(o+100), -o/(-o+100))
def cl(v, g):
    d = pd.DataFrame({'v': pd.to_numeric(v, errors='coerce'), 'g': g}).dropna()
    if len(d) < 5: return f'n={len(d)}'
    m = d.v.mean(); s = d.groupby('g').v.apply(lambda x: (x-m).sum()); G = len(s)
    se = np.sqrt((s**2).sum()*G/(G-1))/len(d)
    return f'{m:+.4f} ± {se:.4f} (n={len(d)}, ev={G})'
fr = []
for f in sorted(glob.glob(M+'nfl_2026-1[12].csv') + glob.glob(M+'cfb_2026-1[12].csv')):
    fr.append(pd.read_csv(f))
d = pd.concat(fr)
d = d[d.price.notna()].copy()
d['line'] = d.line.fillna(-999)
d['p'] = ip(d.price)
k = d.book == 'kalshi'
d.loc[k, 'p'] = d.loc[k, 'p'] + 0.07*d.loc[k, 'p']*(1-d.loc[k, 'p'])
key = ['snapshot', 'league', 'event_id', 'commence', 'market', 'side', 'line']
w = d.pivot_table(index=key, columns='book', values='p', aggfunc='first').reset_index()
# Pinnacle fair: pair each side with its opposite at the same |line|
pin = d[d.book == 'pinnacle'][key + ['p']].copy()
pin['aline'] = np.where(pin.market == 'spreads', -pin.line, pin.line)   # spreads: the other side's line is -line
opp = {'home': 'away', 'away': 'home', 'Over': 'Under', 'Under': 'Over', 'over': 'under', 'under': 'over'}
pin2 = pin.copy(); pin2['side'] = pin2.side.map(opp); pin2['line'] = pin2.aline
pin = pin.merge(pin2[key + ['p']].rename(columns={'p': 'po'}), on=key, how='left')
pin['fair'] = pin.p/(pin.p+pin.po)
w = w.merge(pin[key + ['fair']], on=key, how='left')
w = w.dropna(subset=['draftkings', 'fanduel', 'kalshi']).copy()
w['ko'] = pd.to_datetime(w.commence, utc=True); w['snap'] = pd.to_datetime(w.snapshot).dt.tz_localize('UTC')
w['hrs'] = (w.ko - w.snap).dt.total_seconds()/3600
w = w[w.hrs > 0]
w['best3'] = w[['draftkings', 'fanduel', 'kalshi']].min(axis=1)
w['best2'] = w[['draftkings', 'fanduel']].min(axis=1)
late = w[w.hrs <= 6].sort_values('snap').groupby(['event_id', 'market', 'side', 'line']).tail(1)
for lab, x in [('all snapshots', w), ('last snapshot within 6h of kickoff', late)]:
    print(f'===== {lab}: quotes {len(x)}, events {x.event_id.nunique()}')
    for lg, y in [('both', x)] + list(x.groupby('league')):
        print(f' [{lg}] n={len(y)}')
        b = y[['draftkings', 'fanduel', 'kalshi']].values; mn = b.min(axis=1)
        uniq = (b == mn[:, None]).sum(axis=1) == 1
        for i, bk in enumerate(['draftkings', 'fanduel', 'kalshi']):
            print(f'   {bk:10s} strictly best {np.mean(uniq & (b[:, i] == mn)):.3f} | cost of using only it vs best-of-3 (prob pts) {cl(y[bk]-y.best3, y.event_id)}')
        print(f'   best-of-DK/FD vs best-of-3: Kalshi adds {cl(y.best2-y.best3, y.event_id)}; share where Kalshi strictly improves {np.mean(y.kalshi < y.best2):.3f}')
        for m, z in y.groupby('market'):
            print(f'   mkt {m:8s} n={len(z)} DK cost {cl(z.draftkings-z.best3, z.event_id)} FD cost {cl(z.fanduel-z.best3, z.event_id)} Kalshi adds {cl(z.best2-z.best3, z.event_id)}')
        z = y.dropna(subset=['fair'])
        for bk in ['draftkings', 'fanduel', 'kalshi', 'best2', 'best3']:
            ev = z.fair/z[bk] - 1
            print(f'   EV vs Pinnacle no-vig at {bk:10s}: mean {cl(ev, z.event_id)}; share > 0: {np.mean(ev > 0):.3f}; share > +2%: {np.mean(ev > 0.02):.3f}')
