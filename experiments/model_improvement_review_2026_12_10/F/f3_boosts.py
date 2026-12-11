"""F3: Where a profit boost is worth most, for $10 hand bets at DK/FD.
(a) Market quotes (fb-value-board/data/market/{nfl,cfb}_2026-1[12].csv), last snapshot within 6 h of kickoff,
    DK and FD sides with a Pinnacle quote at the same line. Fair = Pinnacle proportional no-vig.
    EV per $1 at the better of DK/FD with a profit boost b: q*(1+(D-1)(1+b)) - 1. By price band and market.
    Also 2- and 3-leg different-game parlays built by pairing random sides from different events in the same
    window at the same book (independent legs; book parlay price = product of leg decimals, as DK/FD price
    different-game parlays). Seeded.
(b) Parlays record (data/parlays/{nfl,cfb}_log.csv + _results.csv): realised units per kind (leg, p2, p3)
    flat and with a 25% / 50% profit boost on the win (units*(1+b) when W). SE clustered by week.
"""
import os, glob, pandas as pd, numpy as np
R = os.environ.get('REVIEW_REPOS', '/home/claude')
M = R + '/fb-value-board/data/market/'; P = R + '/fb-value-board/data/parlays/'
def ip(o): o = np.asarray(o, float); return np.where(o > 0, 100/(o+100), -o/(-o+100))
def cl(v, g):
    d = pd.DataFrame({'v': pd.to_numeric(v, errors='coerce'), 'g': g}).dropna()
    if len(d) < 5: return f'n={len(d)}'
    m = d.v.mean(); s = d.groupby('g').v.apply(lambda x: (x-m).sum()); G = len(s)
    se = np.sqrt((s**2).sum()*G/(G-1))/len(d)
    return f'{m:+.4f} ± {se:.4f} (n={len(d)}, g={G})'
B = [0.0, 0.25, 0.50, 1.00]
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(M+'nfl_2026-1[12].csv') + glob.glob(M+'cfb_2026-1[12].csv'))])
d = d[d.price.notna() & (d.price.abs() >= 100)].copy(); d['line'] = d.line.fillna(-999); d['p'] = ip(d.price)
key = ['snapshot', 'league', 'event_id', 'commence', 'market', 'side', 'line']
w = d.pivot_table(index=key, columns='book', values='price', aggfunc='first').reset_index()
pin = d[d.book == 'pinnacle'][key + ['p']].copy()
opp = {'home': 'away', 'away': 'home', 'over': 'under', 'under': 'over'}
pin2 = pin.copy(); pin2['side'] = pin2.side.map(opp); pin2['line'] = np.where(pin2.market == 'spreads', -pin2.line, pin2.line)
pin = pin.merge(pin2[key + ['p']].rename(columns={'p': 'po'}), on=key)
pin['q'] = pin.p/(pin.p+pin.po)
import sys
if '--power' in sys.argv:   # power no-vig (gives longshots less): solve p^k + po^k = 1
    from scipy.optimize import brentq
    pin['q'] = [pa**brentq(lambda k: pa**k + pb**k - 1, 0.5, 3) for pa, pb in zip(pin.p, pin.po)]
    print('(power no-vig)')
w = w.merge(pin[key + ['q']], on=key).dropna(subset=['q'])
w['ko'] = pd.to_datetime(w.commence, utc=True); w['snap'] = pd.to_datetime(w.snapshot).dt.tz_localize('UTC')
w['hrs'] = (w.ko - w.snap).dt.total_seconds()/3600
w = w[(w.hrs > 0) & (w.hrs <= 6)].sort_values('snap').groupby(['event_id', 'market', 'side', 'line']).tail(1)
dec = lambda o: np.where(o > 0, 1 + o/100, 1 + 100/np.abs(o))
w['Ddk'] = np.where(w.draftkings.notna(), dec(w.draftkings.fillna(-110)), np.nan)
w['Dfd'] = np.where(w.fanduel.notna(), dec(w.fanduel.fillna(-110)), np.nan)
w['D'] = w[['Ddk', 'Dfd']].max(axis=1)
w = w.dropna(subset=['D'])
w['am'] = np.where(w.D >= 2, (w.D-1)*100, -100/(w.D-1))
w['band'] = pd.cut(w.am, [-100000, -250, -150, -105, 105, 150, 250, 500, 100000],
                   labels=['<=-250', '-250..-150', '-150..-105', '-105..+105', '+105..+150', '+150..+250', '+250..+500', '>+500'])
print(f'== (a) straight sides at better of DK/FD, last quote within 6h of kickoff: n={len(w)}, events={w.event_id.nunique()}')
def evb(q, D, b): return q*(1+(D-1)*(1+b)) - 1
for k, y in w.groupby('band', observed=True):
    print(f'  {str(k):12s} ' + ' | '.join(f'boost {int(b*100):3d}%: {cl(evb(y.q, y.D, b), y.event_id)}' for b in B))
for k, y in w.groupby('market'):
    print(f'  mkt {k:8s} ' + ' | '.join(f'boost {int(b*100):3d}%: {cl(evb(y.q, y.D, b), y.event_id)}' for b in B))
# simulated different-game parlays, same book, independent legs (q multiply, D multiply)
rng = np.random.default_rng(20261210)
for bk, col in [('draftkings', 'Ddk'), ('fanduel', 'Dfd')]:
    z = w.dropna(subset=[col]); z = z[(z[col] >= 1.4) & (z[col] <= 3.0)]   # legs between about -250 and +200
    ev_ids = z.event_id.values
    for nleg in [2, 3]:
        out = {b: [] for b in B}; snaps = []
        for _ in range(20000):
            idx = rng.choice(len(z), nleg, replace=False)
            if len(set(ev_ids[idx])) < nleg: continue
            q = np.prod(z.q.values[idx]); D = np.prod(z[col].values[idx])
            for b in B: out[b].append(evb(q, D, b))
        print(f'  {bk} {nleg}-leg different-game parlays (legs -250..+200), n={len(out[0.0])}: ' +
              ' | '.join(f'boost {int(b*100)}%: mean EV {np.mean(out[b]):+.4f}' for b in B))
print('== (b) Parlays record, realised units per 1 staked, flat and with a profit boost on wins')
for lg in ['nfl', 'cfb']:
    a = pd.read_csv(P+f'{lg}_log.csv'); r = pd.read_csv(P+f'{lg}_results.csv')
    x = a.merge(r[['key', 'result', 'units']], on='key')
    x = x[x.result.isin(['W', 'L', 'P'])]
    for kind, y in x.groupby('kind'):
        imp = ip(y.price)
        print(f'  {lg} {kind:4s} n={len(y)} hit {np.mean(y.result=="W"):.3f} vs logged chance {y.chance.mean():.3f}, book implied {imp.mean():.3f} | ' +
              ' | '.join(f'boost {int(b*100)}%: {cl(np.where(y.result=="W", y.units*(1+b), y.units), y.week)}' for b in [0, 0.25, 0.5]))
