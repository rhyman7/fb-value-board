"""A3: live market log (data/market/{nfl,cfb}_2026-*.csv, Oct 30 - Dec 10 2026): which book's quotes beat
Pinnacle, and does Pinnacle then move toward them?

For each (event, market, side, line, book) we take the FIRST snapshot at which the book's price beat Pinnacle's
no-vig chance at the SAME snapshot and SAME line by >= T (Kalshi priced as a taker, fee included). CLV = EV of
that price at Pinnacle's last pre-kickoff no-vig at the same line (rows where Pinnacle's close has no quote at
that line are dropped; moneylines always match). Also every book's quote at its first appearance, unselected.
Proportional no-vig on spreads/totals, power on moneylines (as the board). SE clustered by event.
"""
import sys, os, glob, numpy as np, pandas as pd
REPO = os.environ.get('REVIEW_REPOS', '/home/claude') + '/fb-value-board'
sys.path.insert(0, REPO)
from nflmodel import odds as O
W = os.environ.get('REVIEW_WORK', '/home/claude/imprev/work') + '/A'
def dec(a): a = np.asarray(a, float); return np.where(a > 0, 1 + a / 100, 1 + 100 / np.abs(a))
def se(v, g):
    v = np.asarray(v, float); n = len(v)
    if n < 3: return np.nan
    s = pd.Series(v - v.mean()).groupby(np.asarray(g)).sum(); k = len(s)
    return float(np.sqrt((s**2).sum() * k / (k - 1)) / n)
rows = []
for lg in ('nfl', 'cfb'):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{REPO}/data/market/{lg}_2026-*.csv'))], ignore_index=True)
    d = d[d.market.isin(['h2h', 'spreads', 'totals'])]
    d['snap'] = pd.to_datetime(d.snapshot, utc=True); d['ko'] = pd.to_datetime(d.commence, utc=True)
    d = d[d.snap < d.ko].copy(); d['lg'] = lg
    d['line'] = d.line.fillna(0.0)
    # the side's line key: spreads pair home -x with away +x
    d['key'] = np.where(d.market == 'spreads', np.where(d.side == 'home', d.line, -d.line), d.line)
    rows.append(d)
d = pd.concat(rows, ignore_index=True)
P = d[d.book == 'pinnacle']
pp = P.pivot_table(index=['lg', 'event_id', 'snap', 'market', 'key'], columns='side', values='price', aggfunc='last')
def nv(r, m):
    pass
out = []
for m, sides in (('h2h', ('home', 'away')), ('spreads', ('home', 'away')), ('totals', ('over', 'under'))):
    x = pp.xs(m, level='market')[list(sides)].dropna()
    a, b = x[sides[0]].values, x[sides[1]].values
    if m == 'h2h':
        fa = np.array([O.no_vig_power(i, j)[0] for i, j in zip(a, b)])
    else:
        ia, ib = 1 / dec(a), 1 / dec(b); fa = ia / (ia + ib)
    t = pd.DataFrame({sides[0]: fa, sides[1]: 1 - fa}, index=x.index).stack().rename('pin').reset_index()
    t.columns = ['lg', 'event_id', 'snap', 'key', 'side', 'pin']; t['market'] = m; out.append(t)
PIN = pd.concat(out, ignore_index=True)
PIN = PIN.sort_values('snap')
close = PIN.groupby(['lg', 'event_id', 'market', 'key', 'side']).last().reset_index().rename(columns={'pin': 'pin_close', 'snap': 'close_snap'})
R = d[d.book != 'pinnacle'].merge(PIN, on=['lg', 'event_id', 'snap', 'market', 'key', 'side'], how='inner')
R = R.merge(close, on=['lg', 'event_id', 'market', 'key', 'side'], how='inner')
R['dec'] = dec(R.price)
k = R.book.isin(['kalshi', 'polymarket_us'])
pimp = 1 / R.dec
R.loc[k, 'dec'] = 1 / np.clip(pimp[k] + 0.07 * pimp[k] * (1 - pimp[k]), 1e-6, 1)   # taker fee
R['ev'] = R.pin * R.dec - 1; R['clv'] = R.pin_close * R.dec - 1
R['hrs'] = (R.ko - R.snap).dt.total_seconds() / 3600
R['imp'] = 1 / R.dec
R.to_csv(f'{W}/a3_quotes.csv.gz', index=False)
def line(name, x):
    if len(x) < 3: return
    print(f'{name:48s} n={len(x):5d} ev={x.ev.mean()*100:+5.2f}%  CLV {x.clv.mean()*100:+6.2f}% ±{se(x.clv, x.event_id)*100:4.2f}  kept {x.clv.mean()/x.ev.mean()*100 if x.ev.mean()>0 else np.nan:5.0f}%')
for T in (0.0, 0.01, 0.02):
    F = R[R.ev >= T].sort_values('snap').groupby(['lg', 'event_id', 'market', 'key', 'side', 'book']).first().reset_index()
    print(f'===== first time a quote beat Pinnacle by >= {T:.0%}')
    for lg in ('nfl', 'cfb'):
        x = F[F.lg == lg]
        for b, y in x.groupby('book'): line(f'{lg} {b}', y)
        if T == 0.01:
            for (b, m), y in x.groupby(['book', 'market']): line(f'{lg} {b} {m}', y)
            x = x.assign(hb=pd.cut(x.hrs, [0, 3, 24, 72, 1e4], labels=['<3h', '3-24h', '1-3d', '3d+']))
            for (b, h), y in x.groupby(['book', 'hb'], observed=True): line(f'{lg} {b} {h} before kickoff', y)
            xk = x[x.book == 'kalshi'].assign(pb=pd.cut(x.imp, [0, .25, .45, .6, .8, 1], labels=['<25c', '25-45c', '45-60c', '60-80c', '80c+']))
            for pb, y in xk.groupby('pb', observed=True): line(f'{lg} kalshi price {pb}', y)
            xd = x[x.book.isin(['draftkings', 'fanduel'])].assign(pb=pd.cut(x.imp, [0, .25, .45, .6, .8, 1], labels=['<25c', '25-45c', '45-60c', '60-80c', '80c+']))
            for pb, y in xd.groupby('pb', observed=True): line(f'{lg} DK+FD implied {pb}', y)
