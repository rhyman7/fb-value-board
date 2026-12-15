"""F1: Is the flagged edge on the game-line ledgers calibrated?
Reads fb-value-board/data/ledger.csv + ledger_results.csv (NFL) and data/cfb/ (CFB). Read-only.
Counted rows: book in DK/FD/Kalshi, graded W/L/P.
Realised edge measures:
  clv_raw = close_novig(Pinnacle no-vig close of the bet side) * decimal(odds_net) - 1, only moneylines
            and rows whose close line equals the bet line (same as review ledger_v2.py);
  clv     = the ledger's own key-number-curve CLV (all rows);
  units   = ROI per unit at the logged price.
Claimed edge: ev column. SE clustered by game. Buckets by claimed ev, price, book, hours to kickoff.
Also OLS slope of clv_raw on ev (clustered SE): slope 1 = calibrated, 0 = no information.
"""
import os, pandas as pd, numpy as np
R = os.environ.get('REVIEW_REPOS', '/home/claude')
D = R + '/fb-value-board/data/'
MY = {'draftkings', 'fanduel', 'kalshi'}
def dec(o):
    o = float(o); return 1 + o/100 if o > 0 else 1 + 100/-o
def cl(v, g):
    d = pd.DataFrame({'v': pd.to_numeric(v, errors='coerce'), 'g': g}).dropna()
    if len(d) < 5: return f'n={len(d)}'
    m = d.v.mean(); s = d.groupby('g').v.apply(lambda x: (x-m).sum()); G = len(s)
    se = np.sqrt((s**2).sum()*G/(G-1))/len(d)
    return f'{m:+.4f} ± {se:.4f} (n={len(d)}, g={G})'
def slope(x, y, g):
    d = pd.DataFrame({'x': x, 'y': y, 'g': g}).dropna()
    X = np.c_[np.ones(len(d)), d.x.values]; Y = d.y.values
    XtXi = np.linalg.inv(X.T@X); b = XtXi@X.T@Y; e = Y - X@b
    meat = sum(np.outer(X[i].T@e[i], X[i].T@e[i]) for i in [np.where(d.g.values == k)[0] for k in d.g.unique()])
    V = XtXi@meat@XtXi
    return f'intercept {b[0]:+.4f} ± {np.sqrt(V[0,0]):.4f}, slope {b[1]:+.3f} ± {np.sqrt(V[1,1]):.3f} (n={len(d)})'
allx = []
for lg, pre in [('NFL', ''), ('CFB', 'cfb/')]:
    a = pd.read_csv(D+pre+'ledger.csv'); b = pd.read_csv(D+pre+'ledger_results.csv')
    x = a.merge(b, on='row_id')
    x = x[x.book.str.lower().isin(MY) & x.result.isin(['W', 'L', 'P'])].copy()
    cl_b = np.where((x.market == 'Spread') & (x.side == 'home'), -x.close_line, x.close_line)
    same = (x.market == 'Moneyline') | (np.abs(cl_b - x.line) < 1e-9)
    x['clv_raw'] = np.where(same & x.close_novig.notna(), x.close_novig*x.odds_net.map(dec) - 1, np.nan)
    x['lg'] = lg
    x['hrs'] = (pd.to_datetime(x.kickoff, utc=True) - pd.to_datetime(x.flagged_at).dt.tz_localize('UTC')).dt.total_seconds()/3600
    allx.append(x)
x = pd.concat(allx)
x.loc[(x.tier == 'price') & (x.anchor.astype(str).str.lower() == 'consensus'), 'tier'] = 'price_cons'
import sys
if '--current' in sys.argv:   # only kinds still flagged under the Dec 3 rules (drop price rows with no Pinnacle line)
    x = x[x.tier != 'price_cons'].copy(); print('(current rules: price_cons rows dropped)')
x['evb'] = pd.cut(x.ev, [-1, 0, 0.01, 0.02, 0.04, 0.08, 9], labels=['<=0', '0-1%', '1-2%', '2-4%', '4-8%', '8%+'])
x['pb'] = pd.cut(x.odds_net, [-10000, -200, -125, 105, 150, 10000], labels=['<-200', '-200..-125', '-125..+105', '+105..+150', '>+150'])
x['hb'] = pd.cut(x.hrs, [-99, 6, 24, 72, 1000], labels=['<6h', '6-24h', '1-3d', '>3d'])
def show(by):
    for k, y in x.groupby(by, observed=True):
        print(f'  {str(k):32s} claimed ev {y.ev.mean():+.4f} | CLV raw {cl(y.clv_raw, y.game_id)} | CLV curve {cl(y.clv, y.game_id)} | ROI {cl(y.units, y.game_id)}')
print('== All DK/FD/Kalshi ledger rows, NFL+CFB, graded:', len(x))
show('lg')
print('== by claimed EV bucket'); show('evb')
print('== by league x EV bucket'); show(['lg', 'evb'])
print('== by price'); show('pb')
print('== by book'); show(x.book.str.lower())
print('== by market'); show('market')
print('== by hours flagged before kickoff'); show('hb')
print('== by tier'); show('tier')
for lg in ['NFL', 'CFB', None]:
    y = x if lg is None else x[x.lg == lg]
    print(f'== slope clv_raw ~ ev [{lg or "both"}]:', slope(y.ev, y.clv_raw, y.game_id))
    print(f'== slope clv(curve) ~ ev [{lg or "both"}]:', slope(y.ev, y.clv, y.game_id))
print('== by tier x claimed-EV sign'); x['evpos'] = np.where(x.ev > 0, 'ev>0', 'ev<=0'); show(['tier', 'evpos'])
print('== by league x tier x claimed-EV sign'); show(['lg', 'tier', 'evpos'])
print('== threshold split on claimed ev (ev > 0 rows only)')
for t in [0.01, 0.02]:
    lo = x[(x.ev > 0) & (x.ev <= t)]; hi = x[x.ev > t]
    print(f'  0 < ev <= {t}: CLV curve {cl(lo.clv, lo.game_id)} ROI {cl(lo.units, lo.game_id)} | ev > {t}: CLV curve {cl(hi.clv, hi.game_id)} ROI {cl(hi.units, hi.game_id)}')
print('== weekly volume and board stake: median stake', x.stake.median(), 'mean claimed ev', round(x.ev.mean(), 4))
