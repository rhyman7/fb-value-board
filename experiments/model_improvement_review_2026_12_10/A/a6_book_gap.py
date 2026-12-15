"""A6: DK vs FD (and Kalshi vs DK+FD) CLV gap, pooled, with a game-clustered SE of the difference
(the difference of two means, each SE clustered by game; rows of both groups in one game share a cluster
via a stacked regression on a group dummy)."""
import os, numpy as np, pandas as pd
W = os.environ.get('REVIEW_WORK', '/home/claude/imprev/work') + '/A'
R = os.environ.get('REVIEW_REPOS', '/home/claude') + '/fb-value-board/data/'
def diff(x, col, flag):
    x = x.dropna(subset=[col]); y = x[col].values; z = x[flag].astype(float).values
    X = np.c_[np.ones(len(y)), z]; b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    XtX = np.linalg.inv(X.T @ X); meat = np.zeros((2, 2))
    for g, idx in x.reset_index(drop=True).groupby('game_id').groups.items():
        s = X[idx].T @ e[idx]; meat += np.outer(s, s)
    k = x.game_id.nunique(); V = XtX @ meat @ XtX * k / (k - 1)
    return b[1], np.sqrt(V[1, 1]), len(y)
for lg in ('nfl', 'cfb'):
    B = pd.read_csv(f'{W}/a2_bets_{lg}.csv'); B = B[(B.ev >= 0.01) & (B.kind != 'close')]
    B['dk'] = B.book == 'draftkings'
    d, s, n = diff(B, 'clv', 'dk'); print(f'history {lg} open/wed/fri EV>=1%: DK minus FD CLV {d*100:+.2f} ± {s*100:.2f} (n={n}); DK {B[B.dk].clv.mean()*100:+.2f} n={B.dk.sum()}, FD {B[~B.dk].clv.mean()*100:+.2f} n={(~B.dk).sum()}')
    d, s, n = diff(B, 'profit', 'dk'); print(f'   return gap {d*100:+.1f} ± {s*100:.1f}')
A = []
for lg, p in (('nfl', ''), ('cfb', 'cfb/')):
    L = pd.read_csv(R + p + 'ledger.csv'); Rr = pd.read_csv(R + p + 'ledger_results.csv')
    x = L.merge(Rr, on='row_id'); x = x[x.result.isin(['W', 'L', 'P'])]; x['lg'] = lg; A.append(x)
L = pd.concat(A); L = L[~((L.tier == 'price') & (L.anchor.astype(str).str.lower() == 'consensus'))]; L = L[L.book.isin(['draftkings', 'fanduel', 'kalshi'])]
P = L[(L.tier == 'price') & L.book.isin(['draftkings', 'fanduel'])].assign(dk=lambda t: t.book == 'draftkings')
for lg in ('nfl', 'cfb', 'both'):
    x = P if lg == 'both' else P[P.lg == lg]
    d, s, n = diff(x, 'clv', 'dk'); print(f'live ledger {lg} price tier: DK minus FD CLV {d*100:+.2f} ± {s*100:.2f} (n={n})')
K = L.assign(ka=lambda t: t.book == 'kalshi')
for lg in ('nfl', 'cfb', 'both'):
    x = K if lg == 'both' else K[K.lg == lg]
    d, s, n = diff(x, 'clv', 'ka'); print(f'live ledger {lg} all tiers: Kalshi minus DK+FD CLV {d*100:+.2f} ± {s*100:.2f} (n={n}, kalshi {x.ka.sum()})')
    d, s, n = diff(x, 'units', 'ka'); print(f'   return gap {d*100:+.1f} ± {s*100:.1f}')
