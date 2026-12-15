"""Summarize work/A/a2_bets_<league>.csv: return and CLV (± SE clustered by game) by snapshot, threshold, book, market, segment."""
import sys, os, numpy as np, pandas as pd
W = os.environ.get('REVIEW_WORK', '/home/claude/imprev/work') + '/A'
lg = sys.argv[1]; B = pd.read_csv(f'{W}/a2_bets_{lg}.csv')
def se(v, g):
    v = np.asarray(v, float); n = len(v)
    if n < 3: return np.nan
    s = pd.Series(v - v.mean()).groupby(np.asarray(g)).sum(); k = len(s)
    return float(np.sqrt((s**2).sum() * k / (k - 1)) / n)
def line(name, x):
    c = x.dropna(subset=['clv'])
    if len(x) == 0: return
    print(f'{name:44s} n={len(x):4d} games={x.game_id.nunique():4d} claimed {x.ev.mean()*100:5.2f}%  CLV {c.clv.mean()*100:+6.2f}% ±{se(c.clv,c.game_id)*100:4.2f}  ret {x.profit.mean()*100:+6.1f}% ±{se(x.profit,x.game_id)*100:4.1f}')
B['abs_sp'] = B.spread.abs()
for T in (0.01, 0.02, 0.03):
    print(f'--- {lg} EV >= {T:.0%}')
    X = B[B.ev >= T]
    for k in ('open', 'wed', 'fri', 'close'):
        x = X[X.kind == k]
        if len(x) == 0: continue
        line(f'{k} all', x)
        if k == 'close': continue
        for b, y in x.groupby('book'): line(f'{k} {b}', y)
        for m, y in x.groupby('market'): line(f'{k} {m}', y)
        if T == 0.02:
            for s, y in x.groupby('season'): line(f'{k} season {s}', y)
            line(f'{k} |spread|>=10', x[x.abs_sp >= 10]); line(f'{k} |spread|<10', x[x.abs_sp < 10])
            med = B.total_line.median()
            line(f'{k} total<{med}', x[x.total_line < med]); line(f'{k} total>={med}', x[x.total_line >= med])
            wk = 12 if lg == 'nfl' else 9
            line(f'{k} week>={wk}', x[x.week >= wk]); line(f'{k} week<{wk}', x[x.week < wk])
            both = x.groupby(['game_id', 'market', 'side']).book.transform('nunique')
            line(f'{k} only one book off', x[both == 1]); line(f'{k} both books off', x[both == 2])
            if lg == 'nfl':
                for m, y in x.groupby('market'):
                    for b, z in y.groupby('book'): line(f'{k} {m} {b}', z)
