"""F6: NBA prop picks (bb-value-board docs/lines/nba_prop_picks.csv, nba_prop_closes.csv): the headline price is the best
of any book (BetMGM, BetRivers, Circa...); my_price/my_book is the best of Ryan's books. How often is the headline book
not one Ryan can use, how much worse is his price, and what is CLV at his price vs the headline price? Read-only.
SE clustered by game_id.
"""
import os, pandas as pd, numpy as np
R = os.environ.get('REVIEW_REPOS', '/home/claude'); L = R + '/bb-value-board/docs/lines/'
def ip(o): o = np.asarray(o, float); return np.where(o > 0, 100/(o+100), -o/(-o+100))
def cl(v, g):
    x = pd.DataFrame({'v': pd.to_numeric(v, errors='coerce'), 'g': g}).dropna()
    if len(x) < 5: return f'n={len(x)}'
    m = x.v.mean(); s = x.groupby('g').v.apply(lambda y: (y-m).sum()); G = len(s)
    se = np.sqrt((s**2).sum()*G/(G-1))/len(x)
    return f'{m:+.4f} ± {se:.4f} (n={len(x)}, g={G})'
p = pd.read_csv(L + 'nba_prop_picks.csv')
print('picks', len(p), 'dates', p.date.min(), p.date.max()); print('headline book:', p.book.value_counts().to_dict())
print('my_book:', p.my_book.value_counts(dropna=False).to_dict())
mine = p.book.isin(['DraftKings', 'FanDuel', 'Kalshi'])
print(f'headline book is DK/FD/Kalshi: {mine.mean():.3f}; my price present: {p.my_price.notna().mean():.3f}')
q = p.dropna(subset=['my_price'])
q = q[~q.book.isin(['DraftKings', 'FanDuel', 'Kalshi'])]
print(f'when headline is another book (n={len(q)}): my price costs {cl(ip(q.my_price)-ip(q.price), q.game_id)} prob pts; '
      f'claimed edge {q.edge.mean():+.4f} vs my_edge {q.my_edge.mean():+.4f}; my_edge <= 0 share {np.mean(q.my_edge <= 0):.3f}')
c = pd.read_csv(L + 'nba_prop_closes.csv')
print('closes', len(c))
for col in ['clv_pin', 'clv_books', 'clv_pin_my', 'clv_books_my']:
    print(f'  {col:13s} {cl(c[col], c.game_id)}')
