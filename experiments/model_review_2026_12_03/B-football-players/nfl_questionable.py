"""NFL props on players listed Questionable at pricing: how many sat (void), and model vs books once graded."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import pandas as pd, numpy as np
D = REPOS+'/fb-value-board/data/props/'
pl = pd.read_csv(D + 'prop_log.csv'); pr = pd.read_csv(D + 'prop_results.csv')
f = pl[pl.snapshot == 'flag'].merge(pr, on='row_id')
q = f[f.status == 'Questionable']
pg = q.drop_duplicates(['game_id', 'player_id'])
print('Questionable player-games priced', len(pg), 'void (sat)', (pg.result == 'void').mean().round(3))
m = q[(~q.market.str.contains('alternate')) & (q.one_sided == 0) & (q.side == 'over') & q.result.isin(['win', 'loss'])]
y = (m.result == 'win').astype(float)
print('main two-sided over rows', len(m), 'model p', m.our_p.mean().round(3), 'books', m.fair.mean().round(3), 'over rate', y.mean().round(3),
      'Brier model-books', (((m.our_p - y) ** 2) - ((m.fair - y) ** 2)).mean().round(4))
