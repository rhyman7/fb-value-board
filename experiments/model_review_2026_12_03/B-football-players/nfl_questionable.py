"""NFL props on players listed Questionable at pricing: how many sat (void), and model vs books once graded."""
def _prop_log(path):
    """The NFL prop log became weekly files under data/props/prop_log/ on Dec 19, 2026 (review item B1).
    Given the old prop_log.csv path, hand pandas the weekly files joined, header once (same rows,
    same order as nflmodel.proplog.read_log). The old file is used if it still exists."""
    import glob as _g, io as _io, os as _os
    path = str(path)
    if _os.path.exists(path):
        return path
    files = sorted(_g.glob(_os.path.join(path[:-len(".csv")], "*.csv")))
    if not files:
        return path
    parts = []
    for i, f in enumerate(files):
        with open(f, newline="") as fh:
            t = fh.read()
        parts.append(t if i == 0 else t.split("\n", 1)[1] if "\n" in t else "")
    return _io.StringIO("".join(parts))

import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import pandas as pd, numpy as np
D = REPOS+'/fb-value-board/data/props/'
pl = pd.read_csv(_prop_log(D + 'prop_log.csv')); pr = pd.read_csv(D + 'prop_results.csv')
f = pl[pl.snapshot == 'flag'].merge(pr, on='row_id')
q = f[f.status == 'Questionable']
pg = q.drop_duplicates(['game_id', 'player_id'])
print('Questionable player-games priced', len(pg), 'void (sat)', (pg.result == 'void').mean().round(3))
m = q[(~q.market.str.contains('alternate')) & (q.one_sided == 0) & (q.side == 'over') & q.result.isin(['win', 'loss'])]
y = (m.result == 'win').astype(float)
print('main two-sided over rows', len(m), 'model p', m.our_p.mean().round(3), 'books', m.fair.mean().round(3), 'over rate', y.mean().round(3),
      'Brier model-books', (((m.our_p - y) ** 2) - ((m.fair - y) ** 2)).mean().round(4))
