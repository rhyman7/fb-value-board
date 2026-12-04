"""Likeliest TD scorers tracker (docs/feed/td_tracker_nfl.json): model chance vs hit rate vs books' implied, ROI at best price."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, numpy as np, pandas as pd
d = json.load(open(REPOS+'/fb-value-board/docs/feed/td_tracker_nfl.json'))
rows = [dict(week=w['week'], source=w.get('source'), **p) for w in d['weeks'] for p in w['players']]
t = pd.DataFrame(rows)
t = t[t.scored.notna()]
imp = lambda o: np.nan if o is None or pd.isna(o) else (100 / (o + 100) if o > 0 else -o / (-o + 100))
t['bp'] = [r.dk if r.best == 'draftkings' else r.fd if r.best == 'fanduel' else np.nan for r in t.itertuples()]
t['p_best'] = t.bp.map(imp)
t['y'] = t.scored.astype(float)
print('graded', len(t), 'weeks', sorted(t.week.unique()), 'sources', t.source.value_counts().to_dict())
print('mean model chance', t.chance.mean().round(3), 'hit rate', t.y.mean().round(3), 'se', (t.y.std() / np.sqrt(len(t))).round(3))
p = t[t.bp.notna()]
dec = np.where(p.bp > 0, p.bp / 100, 100 / -p.bp)
prof = np.where(p.y == 1, dec, -1.0)
print('priced', len(p), 'implied (with vig) at best price', p.p_best.mean().round(3), 'hit', p.y.mean().round(3),
      'model', p.chance.mean().round(3), 'ROI at best price', prof.mean().round(3), '±', (prof.std(ddof=1) / np.sqrt(len(p))).round(3))
print('Brier model', ((p.chance - p.y) ** 2).mean().round(4), 'Brier books (vig-in implied)', ((p.p_best - p.y) ** 2).mean().round(4))
