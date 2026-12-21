"""Week 13: projection behind the only logged prop price (open snapshot, Wed Dec 2 11:26 UTC)
vs the board's current projection (docs/data.json, generated 2026-12-04 01:05 UTC)."""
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
import pandas as pd, json, numpy as np
B = REPOS+'/fb-value-board/'
pl = pd.read_csv(_prop_log(B + 'data/props/prop_log.csv'), dtype={'player_id': str})
sm = {'player_pass_yds': 'pass_yds', 'player_rush_yds': 'rush_yds', 'player_reception_yds': 'rec_yds', 'player_receptions': 'receptions'}
w = pl[(pl.week == 13) & (pl.side == 'over') & pl.market.isin(sm)]
w = w.assign(stat=w.market.map(sm)).sort_values('time').drop_duplicates(['game_id', 'player_id', 'stat'], keep='last')
print('week 13 snapshots:', w.groupby('snapshot').time.agg(['min', 'max', 'count']).to_dict('index'))
d = json.load(open(B + 'docs/data.json'))
rows = []
for v in d['players']['players'] if isinstance(d['players'].get('players'), list) else []:
    pass
P = d['players']['players']
it = P if isinstance(P, list) else [p for v in P.values() for p in v]
for p in it:
    for st in sm.values():
        rows.append(dict(game_id=p.get('game'), player_id=p.get('id'), stat=st, board=(p.get('proj') or {}).get(st)))
j = w.merge(pd.DataFrame(rows), on=['game_id', 'player_id', 'stat'])
j['d'] = j.board - j.proj
j['flip'] = np.sign(j.proj - j.line) != np.sign(j.board - j.line)
print('board generated', d['meta']['generated'], '| matched', len(j))
print(j.groupby('stat').agg(n=('d', 'size'), mean_abs_diff=('d', lambda x: x.abs().mean()), side_flips=('flip', 'mean')).round(3).to_string())
print(j.loc[j.d.abs().sort_values(ascending=False).index[:8], ['game_id', 'player', 'stat', 'line', 'proj', 'board', 'snapshot', 'time']].to_string(index=False))
