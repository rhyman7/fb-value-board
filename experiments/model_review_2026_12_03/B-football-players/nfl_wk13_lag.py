"""Week 13: projection behind the only logged prop price (open snapshot, Wed Dec 2 11:26 UTC)
vs the board's current projection (docs/data.json, generated 2026-12-04 01:05 UTC)."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import pandas as pd, json, numpy as np
B = REPOS+'/fb-value-board/'
pl = pd.read_csv(B + 'data/props/prop_log.csv', dtype={'player_id': str})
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
