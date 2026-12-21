"""NFL frozen board projections (docs/archive 2026 weeks 6-12) vs actuals; Typical and every-game floor
hit rates; projection at prop pricing (prop_log flag) vs frozen board projection (lag check).
"""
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
import json, glob, pandas as pd, numpy as np, os
B = REPOS+'/fb-value-board/'
rows = []
for fn in sorted(glob.glob(B + 'docs/archive/2026_w*.json')):
    d = json.load(open(fn))
    for g, pls in d['players'].items():
        act = d.get('actuals', {}).get(g)
        if not act:
            continue
        for p in pls:
            a = act.get(p['id'])
            for st in ['pass_yds', 'rush_yds', 'rec_yds', 'receptions', 'carries', 'completions', 'pass_att', 'pass_td']:
                pj = p['proj'].get(st)
                if pj is None or pj <= 0:
                    continue
                fl = None
                fk = {'pass_yds': 'pass', 'rush_yds': 'rush', 'rec_yds': 'rec'}.get(st)
                if fk and p.get('floor') and p['floor'].get(fk):
                    fl = p['floor'][fk].get('floor')
                rows.append(dict(week=d['week'], game=g, pid=p['id'], pos=p['pos'], stat=st, proj=pj,
                                 typ=(p.get('typical') or {}).get(st), floor=fl,
                                 actual=None if a is None else a.get(st), status=p.get('status'),
                                 played=a is not None))
df = pd.DataFrame(rows)
print('player-stat rows', len(df), 'weeks', sorted(df.week.unique()), 'played share', df.played.mean().round(3))
p = df[df.played].copy()
p['err'] = p.actual - p.proj

def cl(x, g):
    m = x.mean(); s = (x - m).groupby(g).sum(); G = len(s)
    return m, np.sqrt((s ** 2).sum()) / len(x) * np.sqrt(G / (G - 1))

# Ryan's page minimums are not applied; use meaningful roles
sig = p[((p.stat == 'pass_yds') & (p.proj >= 150)) | ((p.stat == 'rec_yds') & (p.proj >= 20)) |
        ((p.stat == 'rush_yds') & (p.proj >= 20)) | ((p.stat == 'receptions') & (p.proj >= 2)) |
        ((p.stat == 'carries') & (p.proj >= 6)) | (p.stat.isin(['completions', 'pass_att', 'pass_td']) & (p.proj >= 10)) |
        ((p.stat == 'pass_td') & (p.proj >= 0.8))]
out = []
for (st), g in sig.groupby('stat'):
    m, se = cl(g.err, g.game)
    r = dict(stat=st, n=len(g), mean_proj=g.proj.mean().round(1), mean_act=g.actual.mean().round(1), bias=round(m, 2), se=round(se, 2),
             mae=g.err.abs().mean().round(2))
    if g.typ.notna().any():
        t = g[g.typ.notna()]; r['reach_typical'] = round((t.actual >= t.typ).mean(), 3); r['n_typ'] = len(t)
    if g.floor.notna().any():
        t = g[g.floor.notna()]; r['clear_floor'] = round((t.actual >= t.floor).mean(), 3); r['n_floor'] = len(t)
    out.append(r)
print(pd.DataFrame(out).to_string(index=False))
print('\nbias by week (rec_yds, rush_yds, pass_yds)')
print(sig[sig.stat.isin(['rec_yds', 'rush_yds', 'pass_yds'])].groupby(['stat', 'week']).err.mean().unstack().round(1).to_string())
# Typical by position across yard stats
ty = sig[sig.typ.notna()]
print('\nreach Typical by pos:', ty.groupby('pos').apply(lambda g: f"{(g.actual>=g.typ).mean():.3f} (n={len(g)})", include_groups=False).to_dict())
fl = sig[sig.floor.notna()]
print('clear every-game floor by pos:', fl.groupby('pos').apply(lambda g: f"{(g.actual>=g.floor).mean():.3f} (n={len(g)})", include_groups=False).to_dict())

# ---- lag: projection at prop pricing vs frozen board projection ----
pl = pd.read_csv(_prop_log(B + 'data/props/prop_log.csv'))
statmap = {'player_pass_yds': 'pass_yds', 'player_rush_yds': 'rush_yds', 'player_reception_yds': 'rec_yds', 'player_receptions': 'receptions'}
pf = pl[(pl.snapshot == 'flag') & pl.market.isin(statmap) & (pl.side == 'over')].copy()
pf['stat'] = pf.market.map(statmap)
pf = pf.drop_duplicates(['game_id', 'player_id', 'stat'])
j = pf.merge(df[['game', 'pid', 'stat', 'proj', 'actual']].rename(columns={'game': 'game_id', 'pid': 'player_id', 'proj': 'proj_board'}),
             on=['game_id', 'player_id', 'stat'])
j['d'] = j.proj_board - j.proj
j['flip'] = np.sign(j.proj - j.line) != np.sign(j.proj_board - j.line)
print('\nprop-pricing projection vs frozen board projection (main lines):', len(j))
print(j.groupby('stat').apply(lambda g: pd.Series(dict(n=len(g), mean_abs_diff=g.d.abs().mean(), share_diff_gt_5pct=(g.d.abs() > 0.05 * g.proj_board.abs()).mean(),
                                                     side_vs_line_flips=g.flip.mean())), include_groups=False).round(3).to_string())
# which is closer to actual
jj = j[j.actual.notna()]
print('MAE pricing proj', (jj.actual - jj.proj).abs().groupby(jj.stat).mean().round(2).to_dict())
print('MAE board proj  ', (jj.actual - jj.proj_board).abs().groupby(jj.stat).mean().round(2).to_dict())
# day-of-week of flag snapshots relative to kickoff
ev = pl[pl.snapshot == 'flag'].drop_duplicates('event_id')
games = {}
for fn in sorted(glob.glob(B + 'docs/archive/2026_w*.json')):
    d = json.load(open(fn))
    for g, info in d['games'].items():
        games[g] = info.get('date')
ev = ev.assign(flag_day=pd.to_datetime(ev.time).dt.day_name(), kick=ev.game_id.map(games))
print('\nflag snapshot weekday counts:', ev.flag_day.value_counts().to_dict())
print(ev[['game_id', 'time', 'kick']].tail(20).to_string(index=False))
