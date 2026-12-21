"""Football data feeds and scheduled tasks: how often bad or missing data reached a live board.
Read-only on git clones (history fetched with --depth=300). Prints tables.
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
import subprocess, json, glob, pandas as pd, numpy as np
R = REPOS+'/'
B = R + 'fb-value-board/'

def commits(repo, path=None, grep=None):
    cmd = ['git', '-C', R + repo, 'log', 'origin/main', '--format=%cI|%s']
    if grep: cmd += ['--grep', grep]
    if path: cmd += ['--', path]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()
    return pd.DataFrame([l.split('|', 1) for l in out], columns=['t', 's']).assign(t=lambda d: pd.to_datetime(d.t, utc=True))

def gaps(ts, label, warn_h):
    ts = ts.sort_values()
    if _os.environ.get('SINCE'): ts = ts[ts >= pd.Timestamp(_os.environ['SINCE'], tz='UTC')].reset_index(drop=True)
    g = ts.diff().dt.total_seconds() / 3600
    big = g[g > warn_h]
    print(f'{label}: {len(ts)} commits {ts.min():%m-%d %H:%M} to {ts.max():%m-%d %H:%M}; max gap {g.max():.1f} h; gaps > {warn_h} h: {len(big)}',
          '' if big.empty else '-> ' + ', '.join(f'{ts.iloc[i-1]:%m-%d %H:%M}+{h:.0f}h' for i, h in zip(big.index.map(lambda x: ts.index.get_loc(x)), big)))

print('=== Build cadence from git history ===')
gaps(commits('fb-value-board', 'docs/data.json').t, 'NFL value board (docs/data.json)', 26)
gaps(commits('fb-value-board', 'docs/cfb/data.json').t, 'College value board (docs/cfb/data.json)', 26)
gaps(commits('nfl', 'data/data.json').t, 'NFL dashboard data.json', 30)
gaps(commits('cfb', 'data/data.json').t, 'CFB dashboard data.json', 30)
gaps(commits('nfl', 'data/injuries.json').t, 'NFL injuries.json', 12)
gaps(commits('cfb', 'data/injuries.json').t, 'CFB injuries.json', 30)

print('\n=== Market lines snapshots (data/market/<league>_<month>.csv) ===')
for lg in ['nfl', 'cfb']:
    s = pd.concat([pd.read_csv(f, usecols=['snapshot']) for f in sorted(glob.glob(B + f'data/market/{lg}_2026-*.csv'))]).snapshot.unique()
    ts = pd.Series(pd.to_datetime(sorted(s))).reset_index(drop=True)
    g = ts.diff().dt.total_seconds() / 3600
    print(f'{lg}: {len(ts)} snapshots {ts.min()} to {ts.max()}; median gap {g.median():.1f} h; max {g.max():.1f} h; gaps>10h {int((g>10).sum())}; gaps>26h {int((g>26).sum())}')
    for i in g[g > 26].index:
        print('    gap', ts[i-1], '->', ts[i], f'{g[i]:.0f} h')

print('\n=== NFL prop snapshots: games with a pricing (flag) and a close snapshot ===')
pl = pd.read_csv(_prop_log(B + 'data/props/prop_log.csv'), usecols=['snapshot', 'week', 'game_id', 'event_id', 'time', 'commence'])
arch = {}
for fn in sorted(glob.glob(B + 'docs/archive/2026_w*.json')):
    d = json.load(open(fn))
    for g, info in d['games'].items():
        arch[g] = dict(week=d['week'], final=g in (d.get('results') or {}))
ag = pd.DataFrame(arch).T
cov = pl.groupby('game_id').snapshot.agg(lambda s: set(s))
rows = []
for w in range(8, 13):
    gs = ag[(ag.week == w)].index
    rows.append(dict(week=w, games=len(gs), with_flag=sum('flag' in cov.get(g, set()) for g in gs),
                     with_close=sum('close' in cov.get(g, set()) for g in gs)))
print(pd.DataFrame(rows).to_string(index=False))

print('\n=== Starting QB on the frozen NFL board vs who actually threw most passes ===')
rows = []
for fn in sorted(glob.glob(B + 'docs/archive/2026_w*.json')):
    d = json.load(open(fn))
    for g, info in d['games'].items():
        act = (d.get('actuals') or {}).get(g)
        if not act: continue
        names = {p['id']: p for p in d['players'].get(g, [])}
        for side in ['away', 'home']:
            team = info[side]; qb = (info.get(side + '_qb') or {}).get('name')
            best, att = None, 0
            for pid, a in act.items():
                tm = a.get('team') or (names.get(pid) or {}).get('team')
                if tm == team and (a.get('pass_att') or 0) > att:
                    att = a['pass_att']; best = a.get('name') or (names.get(pid) or {}).get('name') or pid
            rows.append(dict(week=d['week'], game=g, team=team, board=qb, actual=best, att=att))
q = pd.DataFrame(rows)
q['ok'] = q.board == q.actual
unk = q.actual.str.match(r'^\d\d-', na=False)
print('team-games', len(q), 'board QB = most passes:', q.ok.sum(), ' mismatched:', (~q.ok).sum(), '(of which name unknown in archive:', unk.sum(), ')')
print(q[~q.ok & ~unk].to_string(index=False))
ql = pd.read_csv(B + 'data/qb_check/log.csv')
agree = ql.agree.astype(str).str.lower() == 'true'
last = ql.assign(a=agree).sort_values('checked_utc').groupby(['game_id', 'team']).tail(1)
print('\nQB check log rows', len(ql), 'agree', int(agree.sum()), 'disagree', int((ql.agree.astype(str).str.lower()=='false').sum()), 'no nfelo QB', int(ql.agree.isna().sum()))
print('last check per team-game', len(last), 'not agreeing', int((~last.a).sum()))
