"""Football live records: re-settle every graded game row against the dashboards' final scores
(rhyman7/nfl data/weeks, rhyman7/cfb data/weeks: separate pipelines from the value board), check
units at the logged price, summarize CLV/ROI per record, and recompute moneyline close_prob from the
stored Pinnacle snapshots (data/market) for NFL. Also re-grade NFL prop results from the box-score cache.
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
import json, glob, pandas as pd, numpy as np
R = REPOS+'/'
B = R + 'fb-value-board/data/'

# ---- independent scores
sc = {}
for fn in glob.glob(R + 'nfl/data/weeks/*.json'):
    for g in json.load(open(fn))['schedule']['games']:
        if g.get('homeScore') is not None and g.get('awayScore') is not None:
            sc[('nfl', g['id'])] = (float(g['homeScore']), float(g['awayScore']))
for fn in glob.glob(R + 'cfb/data/weeks/*.json'):
    for g in json.load(open(fn))['weekGames']:
        if g.get('completed') and g['home'].get('score') is not None:
            sc[('cfb', str(g['id']))] = (float(g['home']['score']), float(g['away']['score']))
print('independent finals: nfl', sum(k[0] == 'nfl' for k in sc), 'cfb', sum(k[0] == 'cfb' for k in sc))

def settle(market, side, line, margin, total):
    if market.startswith('1H'): return None
    if market == 'Team total':
        team, ou = side.split('_'); pts = (total + margin) / 2 if team == 'home' else (total - margin) / 2
        d = (1 if ou == 'over' else -1) * (pts - float(line))
    else:
        s = 1 if side in ('home', 'over') else -1
        d = s * margin + float(line) if market == 'Spread' else s * (total - float(line)) if market == 'Total' else s * margin
    return 'P' if d == 0 else 'L' if d < 0 else 'W'

def dec_minus1(o):
    o = float(o); return o / 100 if o > 0 else 100 / -o

def cl(x):
    x = x.dropna(); return (x.mean(), x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan, len(x))

files = [('nfl', 'NFL ledger (all priced sides)', 'ledger.csv', 'ledger_results.csv', 'odds_net'),
         ('nfl', 'NFL Best Bets', 'bestbets.csv', 'bestbets_results.csv', 'odds_net'),
         ('cfb', 'College ledger', 'cfb/ledger.csv', 'cfb/ledger_results.csv', 'odds_net'),
         ('cfb', 'College Best Bets', 'cfb/bestbets.csv', 'cfb/bestbets_results.csv', 'odds_net'),
         ('nfl', 'Recommended NFL', 'recommended/nfl_picks.csv', 'recommended/nfl_results.csv', 'odds'),
         ('cfb', 'Recommended college', 'recommended/cfb_picks.csv', 'recommended/cfb_results.csv', 'odds')]
summ = []
for lg, name, pf, rf, oc in files:
    p = pd.read_csv(B + pf, dtype={'data_id': str}); r = pd.read_csv(B + rf)
    if 'on_card' in p.columns:   # Best Bets file logs every re-listing; keep the last row per id
        p = p.drop_duplicates('row_id', keep='last')
    x = r.merge(p.drop_duplicates('row_id', keep='last'), on='row_id', how='left')
    dup = r.row_id.duplicated().sum()
    games = x[x.market.isin(['Spread', 'Total', 'Moneyline', 'Team total'])].copy()
    bad_res, bad_units, bad_score, nosc = [], [], [], 0
    for t in games.itertuples():
        key = (lg, str(t.data_id))
        if key not in sc: nosc += 1; continue
        hs, as_ = sc[key]
        if (hs, as_) != (float(t.home_score), float(t.away_score)): bad_score.append((t.row_id, (t.home_score, t.away_score), (hs, as_)))
        res = settle(t.market, t.side, t.line if t.market != 'Moneyline' else 0, hs - as_, hs + as_)
        if res and res != t.result: bad_res.append((t.row_id, t.line, t.result, res, (hs, as_)))
        u = round(dec_minus1(getattr(t, oc)), 4) if t.result == 'W' else (-1.0 if t.result == 'L' else 0.0)
        if abs(u - float(t.units)) > 0.002: bad_units.append((t.row_id, t.result, getattr(t, oc), t.units, u))
    roi = cl(x.units.astype(float)); clv = cl(x.clv.astype(float))
    stake_w = None
    summ.append(dict(record=name, graded=len(r), dup_ids=int(dup), checked=len(games) - nosc, no_indep_score=nosc,
                     score_mismatch=len(bad_score), result_mismatch=len(bad_res), unit_mismatch=len(bad_units),
                     roi=round(roi[0], 4), roi_se=round(roi[1], 4), clv=round(clv[0], 4), clv_se=round(clv[1], 4), clv_n=clv[2],
                     beat_close=round((x.clv > 0).mean(), 3)))
    for lst, lab in [(bad_score, 'score'), (bad_res, 'result'), (bad_units, 'units')]:
        for b in lst[:6]: print(f'  {name} {lab} mismatch: {b}')
    if 'track' in x.columns:
        for tr, g in x.groupby('track'):
            a, s, n = cl(g.units.astype(float)); c, cs, cn = cl(g.clv.astype(float))
            print(f'  {name} track {tr}: n={len(g)} ROI {a:+.3f}±{s:.3f}  CLV {c:+.4f}±{cs:.4f} (n={cn}) first {g["at"].min()} last {g["at"].max()}')
    if name.startswith('NFL ledger') or name.startswith('College ledger'):
        for (mk, tier), g in x.groupby(['market', 'tier']):
            c, cs, cn = cl(g.clv.astype(float)); a, s, n = cl(g.units.astype(float))
            st = g[g.stake.astype(float) > 0]
            print(f'  {name} {mk}/{tier}: n={len(g)} staked={len(st)} CLV {c:+.4f}±{cs:.4f} (n={cn}); ROI {a:+.3f}±{s:.3f}')
print(pd.DataFrame(summ).to_string(index=False))

# ---- NFL moneyline close_prob vs stored Pinnacle snapshots (last before kickoff, multiplicative no-vig)
mk = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(B + 'market/nfl_2026-*.csv'))])
mk = mk[(mk.book == 'pinnacle') & (mk.market == 'h2h')]
mk['snap'] = pd.to_datetime(mk.snapshot).dt.tz_localize('UTC'); mk['ko'] = pd.to_datetime(mk.commence, utc=True)
mk = mk[mk.snap < mk.ko]
last = mk.sort_values('snap').groupby(['commence', 'home_name', 'side']).tail(1)
pv = last.pivot_table(index=['commence', 'home_name'], columns='side', values='price', aggfunc='last').dropna()
imp = lambda o: 100 / (o + 100) if o > 0 else -o / (-o + 100)
pv['p_home'] = [imp(h) / (imp(h) + imp(a)) for h, a in zip(pv.home, pv.away)]
pv = pv.reset_index(); pv['ko'] = pd.to_datetime(pv.commence, utc=True)
names = {}
for fn in glob.glob(R + 'fb-value-board/docs/archive/2026_w*.json'):
    for g, info in json.load(open(fn))['games'].items(): names[g] = info.get('home_name')
led = pd.read_csv(B + 'ledger.csv').merge(pd.read_csv(B + 'ledger_results.csv'), on='row_id')
ml = led[led.market == 'Moneyline'].copy()
ml['ko'] = pd.to_datetime(ml.kickoff, utc=True); ml['home_name'] = ml.game_id.map(names)
j = ml.merge(pv[['ko', 'home_name', 'p_home']], on=['ko', 'home_name'], how='left')
j['p_side'] = np.where(j.side == 'home', j.p_home, 1 - j.p_home)
j['diff'] = j.close_prob - j.p_side
ok = j['diff'].notna()
print(f'\nNFL moneyline rows {len(j)}; matched to a stored Pinnacle pre-kick quote {ok.sum()}; |recorded close_prob - recomputed| mean {j.loc[ok,"diff"].abs().mean():.4f}, max {j.loc[ok,"diff"].abs().max():.4f}; >0.01: {(j.loc[ok,"diff"].abs()>0.01).sum()}')
print(j.loc[ok & (j['diff'].abs() > 0.01), ['row_id', 'close_prob', 'p_side', 'diff']].head(10).to_string(index=False))
j['clv_re'] = j.p_side * (j.odds_net.map(dec_minus1) + 1) - 1
print('recomputed ML CLV mean', round(j.loc[ok, 'clv_re'].mean(), 4), 'recorded', round(j.loc[ok, 'clv'].mean(), 4))

# ---- NFL props: re-grade from the box-score cache with the documented rules
pl = pd.read_csv(_prop_log(B + 'props/prop_log.csv'), dtype={'player_id': str}); pr = pd.read_csv(B + 'props/prop_results.csv')
pg = pd.read_csv(B + 'cache/player_games_2026.csv', dtype={'player_id': str})
av = pd.read_csv(B + 'cache/player_avail_2026.csv', dtype={'player_id': str})
cols = {'rec_yds': ['rec_yds'], 'receptions': ['receptions'], 'rush_yds': ['rush_yds', 'kneel_yds'], 'carries': ['carries', 'kneels'],
        'pass_yds': ['pass_yds'], 'pass_att': ['pass_att'], 'completions': ['completions'], 'pass_td': ['pass_td'], 'ints': ['ints'], 'anytime_td': ['rec_td', 'rush_td']}
f = pl[pl.snapshot == 'flag'].merge(pr, on='row_id')
box = pg.set_index(['game_id', 'player_id'])
active = set(zip(av[av.active == 1].season, av[av.active == 1].week, av[av.active == 1].team, av[av.active == 1].player_id))
mism, zero_active = 0, 0; ex = []
for r in f.itertuples():
    key = (r.game_id, r.player_id)
    inbox = key in box.index
    act = (int(r.season), int(r.week), r.team, r.player_id) in active
    if not inbox and not act:
        exp = 'void'
    else:
        y = float(box.loc[[key], [c for c in cols[r.stat] if c in box.columns]].sum(axis=1).sum()) if inbox else 0.0
        if not inbox: zero_active += 1
        exp = 'win' if ((y > r.line) if r.side == 'over' else (y < r.line)) else 'loss'
    if exp != r.result:
        mism += 1; ex.append((r.row_id, r.player, r.stat, r.line, r.side, r.result, exp))
print(f'\nNFL prop rows re-graded {len(f)}; result mismatches {mism}; rows graded as a zero because active with no box line: {zero_active}')
for e in ex[:8]: print('  ', e)
nb = np.array([((g, p) not in box.index) for g, p in zip(f.game_id, f.player_id)])
zrows = f[nb & f.result.isin(['win', 'loss']).values]
print('  zero-stat-but-active rows by stat:', zrows.drop_duplicates(['game_id', 'player_id']).shape[0], 'player-games;', zrows.result.value_counts().to_dict())

# ---- were the active-but-no-stats players actually on the field? (offensive snaps)
sn = pd.read_csv(B + 'cache/snaps_2026.csv', dtype={'player_id': str})
sn['offense_snaps'] = pd.to_numeric(sn.offense_snaps, errors='coerce')
u = zrows.drop_duplicates(['game_id', 'player_id']).merge(sn, on=['game_id', 'player_id'], how='left')
nosnap = u.offense_snaps.isna() | (u.offense_snaps == 0)
print(f'  of {len(u)} active-no-stat player-games: {int((~nosnap).sum())} had offensive snaps (real zeros), {int(nosnap.sum())} had no offensive snap (books would void)')
zz = zrows.merge(sn, on=['game_id', 'player_id'], how='left')
bad = zz[zz.offense_snaps.isna() | (zz.offense_snaps == 0)]
print('  rows that should be void:', len(bad), bad.result.value_counts().to_dict(), 'main-line', (~bad.market.str.contains('alternate')).sum())
print(bad.drop_duplicates(['game_id', 'player_id'])[['week', 'player', 'pos', 'team']].to_string(index=False))
