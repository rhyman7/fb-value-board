"""NFL live prop log (2026 weeks 8-13): model vs books' no-vig on real DK/FD lines.
Reads fb-value-board/data/props/prop_log.csv + prop_results.csv. Read-only.
Outputs printed; also writes $REVIEW_WORK/B-football-players/nfl_props_live.json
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
import pandas as pd, numpy as np, json, os
D = REPOS+'/fb-value-board/data/props/'
OUT = WORK+'/B-football-players/'
os.makedirs(OUT, exist_ok=True)
pl = pd.read_csv(_prop_log(D + 'prop_log.csv'))
pr = pd.read_csv(D + 'prop_results.csv')
res = {}

def cl_se(x, g):
    """mean and SE clustered by group g"""
    d = pd.DataFrame({'x': x.values, 'g': g.values})
    n = len(d); m = d.x.mean()
    s = d.groupby('g').x.apply(lambda v: (v - m).sum())
    G = len(s)
    se = np.sqrt((s ** 2).sum()) / n * np.sqrt(G / (G - 1)) if G > 1 else np.nan
    return m, se, n, G

f = pl[pl.snapshot == 'flag'].merge(pr, on='row_id', how='left')
f = f[f.result.isin(['win', 'loss'])].copy()
f['y'] = (f.result == 'win').astype(float)
f['alt'] = f.market.str.contains('alternate')
print('graded flag-snapshot sides', len(f), 'weeks', sorted(f.week.unique()))

# ---------- main lines, two-sided, over side only (one row per prop line) ----------
m = f[(~f.alt) & (f.one_sided == 0) & (f.side == 'over')].copy()
m['bm'] = (m.our_p - m.y) ** 2 - (m.fair - m.y) ** 2
eps = 1e-6
m['llm'] = -(m.y * np.log(m.our_p.clip(eps, 1 - eps)) + (1 - m.y) * np.log((1 - m.our_p).clip(eps, 1 - eps)))
m['llb'] = -(m.y * np.log(m.fair.clip(eps, 1 - eps)) + (1 - m.y) * np.log((1 - m.fair).clip(eps, 1 - eps)))
m['dll'] = m.llm - m.llb
rows = []
for st, g in list(m.groupby('stat')) + [('ALL', m)]:
    d, se, n, G = cl_se(g.bm, g.game_id)
    dl, sel, _, _ = cl_se(g.dll, g.game_id)
    rows.append(dict(stat=st, n=n, games=G, brier_model=round(((g.our_p - g.y) ** 2).mean(), 4),
                     brier_books=round(((g.fair - g.y) ** 2).mean(), 4), diff=round(d, 4), se=round(se, 4),
                     z=round(d / se, 1), dlogloss=round(dl, 4), se_ll=round(sel, 4),
                     mean_p_model=round(g.our_p.mean(), 3), mean_p_books=round(g.fair.mean(), 3),
                     over_rate=round(g.y.mean(), 3)))
t = pd.DataFrame(rows)
print('\nMAIN LINES (two-sided, over side), model minus books, Brier, clustered by game');
print(t.to_string(index=False))
res['main_brier'] = rows

# ---------- projection vs line vs actual on main yardage/volume lines ----------
mm = m.copy()
mm['proj_minus_line'] = mm.proj - mm.line
mm['act_minus_line'] = mm.actual - mm.line
mm['act_minus_proj'] = mm.actual - mm.proj
# one row per player-game-stat (books may post different lines; keep the first)
u = mm.sort_values('line').drop_duplicates(['game_id', 'player_id', 'stat'])
rows = []
for st, g in list(u.groupby('stat')):
    b, bse, n, G = cl_se(g.act_minus_proj, g.game_id)
    rows.append(dict(stat=st, n=n, mean_proj=round(g.proj.mean(), 2), mean_line=round(g.line.mean(), 2),
                     mean_actual=round(g.actual.mean(), 2), proj_minus_line=round(g.proj_minus_line.mean(), 2),
                     actual_minus_proj=round(b, 2), se=round(bse, 2),
                     mae_proj=round((g.actual - g.proj).abs().mean(), 2), mae_line=round((g.actual - g.line).abs().mean(), 2),
                     rmse_proj=round(np.sqrt(((g.actual - g.proj) ** 2).mean()), 2),
                     rmse_line=round(np.sqrt(((g.actual - g.line) ** 2).mean()), 2),
                     model_under_lean=round((g.our_p < 0.5).mean(), 3), over_rate=round(g.y.mean(), 3)))
t2 = pd.DataFrame(rows)
print('\nPROJECTION vs LINE vs ACTUAL (main lines, one per player-game-stat)')
print(t2.to_string(index=False))
res['proj_vs_line'] = rows

# by week: lean
wk = m.groupby('week').apply(lambda g: pd.Series(dict(n=len(g), p_model=g.our_p.mean(), p_books=g.fair.mean(), over=g.y.mean(),
                                                      brier_diff=g.bm.mean())), include_groups=False)
print('\nby week (main lines)'); print(wk.round(4).to_string())
res['by_week'] = wk.reset_index().to_dict('records')

# ---------- hypothetical flags (why_not == 'paused' => would have been flagged) ----------
def roi(g):
    p = g.price.astype(float)
    dec = np.where(p > 0, p / 100, 100 / -p)
    prof = np.where(g.y == 1, dec, -1.0)
    s = pd.Series(prof, index=g.index)
    r, se, n, G = cl_se(s, g.game_id)
    return dict(n=n, games=G, roi=round(r, 4), se=round(se, 4), units10=round(s.sum() * 10, 1),
                avg_claimed_ev=round(g.ev.mean(), 4))
hyp = f[f.why_not == 'paused']
print('\nWould-be flags at pricing snapshot (all gates but the pause):', roi(hyp))
print('  main', roi(hyp[~hyp.alt]) if (~hyp.alt).sum() else None)
print('  alt ', roi(hyp[hyp.alt]) if hyp.alt.sum() else None)
res['would_be_flags'] = dict(all=roi(hyp), main=roi(hyp[~hyp.alt]), alt=roi(hyp[hyp.alt]))
# model-favoured side, any edge, main two-sided
fav = f[(~f.alt) & (f.one_sided == 0) & (f.edge > 0)]
print('model-favoured side (edge>0), main two-sided:', roi(fav))
for th in [0.03, 0.05, 0.08]:
    print(f'  edge>={th}:', roi(fav[fav.edge >= th]))
res['fav_side'] = {str(th): roi(fav[fav.edge >= th]) for th in [0, 0.03, 0.05, 0.08]}

# ---------- CLV: flag-snapshot fair vs close-snapshot fair, same line and side ----------
c = pl[pl.snapshot == 'close'][['event_id', 'player_id', 'market', 'line', 'side', 'fair', 'time', 'commence']]
c = c.sort_values('time').drop_duplicates(['event_id', 'player_id', 'market', 'line', 'side'], keep='last')
j = f.merge(c, on=['event_id', 'player_id', 'market', 'line', 'side'], suffixes=('', '_c'))
j['clv'] = j.fair_c - j.fair
jm = j[(~j.alt) & (j.one_sided == 0)]
print('\nCLV matched (main two-sided):', len(jm), 'of', ((~f.alt) & (f.one_sided == 0)).sum())
for lab, g in [('model-favoured side edge>0', jm[jm.edge > 0]), ('edge>=0.05', jm[jm.edge >= 0.05]),
               ('would-be flags', j[j.why_not == 'paused'])]:
    mu, se, n, G = cl_se(g.clv, g.game_id)
    print(f'  {lab}: CLV {mu*100:+.2f} pts ± {se*100:.2f} (n={n}, games={G}); beat close {(g.clv>0).mean():.2f}, worse {(g.clv<0).mean():.2f}')
    res.setdefault('clv', {})[lab] = dict(clv_pts=round(mu * 100, 2), se=round(se * 100, 2), n=n, games=G)
# how close is "close"
cc = pl[pl.snapshot == 'close'].drop_duplicates('event_id')
gap = (pd.to_datetime(cc.commence, utc=True) - pd.to_datetime(cc.time).dt.tz_localize('UTC')).dt.total_seconds() / 60
print('close snapshot minutes before kickoff: median', gap.median(), 'p90', gap.quantile(.9), 'n games', len(cc))
events_flag = f.event_id.nunique(); events_close = cc.event_id.nunique()
print('events with flag snapshot', events_flag, 'with close', events_close)
res['close_gap_min'] = dict(median=gap.median(), p90=gap.quantile(.9), games_close=int(events_close), games_flag=int(events_flag))

# ---------- floors: alternate ladders, low rungs ----------
a = f[f.alt & (f.side == 'over')].copy()
a['band'] = pd.cut(a.fair, [0, .5, .7, .8, .9, 1.0])
rows = []
for b, g in a.groupby('band', observed=True):
    d, se, n, G = cl_se((g.our_p - g.y) ** 2 - (g.fair - g.y) ** 2, g.game_id)
    rr = roi(g)
    rows.append(dict(band=str(b), n=n, p_model=round(g.our_p.mean(), 3), p_books=round(g.fair.mean(), 3), hit=round(g.y.mean(), 3),
                     brier_diff=round(d, 4), se=round(se, 4), roi_over=rr['roi'], roi_se=rr['se']))
print('\nALT LADDER over rungs by books no-vig band (rungs are mostly over-only: fair uses assumed 10% margin)')
print(pd.DataFrame(rows).to_string(index=False))
res['alt_bands'] = rows
hi = a[a.our_p >= 0.8]
d, se, n, G = cl_se((hi.our_p - hi.y) ** 2 - (hi.fair - hi.y) ** 2, hi.game_id)
print('model >=80% rungs: n', n, 'model p', hi.our_p.mean().round(3), 'books', hi.fair.mean().round(3), 'hit', hi.y.mean().round(3), 'brier diff', round(d, 4), '±', round(se, 4), roi(hi))
res['alt_model80'] = dict(n=n, p_model=hi.our_p.mean(), p_books=hi.fair.mean(), hit=hi.y.mean(), brier_diff=d, se=se, roi=roi(hi))

json.dump(res, open(OUT + 'nfl_props_live.json', 'w'), indent=1, default=str)
