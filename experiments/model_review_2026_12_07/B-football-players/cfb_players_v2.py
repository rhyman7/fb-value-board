"""College player projections and props, 2026.
(a) cfb_prop_log (DK/FD college props, Nov 6 - Dec 3, 2026) graded from docs/cfb/archive actuals:
    model vs books' no-vig on two-sided main lines; the Parlays nudge (w=0.2, cap 3 pts); projection
    vs line vs actual; closing-line drift on the model's side.
(b) frozen board projections vs actuals (all 2026 weeks): bias, Typical, every-game floor.
(c) Questionable / Game Time Decision on the official conference reports: share who played,
    and whether the 66% / 64% shading leaves the expected volume right.
"""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, glob, re, pandas as pd, numpy as np
B = REPOS+'/fb-value-board/'

def cl(x, g):
    x = pd.Series(np.asarray(x, float)); g = pd.Series(np.asarray(g))
    m = x.mean(); s = (x - m).groupby(g).sum(); G = len(s)
    return m, np.sqrt((s ** 2).sum()) / len(x) * np.sqrt(G / (G - 1)), len(x), G

# ---------------- archive
acts, full, players, gdate = {}, set(), [], {}
for fn in sorted(glob.glob(B + 'docs/cfb/archive/2026_w*.json')):
    d = json.load(open(fn))
    for g, a in (d.get('actuals') or {}).items(): acts[g] = a
    full |= set(d.get('full') or [])
    for g, info in d['games'].items(): gdate[g] = info.get('date')
    for g, pl in d['players'].items():
        for p in pl: players.append(dict(p, week=d['week'], game=g))
print('archive games with actuals', len(acts), 'players', len(players))

# ---------------- (a) prop log
c = pd.read_csv(B + 'data/props/cfb_prop_log.csv', dtype={'player_id': str})
AMAP = {'pass_yds': ['pass_yds'], 'pass_td': ['pass_td'], 'rush_yds': ['rush_yds'], 'rec_yds': ['rec_yds'], 'receptions': ['receptions'], 'anytime_td': ['rush_td', 'rec_td']}
ys = []
for r in c.itertuples():
    g = acts.get(r.game_id)
    if not g: ys.append(np.nan); continue
    a = g.get(str(r.player_id))
    if a is None: ys.append(np.nan); continue          # void (or not graded)
    ys.append(float(sum(a.get(k) or 0 for k in AMAP[r.stat])))
c['actual'] = ys
c = c[c.actual.notna()].copy()
c['y'] = (c.actual > c.line).astype(float)
c = c[c.actual != c.line]
def two_sided(b):
    b = json.loads(b); return any(v[0] is not None and v[1] is not None for v in b.values())
c['two'] = c.books.map(two_sided)
c['pm'] = c.p_over / (1 - c.p_push)
print('graded college prop lines', len(c), 'main two-sided', ((~c.alt) & c.two).sum())
m = c[(~c.alt) & c.two & (c.stat != 'anytime_td')].copy()
m['q'] = m.fair_over + np.clip(0.2 * (m.pm - m.fair_over), -0.03, 0.03)       # the Parlays nudge
rows = []
for st, g in list(m.groupby('stat')) + [('ALL', m)]:
    d1 = (g.pm - g.y) ** 2 - (g.fair_over - g.y) ** 2
    d2 = (g.q - g.y) ** 2 - (g.fair_over - g.y) ** 2
    a, sa, n, G = cl(d1, g.game_id); b, sb, _, _ = cl(d2, g.game_id)
    rows.append(dict(stat=st, n=n, games=G, brier_model=round(((g.pm - g.y) ** 2).mean(), 4), brier_books=round(((g.fair_over - g.y) ** 2).mean(), 4),
                     model_minus_books=round(a, 4), se=round(sa, 4), nudge_minus_books=round(b, 5), nudge_se=round(sb, 5),
                     p_model=round(g.pm.mean(), 3), p_books=round(g.fair_over.mean(), 3), over_rate=round(g.y.mean(), 3)))
print('\nCOLLEGE main lines (two-sided), Brier vs books; nudge = Parlays leg price (w 0.2, cap 3 pts)')
print(pd.DataFrame(rows).to_string(index=False))
u = m.drop_duplicates(['game_id', 'player_id', 'stat'])
rows = []
for st, g in u.groupby('stat'):
    b, se, n, G = cl(g.actual - g.proj, g.game_id)
    rows.append(dict(stat=st, n=n, mean_proj=round(g.proj.mean(), 1), mean_line=round(g.line.mean(), 1), mean_actual=round(g.actual.mean(), 1),
                     actual_minus_proj=round(b, 2), se=round(se, 2), mae_proj=round((g.actual - g.proj).abs().mean(), 2), mae_line=round((g.actual - g.line).abs().mean(), 2)))
print('\nCOLLEGE projection vs line vs actual (main lines)'); print(pd.DataFrame(rows).to_string(index=False))
# alt rungs, high-probability
a = c[c.alt & c.two & (c.fair_over >= 0.7)]
d, se, n, G = cl((a.pm - a.y) ** 2 - (a.fair_over - a.y) ** 2, a.game_id)
print(f'\nCOLLEGE alt rungs with books >=70% (two-sided only): n={n} model {a.pm.mean():.3f} books {a.fair_over.mean():.3f} hit {a.y.mean():.3f}  Brier model-books {d:+.4f}±{se:.4f}')
a = c[c.alt & ~c.two & (c.pm >= 0.8)]
print(f'COLLEGE alt rungs over-only, model >=80%: n={len(a)} model {a.pm.mean():.3f} hit {a.y.mean():.3f}')

# closing drift: books' no-vig over at log vs at the game's final stored snapshot, same book line
def novig(o, u):
    imp = lambda x: 100 / (x + 100) if x > 0 else -x / (-x + 100)
    return imp(o) / (imp(o) + imp(u))
closing = {}
gaps = []
for f in glob.glob(B + 'data/props/history_cfb_live/2026/*.csv'):
    if f.endswith('fetched.csv'): continue
    x = pd.read_csv(f)
    if x.empty: continue
    x['side'] = x.side.str.lower()
    gaps.append((pd.to_datetime(x.commence.iloc[0]) - pd.to_datetime(x.snapshot.iloc[0])).total_seconds() / 60)
    x = x[x.market.isin(['player_pass_yds', 'player_rush_yds', 'player_reception_yds', 'player_pass_tds'])]
    pv = x.pivot_table(index=['event_id', 'player', 'market', 'book', 'line'], columns='side', values='price', aggfunc='last')
    if {'over', 'under'} <= set(pv.columns):
        pv = pv.dropna(subset=['over', 'under'])
        for k, o, u_ in zip(pv.index, pv.over, pv.under): closing[k] = novig(o, u_)
gaps = pd.Series(gaps)
print(f'\nCOLLEGE prop game files {len(gaps)}: last stored snapshot minutes before kickoff median {gaps.median():.0f}, share > 4 h {(gaps>240).mean():.2f}, share after kickoff {(gaps<0).mean():.2f}')
drift = []
for r in m.itertuples():
    b = json.loads(r.books)
    for bk, (o, u_) in b.items():
        if o is None or u_ is None: continue
        k = (r.event_id, r.player, r.market, bk, r.line)
        if k in closing:
            p0 = novig(o, u_); p1 = closing[k]
            side = 1 if r.pm > p0 else -1
            drift.append(dict(game=r.game_id, d=side * (p1 - p0), stat=r.stat))
dr = pd.DataFrame(drift)
mu, se, n, G = cl(dr.d, dr.game)
print(f'COLLEGE closing move on the model-favoured side (same book, same line): {mu*100:+.2f} pts ± {se*100:.2f} (n={n}, games={G}); toward {(dr.d>0).mean():.2f} away {(dr.d<0).mean():.2f}')

# ---------------- (b) board projections vs actuals
pp = pd.DataFrame(players)
rows = []
for r in pp.itertuples():
    a = (acts.get(r.game) or {}).get(str(r.id))
    played = a is not None
    for st in ['pass_yds', 'rush_yds', 'rec_yds', 'receptions', 'carries']:
        pj = (r.proj or {}).get(st)
        if not pj: continue
        fk = {'pass_yds': 'pass', 'rush_yds': 'rush', 'rec_yds': 'rec'}.get(st)
        fl = ((r.floor or {}).get(fk) or {}).get('floor') if fk and isinstance(r.floor, dict) else None
        rows.append(dict(week=r.week, game=r.game, id=r.id, pos=r.pos, status=r.status, stat=st, proj=pj,
                         typ=(r.typical or {}).get(st) if isinstance(r.typical, dict) else None, floor=fl,
                         actual=(a or {}).get(st) if played else np.nan, played=played, graded=r.game in full))
P = pd.DataFrame(rows)
P = P[P.graded]
print('\ncollege board player-stat rows on graded games', len(P), 'share with a box-score line', round(P.played.mean(), 3))
sig = P[P.played & (((P.stat == 'pass_yds') & (P.proj >= 120)) | ((P.stat.isin(['rush_yds', 'rec_yds'])) & (P.proj >= 20)) |
                    ((P.stat == 'receptions') & (P.proj >= 2)) | ((P.stat == 'carries') & (P.proj >= 6)))]
rows = []
for st, g in sig.groupby('stat'):
    b, se, n, G = cl(g.actual - g.proj, g.game)
    r = dict(stat=st, n=n, mean_proj=round(g.proj.mean(), 1), bias=round(b, 2), se=round(se, 2))
    t = g[g.typ.notna()]
    if len(t): r.update(reach_typical=round((t.actual >= t.typ).mean(), 3), n_typ=len(t))
    t = g[g.floor.notna()]
    if len(t): r.update(clear_floor=round((t.actual >= t.floor).mean(), 3), n_floor=len(t))
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
for lab, ss in [('LIVE weeks 8-13 (frozen live)', sig[sig.week >= 8]), ('weeks 8-13, proj>=1 no size filter', P[P.played & (P.week >= 8) & (P.proj >= 1) & P.stat.isin(['pass_yds','rush_yds','rec_yds','receptions','carries'])])]:
    print('\n', lab)
    for st, g in ss.groupby('stat'):
        b, se, n, G = cl(g.actual - g.proj, g.game); t = g[g.typ.notna()]
        print(f'   {st:10s} n={n:5d} bias {b:+6.2f} ± {se:4.2f}  typical reach {((t.actual >= t.typ).mean() if len(t) else float("nan")):.3f} (n={len(t)})')
print('bias by week (actual - proj):'); print(sig.groupby(['stat', 'week']).apply(lambda g: (g.actual - g.proj).mean(), include_groups=False).unstack().round(1).to_string())

# ---------------- (c) Questionable / GTD on the official reports
ca = json.load(open(B + 'data/cfb/availability/2026/conf_archive.json'))
norm = lambda s: re.sub(r'[^a-z]', '', re.sub(r'\b(jr|sr|ii|iii|iv|v)\b\.?', '', str(s or '').lower()))
rep = []
for conf, rs in ca.items():
    for r in rs:
        try: dte = pd.to_datetime(r['Week']).strftime('%b %d').replace(' 0', ' ')
        except Exception: continue
        ups = [r.get(k) for k in ('Initial', 'Update 1', 'Update 2') if r.get(k) not in (None, '-', '')]
        rep.append(dict(conf=conf, key=norm(r['Player']), date=dte, pregame=ups[-1] if ups else None, gameday=r.get('Game Day')))
rep = pd.DataFrame(rep)
pp['key'] = pp.name.map(norm)
pp['date'] = pp.game.map(gdate).str[4:].str.replace(' 0', ' ')
j = pp.merge(rep, on=['key', 'date'], how='inner')
j['played'] = [(acts.get(g) or {}).get(str(i)) is not None for g, i in zip(j.game, j.id)]
j = j[j.game.isin(full)]
print('\nofficial-report rows matched to board skill players on graded games:', len(j))
for col in ['pregame', 'gameday']:
    t = j[j[col].isin(['Questionable', 'Game Time Decision'])]
    print(f'  last {col} status Q/GTD: n={len(t)}', t.groupby(col).played.agg(['mean', 'count']).round(3).to_dict('index'),
          '| weeks 10+:', t[t.week >= 10].groupby(col).played.agg(['mean', 'count']).round(3).to_dict('index'))
# expected-volume check, weeks 10+ (shading live): the board shows Q players already shaded
t = j[(j.week >= 10) & (j.status == 'Questionable')]
rows = []
for r in t.itertuples():
    a = (acts.get(r.game) or {}).get(str(r.id)) or {}
    for st in ['rec_yds', 'rush_yds', 'receptions', 'carries']:
        pj = (r.proj or {}).get(st)
        if pj and pj >= 1: rows.append(dict(stat=st, proj=pj, actual=a.get(st, 0.0) if r.played else 0.0, played=r.played, game=r.game))
v = pd.DataFrame(rows)
if len(v):
    print('  board-shaded Q players (week 10+, matched to official report), sum(actual incl. zeros for sat)/sum(proj) by stat:',
          v.groupby('stat').apply(lambda g: f"{g.actual.sum()/g.proj.sum():.2f} (n={len(g)}, played {g.played.mean():.2f})", include_groups=False).to_dict())
base = P[(P.week >= 10) & P.status.isna() & P.stat.isin(['rec_yds', 'rush_yds', 'receptions', 'carries']) & (P.proj >= 1)].copy()
base['a0'] = base.actual.fillna(0)
print('  baseline non-designated players same weeks, sum(actual incl. zeros)/sum(proj):',
      base.groupby('stat').apply(lambda g: f"{g.a0.sum()/g.proj.sum():.2f} (n={len(g)}, box line {g.played.mean():.2f})", include_groups=False).to_dict())

# bootstrap the shaded-Q volume factor relative to the non-designated baseline (player-games resampled)
rng = np.random.default_rng(0)
vv = v.copy(); vv['pg'] = vv.game + vv.groupby('game').cumcount().astype(str)
res = {}
for st in ['rec_yds', 'rush_yds', 'receptions', 'carries']:
    g = v[v.stat == st]; bb = base[base.stat == st]
    br = bb.a0.sum() / bb.proj.sum()
    bs = []
    for _ in range(2000):
        s = g.sample(len(g), replace=True, random_state=rng.integers(1e9))
        bs.append(s.actual.sum() / s.proj.sum() / br)
    res[st] = (round(g.actual.sum() / g.proj.sum() / br, 2), round(np.std(bs), 2), len(g))
print('  shaded-Q volume relative to baseline (1.00 = shading right), (ratio, bootstrap SE, n):', res)
allq = v.assign(br=v.stat.map({st: base[base.stat == st].a0.sum() / base[base.stat == st].proj.sum() for st in res}))
allq['rel'] = allq.actual / (allq.proj * allq.br)
bs = [allq.sample(len(allq), replace=True, random_state=i).pipe(lambda s: s.actual.sum() / (s.proj * s.br).sum()) for i in range(2000)]
print(f'  pooled: {allq.actual.sum()/(allq.proj*allq.br).sum():.2f} ± {np.std(bs):.2f} (rows {len(allq)})')

# the nudge on games after it was applied (commence after 2026-11-13), i.e. not read when it was chosen
post = m[pd.to_datetime(m.commence, utc=True) > pd.Timestamp('2026-11-13T23:59Z')]
for st, g in list(post.groupby('stat')) + [('ALL', post)]:
    b, sb, n, G = cl((g.q - g.y) ** 2 - (g.fair_over - g.y) ** 2, g.game_id)
    a, sa, _, _ = cl((g.pm - g.y) ** 2 - (g.fair_over - g.y) ** 2, g.game_id)
    print(f'  post-Nov-13 {st}: n={n} games={G} nudge-books {b:+.5f}±{sb:.5f}  model-books {a:+.4f}±{sa:.4f}')
