"""Floors strategy on 2026 NFL (out of sample: the floor rules were set on 2025, PROPS.md Nov 5).
Floors from the frozen weekly archive (docs/archive/<wk>.json players[].floor, as shown before kickoff).
Rungs: data/props/prop_log.csv alternate over rungs (one_sided=1), earliest 'flag' snapshot, graded in prop_results.csv.
For each player-stat with a floor, the highest rung whose line is below the floor ('under-floor top rung'),
each DK/FD price: hit rate, RUNG_CAL chance, flat ROI at that price."""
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
B=REPOS+'/fb-value-board/'
RUNG_CAL = [(0.0, 0.0), (0.0561, 0.0361), (0.1651, 0.1326), (0.3225, 0.2868), (0.4978, 0.4456), (0.6767, 0.616),
            (0.8007, 0.7314), (0.885, 0.832), (0.9396, 0.8928), (0.9812, 0.9367), (1.0, 0.955)]
xs,ys=zip(*RUNG_CAL)
imp=lambda a: 100/(a+100) if a>0 else -a/(-a+100)
dec=lambda a: 1+a/100 if a>0 else 1+100/-a
fl={}
for f in sorted(glob.glob(B+'docs/archive/2026_w*.json')):
    d=json.load(open(f))
    for gid,pl in d['players'].items():
        for p in pl:
            for k,v in (p.get('floor') or {}).items():
                st={'pass':'pass_yds','rush':'rush_yds','rec':'rec_yds'}.get(k)
                if st and v and v.get('floor') is not None: fl[(p['game'],p['id'],st)]=v['floor']
a=pd.read_csv(_prop_log(B+'data/props/prop_log.csv'),low_memory=False); r=pd.read_csv(B+'data/props/prop_results.csv')
a=a[(a.one_sided==1)&a.market.str.endswith('_alternate')&(a.snapshot=='flag')].merge(r[['row_id','result']],on='row_id')
a=a[a.result.isin(['win','loss'])].sort_values('time').drop_duplicates(['game_id','player_id','stat','line'])
a['floor']=[fl.get((g,p,s)) for g,p,s in zip(a.game_id,a.player_id,a.stat)]
a=a[a.floor.notna()&(a.line<a.floor)]
top=a.sort_values('line').groupby(['game_id','player_id','stat']).tail(1)
rows=[]
for t in top.itertuples():
    for b,v in json.loads(t.books).items():
        if b in('draftkings','fanduel') and v and v[0] is not None:
            y=t.result=='win'; rows.append(dict(g=t.game_id,week=t.week,book=b,stat=t.stat,imp=imp(v[0]),cal=np.interp(imp(v[0]),xs,ys),y=1.0*y,units=(dec(v[0])-1) if y else -1.0))
x=pd.DataFrame(rows)
se=lambda s: s.std(ddof=1)/np.sqrt(len(s))
print(f'NFL 2026 top under-floor rungs: {len(top)} rungs, {len(x)} book prices, {x.imp.mean():.3f} implied, {x.cal.mean():.3f} RUNG_CAL chance, hit {x.y.mean():.3f}; flat ROI {x.units.mean():+.4f} ± {se(x.units):.4f}')
for s,g in x.groupby('stat'): print(f'  {s}: n={len(g)} hit {g.y.mean():.3f} cal {g.cal.mean():.3f} ROI {g.units.mean():+.4f} ± {se(g.units):.4f}')
# all under-floor rungs
rows=[]
for t in a.itertuples():
    for b,v in json.loads(t.books).items():
        if b in('draftkings','fanduel') and v and v[0] is not None:
            y=t.result=='win'; rows.append(dict(imp=imp(v[0]),cal=np.interp(imp(v[0]),xs,ys),y=1.0*y,units=(dec(v[0])-1) if y else -1.0))
z=pd.DataFrame(rows); print(f'All under-floor rungs: {len(z)} prices, hit {z.y.mean():.3f}, RUNG_CAL {z.cal.mean():.3f}, ROI {z.units.mean():+.4f} ± {se(z.units):.4f} (correlated)')

def cl(v,g):
    d=pd.DataFrame({'v':v,'g':g}).dropna(); m=d.v.mean(); s=d.groupby('g').v.apply(lambda x:(x-m).sum()); G=len(s)
    return f'{m:+.4f} ± {np.sqrt((s**2).sum()*G/(G-1))/len(d):.4f} (n={len(d)}, games={G})'
print('clustered by game: ROI', cl(x.units,x.g), '| hit - RUNG_CAL', cl(x.y-x.cal,x.g), '| hit - implied', cl(x.y-x.imp,x.g))
for b,gb in x.groupby('book'): print('  book',b,'ROI',cl(gb.units,gb.g))
w=x[x.week>=13]; print('week 13 (since Dec 3): ROI', cl(w.units,w.g) if len(w)>2 else len(w), 'hit', round(w.y.mean(),3))
