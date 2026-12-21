"""RUNG_CAL (nflmodel/parlays.py, fitted on 2025's rungs) checked on 2026's live NFL alternate rungs
(data/props/prop_log.csv, one_sided=1, alternate markets; graded in prop_results.csv).
One row per player/stat/line (earliest 'flag' snapshot), each DK/FD price separately.
Compares Brier of: raw implied (vig in), RUNG_CAL(implied), implied/1.10 (flat margin), and the log's own 'fair'.
Also the college CFB_RUNG_CAL on data/props/cfb_prop_log.csv if graded results exist."""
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
import pandas as pd, numpy as np, json, sys
sys.path.insert(0,REPOS+'/fb-value-board')
D=REPOS+'/fb-value-board/data/props/'
RUNG_CAL = [(0.0, 0.0), (0.0561, 0.0361), (0.1651, 0.1326), (0.3225, 0.2868), (0.4978, 0.4456), (0.6767, 0.616),
            (0.8007, 0.7314), (0.885, 0.832), (0.9396, 0.8928), (0.9812, 0.9367), (1.0, 0.955)]
xs,ys=zip(*RUNG_CAL)
def imp(a):
    a=float(a); return 100/(a+100) if a>0 else -a/(-a+100)
a=pd.read_csv(_prop_log(D+'prop_log.csv'),low_memory=False); r=pd.read_csv(D+'prop_results.csv')
a=a[(a.one_sided==1)&a.market.str.endswith('_alternate')&(a.snapshot=='flag')]
a=a.merge(r[['row_id','result']],on='row_id')
a=a[a.result.isin(['win','loss'])]
a=a.sort_values('time').drop_duplicates(['game_id','player_id','stat','line','side'])
rows=[]
for t in a.itertuples():
    bk=json.loads(t.books)
    for b,v in bk.items():
        if b in ('draftkings','fanduel') and v and v[0] is not None:
            p=imp(v[0]); rows.append(dict(week=t.week,stat=t.stat,book=b,imp=p,cal=np.interp(p,xs,ys),flat=p/1.10,fair=t.fair,y=1.0*(t.result=='win')))
x=pd.DataFrame(rows)
print(f'NFL 2026 rungs: {len(x)} book-prices on {len(a)} rungs, weeks {x.week.min()}-{x.week.max()}, hit rate {x.y.mean():.3f}')
for c in ['imp','cal','flat']:
    print(f'  Brier {c:5s} {((x[c]-x.y)**2).mean():.5f}  mean {x[c].mean():.4f}')
d=((x.cal-x.y)**2)-((x.flat-x.y)**2); print(f'  RUNG_CAL - flat10%: {d.mean():+.5f} ± {d.std(ddof=1)/np.sqrt(len(d)):.5f} (rows not independent: ~2 books per rung, many rungs per player)')
x['band']=pd.cut(x.imp,[0,.1,.2,.35,.5,.65,.8,.9,.95,1])
print(x.groupby('band',observed=True).agg(n=('y','size'),implied=('imp','mean'),cal=('cal','mean'),hit=('y','mean')).round(3).to_string())
x.to_csv(WORK+'/A-football-games/nfl_rungs_2026.csv',index=False)
# The Parlays page's rung chance: RUNG_CAL chance moved W_RUNG=0.25 toward the model (our_p in the prop log),
# at most PULL_MAX=0.075, left at the books' when they are more than CONFLICT=0.25 apart.
rows=[]
for t in a.itertuples():
    bk=json.loads(t.books)
    ps=[imp(v[0]) for b,v in bk.items() if b in ('draftkings','fanduel') and v and v[0] is not None]
    if not ps or pd.isna(t.our_p): continue
    cal=float(np.mean([np.interp(p,xs,ys) for p in ps]))
    m=float(t.our_p); 
    nud=cal if abs(m-cal)>0.25 else cal+np.clip(0.25*(m-cal),-0.075,0.075)
    rows.append(dict(cal=cal,model=m,nud=nud,y=1.0*(t.result=='win')))
z=pd.DataFrame(rows)
for c in ['cal','nud','model']:
    print(f'  per-rung Brier {c:5s} {((z[c]-z.y)**2).mean():.5f} (n={len(z)})')
d=((z.nud-z.y)**2)-((z.cal-z.y)**2); print(f'  nudged - RUNG_CAL: {d.mean():+.6f} ± {d.std(ddof=1)/np.sqrt(len(d)):.6f}')
d=((z.model-z.y)**2)-((z.cal-z.y)**2); print(f'  model alone - RUNG_CAL: {d.mean():+.6f} ± {d.std(ddof=1)/np.sqrt(len(d)):.6f}')
