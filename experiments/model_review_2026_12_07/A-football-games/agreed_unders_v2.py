"""Model-agreed unders (strategy 4 / nfl_prop_under rule) on every 2026 NFL main-line prop the props log priced,
not only the 36 the Recommended track published: side=under, two-sided main line, model over chance < 0.35,
stats receptions, rec_yds, and RB rush_yds / rush attempts. Earliest 'flag' snapshot per player/stat/line,
price = the logged best of DK/FD. Flat ROI, and CLV from prop_results.clv_ev where graded."""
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
import pandas as pd, numpy as np
D=REPOS+'/fb-value-board/data/props/'
a=pd.read_csv(_prop_log(D+'prop_log.csv'),low_memory=False); r=pd.read_csv(D+'prop_results.csv')
a=a[(a.one_sided==0)&(a.side=='under')&(a.snapshot=='flag')].merge(r,on='row_id')
print('stats in log:',sorted(a.stat.unique()))
keep=a.stat.isin(['receptions','rec_yds'])|(a.stat.isin(['rush_yds','carries','rush_att'])&(a.pos=='RB'))
a=a[keep&a.result.isin(['win','loss','push'])]
a['p_over']=1-a.our_p-a.our_push.fillna(0)
a=a.sort_values('time').drop_duplicates(['game_id','player_id','stat','line'])
dec=lambda o: 1+o/100 if o>0 else 1+100/-o
se=lambda s: s.std(ddof=1)/np.sqrt(len(s))
for lab,g in [('agreed (over<0.35)',a[a.p_over<0.35]),('all unders',a),('over 0.35-0.5',a[(a.p_over>=0.35)&(a.p_over<0.5)])]:
    u=g.profit_flat.astype(float); c=g.clv_ev.dropna().astype(float)
    print(f'{lab:22s} n={len(g):4d} W-L {(g.result=="win").sum()}-{(g.result=="loss").sum()} ROI {u.mean():+.4f} ± {se(u):.4f} | CLV {c.mean():+.4f} ± {se(c):.4f} (n={len(c)}) | weeks {g.week.min()}-{g.week.max()}')
def cl(v,g):
    d=pd.DataFrame({'v':pd.to_numeric(v,errors='coerce'),'g':g}).dropna(); m=d.v.mean(); s=d.groupby('g').v.apply(lambda x:(x-m).sum()); G=len(s)
    return f'{m:+.4f} ± {np.sqrt((s**2).sum()*G/(G-1))/len(d):.4f} (n={len(d)}, games={G})'
for lab,g in [('agreed season',a[a.p_over<0.35]),('agreed week>=13',a[(a.p_over<0.35)&(a.week>=13)]),('all unders season',a)]:
    print('clustered',lab,'ROI',cl(g.profit_flat,g.game_id),'| CLV',cl(g.clv_ev,g.game_id))
