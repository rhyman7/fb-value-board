"""Reported only (fix E8, plan claude/plan-e8-books-price-props-2026-12-05.md): the 2026 live prop logs through
Dec 4, which the Dec 3 review used to find the lead, so not in the rule. First pricing of each NFL two-sided main
line (data/props/prop_log.csv + prop_results.csv) and each college line as first logged (docs/cfb/props/2026_w*.json).
Writes experiments/out/e8_books_price_live_2026_reported.json."""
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

import pandas as pd, numpy as np, json, glob, sys
sys.path.insert(0,'experiments'); sys.path.insert(0,'.')
from e8_books_price_test import cl, capped, CAP, NFL_CAP
lg=pd.read_csv(_prop_log('data/props/prop_log.csv'), low_memory=False); rs=pd.read_csv('data/props/prop_results.csv')
x=lg[(lg.side=='over')&(lg.one_sided==0)&(~lg.market.str.contains('alternate'))&lg.stat.isin(['pass_yds','rush_yds','rec_yds','receptions','carries'])].copy()
x['commence']=pd.to_datetime(x.commence, utc=True, errors='coerce')
x=x.merge(rs[['row_id','actual','result']],on='row_id',how='inner')
x=x[x.result.isin(['win','loss'])&x.actual.notna()]
x=x.sort_values('time').drop_duplicates(['game_id','player_id','stat','line'],keep='first')
x['hit']=(x.actual>x.line).astype(float); x['model']=x.our_p/(1-x.our_push).clip(lower=1e-9); x['A']=x.fair
x['B']=capped(x.model.values,x.A.values,CAP); x['P2']=capped(x.model.values,x.A.values,NFL_CAP)
out={}
def cmp(d,c,v):
    y=d.hit.values; m,se,n=cl((d[v]-y)**2-(d[c]-y)**2,d.game_id); return dict(n=n,diff=round(m,5),se=round(se,5))
out['nfl']={'rows':len(x),'weeks':sorted(x.week.unique().tolist()),'A_vs_model':cmp(x,'model','A'),'B_vs_model':cmp(x,'model','B'),'A_vs_P2':cmp(x[abs(x.model-x.A)<=.25],'P2','A'),'B_vs_P2':cmp(x[abs(x.model-x.A)<=.25],'P2','B')}
rows=[]
for f in sorted(glob.glob('docs/cfb/props/2026_w*.json')):
    for p in json.load(open(f))['props']:
        if p['alt'] or p['s'] not in ('pass_yds','pass_td','rush_yds','rec_yds') or p.get('y') is None or p['y']==p['L'] or p.get('fo') is None or p.get('po') is None or p.get('pu') is None or p['po']+p['pu']<=0: continue
        rows.append(dict(game_id=p['g'],stat=p['s'],hit=float(p['y']>p['L']),model=p['po']/(p['po']+p['pu']),A=p['fo']))
c=pd.DataFrame(rows); c['B']=capped(c.model.values,c.A.values,CAP)
out['cfb']={'rows':len(c),'A_vs_model':cmp(c,'model','A'),'B_vs_model':cmp(c,'model','B'),'A_vs_B(nudge)':cmp(c,'B','A'),'pass_td_A_vs_model':cmp(c[c.stat=='pass_td'],'model','A')}
print(json.dumps(out,indent=1))
json.dump(out,open('experiments/out/e8_books_price_live_2026_reported.json','w'),indent=1)
