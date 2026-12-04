"""Same-subset comparison: board prob vs archive-time market no-vig vs closing no-vig, on games where the
closing line equals the archived market line (spreads/totals) or any game (moneyline). Run after games_eval.py."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, numpy as np, pandas as pd
B=REPOS+'/fb-value-board/docs/'
def paired(a,b):
    d=np.asarray(a)-np.asarray(b); return d.mean(), d.std(ddof=1)/np.sqrt(len(d)), len(d)
for lg,p in [('NFL',B+'archive'),('CFB',B+'cfb/archive')]:
    ix=json.load(open(p+'/index.json')); rows=[]
    for w in ix['weeks']:
        if w.get('backfilled'): continue
        d=json.load(open(p+'/'+w['file']))
        for gid,g in d['games'].items():
            r=d['results'].get(gid)
            if not r or r.get('home_score') is None: continue
            res={(b['market'],b['side']):b for b in r.get('bets',[])}
            for b in g.get('bets',[]):
                rr=res.get((b['market'],b['side']))
                if not rr or rr.get('result') not in ('W','L') or rr.get('close_prob') is None: continue
                line_board = g['market']['spread'] if b['market']=='Spread' else g['market']['total']
                same = b['market']=='Moneyline' or (rr.get('close_line') is not None and abs(rr['close_line']-line_board)<1e-9)
                rows.append(dict(mk=b['market'],side=b['side'],p=b['prob'],m=b['market_prob'],c=rr['close_prob'],y=1.0*(rr['result']=='W'),same=same))
    df=pd.DataFrame(rows)
    keep={'Spread':'home','Total':'over','Moneyline':'home'}
    for mk,sd in keep.items():
        s=df[(df.mk==mk)&(df.side==sd)&df.same]
        if len(s)<5: continue
        bp=(s.p-s.y)**2; bm=(s.m-s.y)**2; bc=(s.c-s.y)**2
        print(f'{lg} {mk} same-line n={len(s)} Brier board {bp.mean():.4f} mkt {bm.mean():.4f} close {bc.mean():.4f} | board-close %.4f se %.4f | mkt-close %.4f se %.4f'%(paired(bp,bc)[:2]+paired(bm,bc)[:2]))
