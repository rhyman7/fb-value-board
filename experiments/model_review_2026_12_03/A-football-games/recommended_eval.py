"""Recommended list, each track on its own: data/recommended/<lg>_picks.csv + _results.csv (append-only, live).
CLV (EV at closing no-vig), ROI per 1-unit pick (x $10), W-L-P, and ungraded/pending picks."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import pandas as pd, numpy as np
D=REPOS+'/fb-value-board/data/recommended/'
def st(s):
    s=pd.to_numeric(s,errors='coerce').dropna()
    return f'{s.mean():+.4f} ± {s.std(ddof=1)/np.sqrt(len(s)):.4f} (n={len(s)})' if len(s)>1 else f'(n={len(s)})'
for lg in ['nfl','cfb']:
    p=pd.read_csv(D+f'{lg}_picks.csv'); r=pd.read_csv(D+f'{lg}_results.csv')
    x=p.merge(r,on='row_id',how='left')
    now=pd.Timestamp('2026-12-04',tz='UTC')
    x['ko']=pd.to_datetime(x.kickoff,utc=True)
    for t,g in x.groupby('track'):
        gr=g[g.result.notna()]
        missing=g[g.result.isna()&(g.ko<now-pd.Timedelta(hours=6))]
        print(f'{lg} {t:16s} picks {len(g):3d} graded {len(gr):3d} W-L-P {(gr.result=="W").sum()}-{(gr.result=="L").sum()}-{(gr.result=="P").sum()} '
              f'| ROI/unit {st(gr.units)} | $ at $10: {10*gr.units.sum():+.1f} | CLV {st(gr.clv)} | past kickoff but ungraded: {len(missing)}')
        if len(missing): print('     ungraded e.g.', missing[['row_id','kickoff','book']].head(4).to_dict('records'))
        print('     books:',g.book.value_counts().to_dict(), ' odds mean', round(g.odds.mean(),1), ' worse than -120:', int((g.odds<-120).sum()))
