"""Did 2026 lines move toward the model from the first board view (mostly early lines) to the last pre-kickoff view?
data/forecast_log/<lg>_2026.csv (live+backfill, known-bad builds dropped). Gap = model_margin - first line (home terms).
Move toward model = (last line - first line) * sign(gap), in points. README claims +0.6 pts on 2+ gaps (NFL backtest)."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import pandas as pd, numpy as np, sys
CUT_LO,CUT_HI=(sys.argv[1],sys.argv[2]) if len(sys.argv)>2 else ('2000-01-01','2026-12-08')
B=REPOS+'/fb-value-board/data/forecast_log/'
for lg in ['nfl','cfb']:
    f=pd.read_csv(B+f'{lg}_2026.csv'); f['at']=pd.to_datetime(f['at']); f['ko']=pd.to_datetime(f.kickoff).dt.tz_localize(None)
    kb=pd.read_csv(B+'known_bad.csv'); f=f[~f['at'].isin(set(pd.to_datetime(kb[kb.league==lg]['at'])))]
    f=f[(f['at']<f.ko)&f.market_spread.notna()&(f.ko<pd.Timestamp(CUT_HI))&(f.ko>=pd.Timestamp(CUT_LO))].sort_values('at')
    a=f.groupby('game_id').head(1).set_index('game_id'); z=f.groupby('game_id').tail(1).set_index('game_id')
    gap=a.model_margin-a.market_spread; mv=(z.market_spread-a.market_spread)*np.sign(gap)
    hrs=(a.ko-a['at']).dt.total_seconds()/3600
    for thr in [0,1,2,3]:
        m=mv[gap.abs()>=thr]
        print(f'{lg} |gap|>={thr}: n={len(m):4d} move toward model {m.mean():+.3f} ± {m.std(ddof=1)/np.sqrt(len(m)):.3f} pts; toward {(m>0).mean():.2f} away {(m<0).mean():.2f}; median hours first view->kick {hrs[gap.abs()>=thr].median():.0f}')
