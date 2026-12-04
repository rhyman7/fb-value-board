"""Does the college market-residual (STACK_MARGIN) projection reach the board?
Checks forecast_log/cfb_2026.csv rows logged after Nov 19, 2026 (STACK live): is proj_margin
exactly market_spread + weight*(model_margin - market_spread) (the plain blend)?"""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import pandas as pd, numpy as np
R=REPOS+'/fb-value-board/data/forecast_log/'
f=pd.read_csv(R+'cfb_2026.csv')
f['at']=pd.to_datetime(f['at'])
print(f.source.value_counts())
x=f[(f['at']>='2026-11-20')&f.market_spread.notna()&f.weight.notna()].copy()
x['blend']=x.market_spread+x.weight*(x.model_margin-x.market_spread)
x['dev']=(x.proj_margin-x.blend).abs()
for (src,early),g in x.groupby(['source','early']):
    print(src,early,len(g),'share |proj-blend|<=0.01:',round((g.dev<=0.011).mean(),3),'max dev',round(g.dev.max(),2),'weights',sorted(g.weight.unique())[:6])
y=f[(f['at']<'2026-11-19')&f.market_spread.notna()&f.weight.notna()].copy()
y['dev']=(y.proj_margin-(y.market_spread+y.weight*(y.model_margin-y.market_spread))).abs()
print('before Nov19', len(y), round((y.dev<=0.011).mean(),3))
