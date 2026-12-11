"""F5: (a) Same-game pairs record: does our joint chance beat the plain product? (data/parlays/*_sgp_log.csv + nfl_sgp_results.csv)
(b) Weekly volume of counted ledger flags at DK/FD/Kalshi (current rules: no price rows without a Pinnacle line), and
    the dollars a $10 flat bettor would expect per week at the measured CLV, vs one 50% profit boost.
Read-only.
"""
import os, glob, pandas as pd, numpy as np
R = os.environ.get('REVIEW_REPOS', '/home/claude'); D = R + '/fb-value-board/data/'
print('== (a) same-game pairs')
for lg in ['nfl', 'cfb']:
    a = pd.read_csv(D+f'parlays/{lg}_sgp_log.csv')
    f = D+f'parlays/{lg}_sgp_results.csv'
    if not os.path.exists(f): print(f'  {lg}: no results file ({len(a)} logged)'); continue
    r = pd.read_csv(f); x = a.merge(r[['key', 'result']], on='key'); x = x[x.result.isin(['W', 'L'])]
    y = (x.result == 'W').astype(float)
    for k, z in [('all', x)] + list(x.groupby('kind')):
        yy = (z.result == 'W').astype(float)
        print(f'  {lg} {k:5s} n={len(z)} won {yy.mean():.3f} | joint chance {z.chance.mean():.3f} (Brier {np.mean((z.chance-yy)**2):.4f}) | '
              f'product {z["product"].mean():.3f} (Brier {np.mean((z["product"]-yy)**2):.4f}) | mean rho {z.rho.mean():+.3f}')
print('== (b) weekly flag volume, counted DK/FD/Kalshi rows, flagged since Dec 3 (current rules)')
for lg, pre in [('NFL', ''), ('CFB', 'cfb/')]:
    a = pd.read_csv(D+pre+'ledger.csv')
    a = a[a.book.str.lower().isin(['draftkings', 'fanduel', 'kalshi'])]
    a = a[~((a.tier == 'price') & (a.anchor.astype(str).str.lower() == 'consensus'))]
    print(f'  {lg}: rows per week (all time):', a.groupby('week').size().to_dict())
    s = a[pd.to_datetime(a.flagged_at) >= '2026-12-03']
    print(f'  {lg}: since Dec 3: {len(s)} rows, by tier {s.tier.value_counts().to_dict()}')
