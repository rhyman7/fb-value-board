"""Wong underdog teaser legs on 2026: (1) the live teaser log data/teasers/nfl_results.csv as committed;
(2) a wider check on the archived games (docs/archive, last line before kickoff, the board's market line, not
DK/FD's): underdog of +1.5 to +2.5 with total <= 49.5 (strategy), teased to +7.5..+8.5; a two-team teaser at -120 needs 73.9%/leg."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import pandas as pd, numpy as np
B=REPOS+'/fb-value-board/'
t=pd.read_csv(B+'data/teasers/nfl_results.csv')
print(t.groupby(['kind','qualifies']).result_bet.value_counts().unstack(fill_value=0))
print('weeks graded:',sorted(t.week.unique()), ' log rows:', len(pd.read_csv(B+'data/teasers/nfl_log.csv')))
g=pd.read_csv(WORK+'/A-football-games/NFL_archive_games.csv')
rows=[]
for r in g.itertuples():
    s=r.mkt_s  # home-favoured positive
    dog_line=abs(s); 
    if 1.5<=dog_line<=2.5 and r.mkt_t<=49.5:
        dog_margin = (r.hm if s<0 else -r.hm)   # dog's margin
        rows.append(dog_margin+dog_line+6>0)
rows=np.array(rows)
print(f'archive check: {len(rows)} qualifying dog legs, cleared {rows.mean():.3f} (break-even 0.739 at -120)')
