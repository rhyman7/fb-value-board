"""A2: 'a DK/FD price that beats Pinnacle's no-vig' at each snapshot of the week, per book and segment.

Reuses experiments/pinnacle_grade.py (curves, shop, clv, outcome) read-only. For every snapshot kind
(open = Mon 12:00 UTC, wed/fri = 16:00 UTC, close = last before kickoff) every DK and FD quote whose EV at
its own line vs Pinnacle's no-vig at the SAME snapshot (carried by the board's key-number curve) is >= T is a
bet (DK and FD kept apart, so one game can give two bets). CLV = EV at Pinnacle's close. SE clustered by game.
Writes work/A/a2_bets_<league>.csv. No API calls. Run from the fb-value-board clone.
"""
import sys, os, json
import numpy as np, pandas as pd
REPO = os.environ.get('REVIEW_REPOS', '/home/claude') + '/fb-value-board'
sys.path.insert(0, REPO); sys.path.insert(0, REPO + '/experiments')
os.chdir(REPO)
import pinnacle_grade as PG
from nflmodel import market as M, marketbackfill as MB
WORK = os.environ.get('REVIEW_WORK', '/home/claude/imprev/work') + '/A'
lgname = sys.argv[1]; seasons = [int(s) for s in sys.argv[2:]]
lg = PG.League(lgname); games = lg.games()
PG.FALLBACK.update(dict(zip(games["game_id"], games["spread_line"])))

def kind_quotes(season, names, g):
    rows = pd.concat([MB.load(lgname, season), MB.load_kinds(lgname, season, ("wed", "fri"))], ignore_index=True)
    want = {'open': dict(zip(g.game_id, g.kickoff.map(MB.open_time)))}
    for k, wd in MB.MIDWEEK.items():
        want[k] = dict(zip(g.game_id, g.kickoff.map(lambda t: MB.midweek_time(t, wd))))
    parts = {k: [] for k in ('open', 'wed', 'fri', 'close')}
    for (kind, req), x in rows.groupby(['kind', 'requested']):
        m = M.match_games(x, g, lgname, names); m = m[m.game_id.notna()]
        if kind != 'close':
            m = m[m.game_id.map(want[kind]) == req]
        parts[kind].append(m)
    return {k: M.latest(pd.concat(v, ignore_index=True)) for k, v in parts.items() if v}

out = []
for s in seasons:
    names = lg.team_names(s)
    g = games[games.season == s][['game_id', 'home_team', 'away_team', 'kickoff']].copy()
    g['kickoff'] = pd.to_datetime(g.kickoff, utc=True)
    Q = kind_quotes(s, names, g)
    if 'close' not in Q: continue
    dist = lg.bets.fit_distribution(games, s)
    played = games[games.played].set_index('game_id')
    for kind, q in Q.items():
        df = PG.anchor_rows(q)
        df = df[df.game_id.isin(played.index)].reset_index(drop=True)
        if df.empty: continue
        shopped = lg.shop(df, dist, q)
        for (gid, market, side), qs in shopped.items():
            r = played.loc[gid]
            for qq in qs:
                if qq['book'] not in PG.RETAIL or qq.get('ev_line') is None or qq['ev_line'] < 0.0: continue
                res = PG.outcome(market, side, qq['line'], r['result'], r['total'])
                out.append(dict(season=s, week=r.get('week', np.nan), game_id=gid, kind=kind, market=market, side=side,
                                book=qq['book'], line=qq['line'], odds=qq['odds'], ev=qq['ev_line'], res=res,
                                profit=PG._profit(res, qq['odds']),
                                clv=PG.clv(lg, dist, Q['close'], gid, market, side, qq['line'], qq['odds']),
                                spread=r['spread_line'], total_line=r['total_line']))
    print(lgname, s, {k: len(v) for k, v in Q.items()}, len(out), flush=True)
B = pd.DataFrame(out); os.makedirs(WORK, exist_ok=True)
B.to_csv(f'{WORK}/a2_bets_{lgname}.csv', index=False); print('rows', len(B))
