"""C3b: College ledger spread/total bets: how the line moved between the board's first view of the game and the flag,
for bets flagged 24-72h before kickoff vs the rest. Positive pre-flag move = the line moved in the bet's favour before
we flagged (i.e. the market moved AWAY from our side's view; the flag appeared because the price got 'better').
Lines from data/forecast_log/cfb_2026.csv (board consensus line, home-margin terms; live+backfill rows)."""
import os, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude") + "/fb-value-board/"
L = pd.read_csv(R + "data/cfb/ledger.csv"); Rr = pd.read_csv(R + "data/cfb/ledger_results.csv"); d = L.merge(Rr, on="row_id")
d["flag"] = pd.to_datetime(d.flagged_at); d["h"] = (pd.to_datetime(d.kickoff).dt.tz_localize(None) - d.flag).dt.total_seconds() / 3600
d = d[d.clv.notna() & d.market.isin(["Spread", "Total"])]
f = pd.read_csv(R + "data/forecast_log/cfb_2026.csv"); f["at"] = pd.to_datetime(f["at"]); f = f.sort_values("at")
out = []
for r in d.itertuples():
    g = f[f.game_id == r.game_id]
    if g.empty: continue
    col = "market_spread" if r.market == "Spread" else "market_total"
    pre = g[g["at"] <= r.flag]
    if pre.empty: continue
    first, atflag = pre[col].iloc[0], pre[col].iloc[-1]
    # bet's favour: spread home bet gains when home margin line falls (home gets more points?) -> use sign by side
    if r.market == "Spread": s = -1 if r.side == "home" else 1      # market_spread = expected home margin; lower is better for a home bettor
    else: s = 1 if r.side == "under" else -1                         # higher total is better for an under
    out.append(dict(mid=24 <= r.h < 72, pre_move=(atflag - first) * s, clv=r.clv, game=r.game_id))
o = pd.DataFrame(out)
for k, s in o.groupby("mid"):
    gm = s.groupby("game")[["pre_move", "clv"]].mean()
    print(f"flagged 24-72h={k}: n={len(s)} games={len(gm)}  line move first view->flag in bet's favour {s.pre_move.mean():+.2f} ± {gm.pre_move.std(ddof=1)/np.sqrt(len(gm)):.2f} pts; "
          f"share moved in favour {(s.pre_move>0).mean():.2f}; CLV {s.clv.mean()*100:+.2f}%")
