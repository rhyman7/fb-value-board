"""C2: When in the week does the board's side gain the most line value? Read-only.
fb-value-board data/forecast_log/<lg>_2026.csv, live rows only (backfill rows dropped), known-bad builds dropped.
For each game and each hours-to-kickoff window, take the LAST board row in that window: edge = proj_margin - market_spread
(home terms; the board's shown number vs its line), and the move to the last row before kickoff (the board's close):
toward = (close_spread - spread_then) * sign(edge), in points, for spreads; same for totals with proj_total/market_total.
Mean ± SE over games (one row per game per window, so no game is counted twice within a window).
Also prints the same with the RAW model (model_margin) in place of the blend.
"""
import os, sys, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude") + "/fb-value-board/"
bins = [(96, 400, ">96h"), (48, 96, "48-96h"), (24, 48, "24-48h"), (6, 24, "6-24h"), (1, 6, "1-6h")]
out = []
for lg, thr_s, thr_t in [("nfl", 1.5, 2.0), ("cfb", 3.0, 3.0)]:
    f = pd.read_csv(R + f"data/forecast_log/{lg}_2026.csv")
    kb = pd.read_csv(R + "data/forecast_log/known_bad.csv")
    f["at"] = pd.to_datetime(f["at"]); f["ko"] = pd.to_datetime(f.kickoff).dt.tz_localize(None)
    f = f[~f["at"].isin(set(pd.to_datetime(kb[kb.league == lg]["at"])))]
    f = f[(f.source == "live") & (f["at"] < f.ko) & f.market_spread.notna()].sort_values("at")
    f["h"] = (f.ko - f["at"]).dt.total_seconds() / 3600
    close = f.groupby("game_id").tail(1).set_index("game_id")
    close = close[close.h <= 3]  # need a board row within 3 h of kickoff to call it a close
    print(f"\n=== {lg.upper()} live board rows {len(f)}, games with a close row (<=3h) {len(close)}; kickoffs {f.ko.min():%m-%d} to {close.ko.max():%m-%d}")
    for mk, proj, mkt, thr in [("spread", "proj_margin", "market_spread", thr_s), ("spread-raw", "model_margin", "market_spread", thr_s * 2),
                               ("total", "proj_total", "market_total", thr_t), ("total-raw", "model_total", "market_total", thr_t * 2)]:
        for lo, hi, lab in bins:
            w = f[(f.h > lo) & (f.h <= hi) & f.game_id.isin(close.index)].groupby("game_id").tail(1).set_index("game_id")
            w = w[w[mkt].notna()]
            edge = w[proj] - w[mkt]
            tow = (close[mkt].reindex(w.index) - w[mkt]) * np.sign(edge)
            for t, s in [("all", tow), (f"|edge|>={thr}", tow[edge.abs() >= thr])]:
                s = s.dropna()
                if len(s) < 5: continue
                out.append(dict(lg=lg, market=mk, window=lab, filt=t, n=len(s), toward=s.mean(), se=s.std(ddof=1) / np.sqrt(len(s)),
                                pct_toward=(s > 0).mean(), pct_away=(s < 0).mean()))
o = pd.DataFrame(out)
pd.set_option("display.width", 200)
print(o.round(3).to_string(index=False))
o.to_csv(os.environ.get("REVIEW_WORK", "/home/claude/imprev/work") + "/C/c2_bet_timing.csv", index=False)
