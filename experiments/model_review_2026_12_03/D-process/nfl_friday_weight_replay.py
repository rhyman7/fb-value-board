"""Switch-off replay of the NFL Friday weight (and the model weight in general) on 2026 games logged
in data/forecast_log/nfl_2026.csv. Read-only. Scores: rhyman7/nfl/data/weeks/*.json (schedule homeScore/awayScore) plus the ledgers.
proj = market + w*(model - market) (checked against logged rows). Compared: logged w, game-day w 0.290, w=0 (market).
"""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import pandas as pd, numpy as np
D = REPOS+"/fb-value-board/data/"
sc = []
for f in ["ledger_results.csv", "bestbets_results.csv", "recommended/nfl_results.csv"]:
    r = pd.read_csv(D + f)
    r["game_id"] = r.row_id.str.split("|").map(lambda p: p[1] if p[0].startswith(("nfl_", "cfb_")) else p[0])
    sc.append(r[["game_id", "home_score", "away_score"]].dropna())
import json, glob
for wf in glob.glob(REPOS+"/nfl/data/weeks/*.json"):
    for g in json.load(open(wf))["schedule"]["games"]:
        if g.get("homeScore") is not None:
            sc.append(pd.DataFrame([{"game_id": g["id"], "home_score": g["homeScore"], "away_score": g["awayScore"]}]))
sc = pd.concat(sc).drop_duplicates("game_id", keep="last").set_index("game_id")
print("games with scores:", len(sc))
f = pd.read_csv(D + "forecast_log/nfl_2026.csv")
f["at"] = pd.to_datetime(f["at"]); f["ko"] = pd.to_datetime(f.kickoff.str.replace("Z", ""))
f = f[(f["at"] < f.ko) & f.weight.notna() & f.market_spread.notna()]
# check the formula
chk = (f.market_spread + f.weight * (f.model_margin - f.market_spread) - f.proj_margin).abs()
print("formula max abs diff", round(chk.max(), 3), "median", round(chk.median(), 4))
last = f.sort_values("at").groupby("game_id").tail(1)
last = last.join(sc, on="game_id", how="inner")
last["actual"] = last.home_score - last.away_score
# sign: market_spread is in home-margin terms if corr(actual, market) > 0
print("corr(actual, market_spread)", round(np.corrcoef(last.actual, last.market_spread)[0, 1], 3))
def report(g, label):
    m = g.market_spread; mod = g.model_margin; a = g.actual
    out = {}
    for name, w in [("logged", g.weight), ("gameday_0.290", 0.290), ("market_w0", 0.0)]:
        p = m + w * (mod - m)
        out[name] = (a - p).abs()
    d = out["logged"] - out["gameday_0.290"]
    d0 = out["logged"] - out["market_w0"]
    print(f"{label}: n={len(g)}  avg miss logged {out['logged'].mean():.3f}  gameday {out['gameday_0.290'].mean():.3f}  market {out['market_w0'].mean():.3f}")
    print(f"   logged - gameday = {d.mean():+.4f} ± {d.std(ddof=1)/np.sqrt(len(d)):.4f};  logged - market = {d0.mean():+.4f} ± {d0.std(ddof=1)/np.sqrt(len(d0)):.4f}")
post = last[(last["at"] >= "2026-11-19") & (last.early == 0)]
report(post, "Current-line games, last pre-kick forecast on/after Nov 19 (Friday weight on)")
pre = last[(last["at"] < "2026-11-19") & (last.early == 0)]
report(pre, "Current-line games before Nov 19 (game-day weight then)")
report(last, "All logged 2026 games with a score")
print("weights used post:", post.weight.round(3).value_counts().to_dict())
