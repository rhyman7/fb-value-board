"""B4 (read-only): the board's game numbers (market + weight x (model - market)) vs weight 0 (the market alone), 2026,
per league, spread and total, early-line vs current-line rows. Last forecast-log row before kickoff per game
(data/forecast_log/<lg>_2026.csv, live + backfill); results from docs/archive (NFL) and docs/cfb/archive (CFB).
Paired by game: |res - board| - |res - market| (negative = the model's blend helps). Also the 'unseen' slices."""
import json, os, numpy as np, pandas as pd
B = os.environ.get("REVIEW_REPOS", "/home/claude") + "/fb-value-board/"
def results(arch):
    ix = json.load(open(B + arch + "index.json")); res = {}
    for w in ix["weeks"]:
        d = json.load(open(B + arch + w["file"]))
        for gid, r in (d.get("results") or {}).items():
            if r.get("home_score") is not None: res[gid] = (r["home_score"] - r["away_score"], r["home_score"] + r["away_score"])
    return res
def pr(x):
    return f"{x.mean():+.3f} ± {x.std(ddof=1)/np.sqrt(len(x)):.3f} (n={len(x)})" if len(x) > 1 else f"n={len(x)}"
for lg, arch in (("nfl", "docs/archive/"), ("cfb", "docs/cfb/archive/")):
    res = results(arch)
    f = pd.read_csv(B + f"data/forecast_log/{lg}_2026.csv"); f["at"] = pd.to_datetime(f["at"]); f["ko"] = pd.to_datetime(f.kickoff).dt.tz_localize(None)
    f = f[(f["at"] < f.ko)]
    f = f[f.game_id.isin(res)]
    s = f.sort_values("at").groupby("game_id").tail(1).copy()
    s["m"] = s.game_id.map(lambda g: res[g][0]); s["t"] = s.game_id.map(lambda g: res[g][1])
    # sign: proj_margin is home margin; market_spread sign checked by correlation
    sgn = 1 if np.corrcoef(s.dropna(subset=["market_spread"]).market_spread, s.dropna(subset=["market_spread"]).m)[0, 1] > 0 else -1
    print(f"=== {lg}: games {len(s)}; market_spread sign vs home margin {sgn:+d}; weights {s.weight.round(3).value_counts().head(6).to_dict()}")
    a = s.dropna(subset=["market_spread", "proj_margin"])
    a = a.assign(dm=(a.m - a.proj_margin).abs() - (a.m - sgn * a.market_spread).abs())
    chk = (a.proj_margin - (sgn * a.market_spread + a.weight * (a.model_margin - sgn * a.market_spread))).abs()
    print("  board = market + w(model-market) on", round((chk < 0.02).mean(), 3), "of rows")
    t = s.dropna(subset=["market_total", "proj_total"]); t = t.assign(dt=(t.t - t.proj_total).abs() - (t.t - t.market_total).abs())
    for lab, sel in (("all", slice(None)), ("early=1", "early==1"), ("early=0 (current line)", "early==0"), ("ko<Nov19", "ko<'2026-11-19'"), ("ko>=Nov19", "ko>='2026-11-19'")):
        aa = a if lab == "all" else a.query(sel); tt = t if lab == "all" else t.query(sel)
        print(f"  [{lab}] margin board-mkt {pr(aa.dm)}   total board-mkt {pr(tt.dt)}")
    print("  share of games where board margin != market by >0.25:", round(((a.proj_margin - sgn * a.market_spread).abs() > 0.25).mean(), 3),
          " mean |board - market| margin", round((a.proj_margin - sgn * a.market_spread).abs().mean(), 2), "total", round((t.proj_total - t.market_total).abs().mean(), 2))
