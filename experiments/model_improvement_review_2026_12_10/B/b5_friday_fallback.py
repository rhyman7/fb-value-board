"""B5 (read-only): what 'off' means for the Friday weight. NFL current-line games 2026 (last forecast-log row before
kickoff, early=0): average miss at weight 0.29 (what FRIDAY_WEIGHT=False restores), 0.156 (live) and 0 (market alone),
paired by game. Same inputs as experiments/model_review_2026_12_07/A-football-games/weight_since.py."""
import json, numpy as np, pandas as pd
B = "/home/claude/fb-value-board/"
ix = json.load(open(B + "docs/archive/index.json")); res = {}
for w in ix["weeks"]:
    d = json.load(open(B + "docs/archive/" + w["file"]))
    for gid, r in d["results"].items():
        if r.get("home_score") is not None: res[gid] = r["home_score"] - r["away_score"]
f = pd.read_csv(B + "data/forecast_log/nfl_2026.csv"); f["at"] = pd.to_datetime(f["at"]); f["ko"] = pd.to_datetime(f.kickoff).dt.tz_localize(None)
f = f[(f["at"] < f.ko) & f.market_spread.notna()]; f["res"] = f.game_id.map(res); f = f[f.res.notna()]
s0 = f.sort_values("at").groupby("game_id").tail(1); s0 = s0[s0.early != 1]
for cut in ["2026-01-01", "2026-11-19"]:
    s = s0[s0.ko >= cut]; e = lambda w: np.abs(s.res - (s.market_spread + w * (s.model_margin - s.market_spread)))
    for a, b in [(0.29, 0.156), (0.29, 0.0), (0.156, 0.0)]:
        d = e(a) - e(b); print(f"ko>={cut} n={len(d)} MAE w{a} - w{b} = {d.mean():+.3f} ± {d.std(ddof=1)/np.sqrt(len(d)):.3f}")
