"""College 2026 forecast log: the board's projection (proj), the raw model and the market line against results,
current-line games, last forecast before kickoff. Also checks that proj == market + weight*(model-market),
i.e. that the market-residual margin (STACK_MARGIN, 'applied' Nov 19) is not what the board shows. Read-only."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import pandas as pd, numpy as np
D = REPOS+"/fb-value-board/data/"
f = pd.read_csv(D + "forecast_log/cfb_2026.csv"); f["at"] = pd.to_datetime(f["at"])
f["ko"] = pd.to_datetime(f.kickoff.str.replace("Z", ""))
f = f[(f["at"] < f.ko) & f.market_spread.notna() & f.weight.notna()]
resid = (f.market_spread + f.weight * (f.model_margin - f.market_spread) - f.proj_margin).abs()
for lab, m in (("before Nov 19", f["at"] < "2026-11-19"), ("from Nov 19 (STACK_MARGIN on)", f["at"] >= "2026-11-19")):
    x = resid[m & (f.early == 0)]
    print(f"{lab}: current-line rows {len(x)}, |proj - blend formula| median {x.median():.4f}, max {x.max():.4f}")
# scores: games_2026 (ESPN ids) -> abbreviations via teams_2026
g = pd.read_csv(D + "cfb/cache/games_2026.csv"); t = pd.read_csv(D + "cfb/cache/teams_2026.csv")
ab = None
for c in ("abbr", "abbreviation"):
    if c in t: ab = c
name = "school" if "school" in t else ("team" if "team" in t else t.columns[1])
amap = dict(zip(t[name], t[ab]))
g = g[g.home_score.notna()]
g["key"] = g.season.astype(str) + "_" + g.week.astype(int).map("{:02d}".format) + "_" + g.away_team.map(amap).astype(str) + "_" + g.home_team.map(amap).astype(str)
g["actual"] = g.home_score - g.away_score
last = f[f.early == 0].sort_values("at").groupby("game_id").tail(1).merge(g[["key", "actual"]], left_on="game_id", right_on="key")
print("matched games", len(last), "of", f.game_id.nunique())
print("corr(actual, market)", round(np.corrcoef(last.actual, last.market_spread)[0, 1], 3))
for lab, m in (("before Nov 19", last["at"] < "2026-11-19"), ("from Nov 19", last["at"] >= "2026-11-19")):
    x = last[m]
    e_p, e_m, e_r = (x.actual - x.proj_margin).abs(), (x.actual - x.market_spread).abs(), (x.actual - x.model_margin).abs()
    d = e_p - e_m
    print(f"{lab}: n={len(x)} avg miss board {e_p.mean():.3f}, market {e_m.mean():.3f}, raw model {e_r.mean():.3f}; board - market {d.mean():+.3f} ± {d.std(ddof=1)/np.sqrt(len(d)):.3f}")
