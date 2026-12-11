"""C5: Prop Ladder - does the time a play is first logged matter, and would the later price be better? Read-only.
prop-ladder data/plays_log.json (main log), graded win/loss plays. For each play: lead = start - first_seen (hours).
ROI per $1 at the first logged price and at the last logged price (same result); true-prob drift = last_true - first_true;
price drift = implied(last_odds) - implied(first_odds) (positive = the price got shorter = market moved toward the play).
SEs clustered by game. Also an edge>=2% slice (the page's +EV threshold region)."""
import os, json, numpy as np, pandas as pd
P = os.environ.get("REVIEW_REPOS", "/home/claude") + "/prop-ladder/data/"
d = pd.DataFrame(json.load(open(P + "plays_log.json")).values())
d = d[(d.status == "graded") & d.result.isin(["win", "loss"])].copy()
def dec(o): return np.where(o > 0, 1 + o / 100, 1 + 100 / np.abs(o))
def imp(o): return 1 / dec(o)
d["roi_first"] = np.where(d.result == "win", dec(d.first_odds) - 1, -1.0)
d["roi_last"] = np.where(d.result == "win", dec(d.last_odds) - 1, -1.0)
d["px_drift"] = imp(d.last_odds) - imp(d.first_odds)
d["true_drift"] = d.last_true - d.first_true
d["lead"] = (pd.to_datetime(d.start) - pd.to_datetime(d.first_seen)).dt.total_seconds() / 3600
d["gap_last"] = (pd.to_datetime(d.start) - pd.to_datetime(d.last_seen)).dt.total_seconds() / 3600
def cl(s, col):
    g = s.groupby("game")[col]; tot, n = g.sum(), g.count(); m = tot.sum() / n.sum(); k = len(tot)
    return m, (np.sqrt(k / (k - 1) * ((tot - m * n) ** 2).sum()) / n.sum() if k > 1 else np.nan)
print(f"graded plays {len(d)}, games {d.game.nunique()}, {d.start.min()[:10]} to {d.start.max()[:10]}; sports {d.sport.value_counts().to_dict()}")
print(f"hours from last logged price to start: median {d.gap_last.median():.2f}, share > 1h {(d.gap_last>1).mean():.2f}")
rows = []
for sp in ["ALL"] + sorted(d.sport.unique()):
    s0 = d if sp == "ALL" else d[d.sport == sp]
    for lo, hi, lab in [(0, 3, "<3h"), (3, 12, "3-12h"), (12, 36, "12-36h"), (36, 1e4, ">36h")]:
        for flt in ["all", "edge>=2%"]:
            s = s0[(s0.lead >= lo) & (s0.lead < hi)]
            if flt != "all": s = s[s.first_edge >= 0.02]
            if len(s) < 50: continue
            rf, rfs = cl(s, "roi_first"); rl, rls = cl(s, "roi_last"); pdm, pds = cl(s, "px_drift"); td, tds = cl(s, "true_drift")
            rows.append(dict(sport=sp, lead=lab, filt=flt, n=len(s), games=s.game.nunique(), roi_first=f"{rf*100:+.1f}±{rfs*100:.1f}",
                             roi_last=f"{rl*100:+.1f}±{rls*100:.1f}", price_drift_pp=f"{pdm*100:+.2f}±{pds*100:.2f}", true_drift_pp=f"{td*100:+.2f}±{tds*100:.2f}"))
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).to_string(index=False))
