"""Stacked provisional nudges vs none, NFL week 13 (the only finished games in the shadow log, read-only).
Last shadow build before kickoff per game; live vs all_off (every live row's flip at once; waiting rows stay off).
Measures: |result - proj_margin|, |total - proj_total|, home-win Brier on win_adj. Scores from nfl/data/weeks/13.json.
Paired differences (all_off - live) with SE across games. Power note printed."""
import os, json, pandas as pd, numpy as np
REPOS = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7")); WORK = os.environ.get("REVIEW_WORK", os.path.expanduser("~/review/work"))
d = pd.read_csv(f"{WORK}/D/shadow/fb-value-board/nfl/2026_w13.csv.gz"); d = d[d.kind == "game"]
sched = {g["id"]: g for g in json.load(open(f"{REPOS}/nfl/data/weeks/13.json"))["schedule"]["games"]}
live = d[d.col == "live"].pivot_table(index=["key", "built"], columns="qty", values="value").reset_index()
off = d[d.col == "all_off"].pivot_table(index=["key", "built"], columns="qty", values="value").reset_index()
rows = []
for key, g in live.groupby("key"):
    s = sched.get(key)
    if not s or s.get("homeScore") is None: continue
    ko = g.kickoff.iloc[0]
    g = g[pd.to_datetime(g.built).astype("int64") // 10**9 < ko]
    if g.empty: continue
    last = g.sort_values("built").iloc[-1]
    o = off[(off.key == key) & (off.built == last.built)]
    def val(q):
        v = o[q].iloc[0] if (len(o) and q in o and pd.notna(o[q].iloc[0])) else last[q]   # all_off stores only where it differs
        return v
    m = s["homeScore"] - s["awayScore"]; t = s["homeScore"] + s["awayScore"]; w = float(m > 0) if m != 0 else 0.5
    rows.append(dict(key=key, built=last.built, m=m, t=t,
        live_m=abs(m - last.proj_margin), off_m=abs(m - val("proj_margin")),
        live_t=abs(t - last.proj_total), off_t=abs(t - val("proj_total")),
        live_w=(last.win_adj - w) ** 2, off_w=(val("win_adj") - w) ** 2,
        mkt_m=abs(m - last.mkt_spread), mkt_t=abs(t - last.mkt_total)))
r = pd.DataFrame(rows); print(r.round(3).to_string(index=False))
for a in ("m", "t", "w"):
    x = r[f"off_{a}"] - r[f"live_{a}"]
    print(f"{a}: all_off - live = {x.mean():+.4f} ± {x.std(ddof=1)/np.sqrt(len(x)):.4f} (n={len(x)} games)")
for a in ("m", "t"):
    x = r[f"off_{a}"] - r[f"live_{a}"]; sd = x.std(ddof=1)
    print(f"{a}: paired SD {sd:.3f}; with ~85 games (weeks 13-18) SE ~ {sd/np.sqrt(85):.3f}")
