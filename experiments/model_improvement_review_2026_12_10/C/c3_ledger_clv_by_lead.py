"""C3: Ledger CLV and return by how long before kickoff the bet was flagged. Read-only.
fb-value-board data/ledger.csv + ledger_results.csv (NFL) and data/cfb/ (college), 2026 season, graded rows.
clv = the ledger's own clv column (close no-vig prob minus the bet's no-vig prob at flag, as the board grades it).
SE clustered by game (game means, then SE over games)."""
import os, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude") + "/fb-value-board/"
def cl(d, col):
    g = d.groupby("game_id")[col].sum(); n = d.groupby("game_id")[col].count()
    m = g.sum() / n.sum()
    # ratio estimator, clustered SE
    k = len(g); r = (g - m * n)
    se = np.sqrt(k / (k - 1) * (r ** 2).sum()) / n.sum() if k > 1 else np.nan
    return m, se
bins = [(0, 24, "<24h"), (24, 72, "24-72h"), (72, 144, "72-144h"), (144, 1000, ">144h")]
for lg, p in [("nfl", "data/"), ("cfb", "data/cfb/")]:
    L = pd.read_csv(R + p + "ledger.csv"); Rr = pd.read_csv(R + p + "ledger_results.csv")
    d = L.merge(Rr, on="row_id")
    d["h"] = (pd.to_datetime(d.kickoff).dt.tz_localize(None) - pd.to_datetime(d.flagged_at)).dt.total_seconds() / 3600
    d = d[d.clv.notna()]
    print(f"\n=== {lg.upper()} graded ledger rows with CLV: {len(d)} ({d.game_id.nunique()} games)")
    for lo, hi, lab in bins:
        s = d[(d.h >= lo) & (d.h < hi)]
        if len(s) < 5: print(f"  {lab:8s} n={len(s)}"); continue
        c, cse = cl(s, "clv"); u, use = cl(s, "units")
        print(f"  {lab:8s} n={len(s):4d} games={s.game_id.nunique():3d}  CLV {c*100:+.2f}% ± {cse*100:.2f}  units/bet {u:+.3f} ± {use:.3f}  tiers {s.tier.value_counts().to_dict()}")
    for t in sorted(d.tier.unique()):
        s = d[d.tier == t]; c, cse = cl(s, "clv")
        print(f"  tier {t:7s} n={len(s):4d} median lead {s.h.median():5.0f}h CLV {c*100:+.2f}% ± {cse*100:.2f}")
