"""Same as shadow_drift.py but only builds from 2026-12-05 (after the Dec 4 per-shard re-basing) and a compact
per-column summary: kinds/qtys moved (n rows) and max |diff|. Read-only."""
import os, glob, pandas as pd, numpy as np
WORK = os.environ.get("REVIEW_WORK", os.path.expanduser("~/review/work"))
base = f"{WORK}/D/shadow"; K = ["built", "kind", "key", "qty"]
for repo in ["fb-value-board", "bb-value-board"]:
    for f in sorted(glob.glob(f"{base}/{repo}/*/*.csv.gz")):
        d = pd.read_csv(f); d = d[d.built >= "2026-12-05"]
        if d.empty: continue
        print(f"\n===== {os.path.relpath(f, base)} builds>=Dec5: {d.built.nunique()}")
        shard = d[d.col == "shard"].set_index(["built", "key"]).value.to_dict()
        live = d[d.col == "live"].set_index(K).value
        alts = {int(c.split("@")[1]): d[d.col == c].set_index(K).value for c in d.col.unique() if c.startswith("live@")}
        for c in sorted(c for c in d.col.unique() if c not in ("live", "shard") and not c.startswith("live@")):
            x = d[d.col == c].set_index(K).value; b = live.reindex(x.index)
            sh = pd.Series([shard.get((bt, c), 1) for bt in x.index.get_level_values(0)], index=x.index)
            for k, s in alts.items():
                m = s.reindex(x.index); b = b.where(~((sh == k) & m.notna()), m)
            r = pd.DataFrame({"diff": (x - b).abs()}).reset_index()
            r = r[(r["diff"] > 0) | r["diff"].isna()]
            s = r.groupby(["kind", "qty"])["diff"].agg(["size", "max"])
            print(f"  {c}: " + "; ".join(f"{k}.{q} n={int(v['size'])} max={v['max']:.3g}" for (k, q), v in s.iterrows()))
