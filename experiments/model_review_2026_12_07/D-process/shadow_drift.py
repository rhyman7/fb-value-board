"""Shadow-log audit (read-only). Reads shadow-log branch clones in $REVIEW_WORK/D/shadow/<repo>/ (git clone --depth=1
--branch shadow-log). For each league file: rows per build day per column; for each column, which (kind, qty) it
differs from its own runner's baseline on (live@<shard> where stored, else live), with |diff| median/max and how many
differences are below the documented runner-rounding noise (<=0.011). Writes D/shadow_<repo>_<league>_qty.csv."""
import os, glob, pandas as pd, numpy as np
WORK = os.environ.get("REVIEW_WORK", os.path.expanduser("~/review/work"))
base = f"{WORK}/D/shadow"
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 800)
K = ["built", "kind", "key", "qty"]
for repo in ["fb-value-board", "bb-value-board"]:
    for f in sorted(glob.glob(f"{base}/{repo}/*/*.csv.gz")):
        d = pd.read_csv(f); lg = f.split("/")[-2]
        d["day"] = d.built.str[:10]
        print(f"\n===== {repo} {os.path.relpath(f, base)}: {len(d)} rows, {d.built.nunique()} builds")
        print(d.pivot_table(index="col", columns="day", values="value", aggfunc="size", fill_value=0).to_string())
        shard = d[d.col == "shard"].set_index(["built", "key"]).value.to_dict()
        live = d[d.col == "live"].set_index(K).value
        alts = {int(c.split("@")[1]): d[d.col == c].set_index(K).value for c in d.col.unique() if c.startswith("live@")}
        out = []
        for c in [c for c in d.col.unique() if c not in ("live", "shard") and not c.startswith("live@")]:
            x = d[d.col == c].set_index(K).value
            b = live.reindex(x.index)
            sh = pd.Series([shard.get((bt, c), 1) for bt in x.index.get_level_values(0)], index=x.index)
            for k, s in alts.items():
                m = s.reindex(x.index)
                use = (sh == k) & m.notna()
                b = b.where(~use, m)
            diff = (x - b).abs()
            g = pd.DataFrame({"diff": diff, "nan": x.isna() | b.isna()}).reset_index().groupby(["kind", "qty"])
            for (k, q), r in g:
                dd = r["diff"].dropna()
                out.append((c, k, q, len(r), int(r["nan"].sum()), float(dd.median()) if len(dd) else np.nan,
                            float(dd.max()) if len(dd) else np.nan, int((dd <= 0.011).sum())))
        o = pd.DataFrame(out, columns=["col", "kind", "qty", "n", "n_missing", "med", "max", "n_le_0.011"])
        o.to_csv(f"{WORK}/D/shadow_{repo}_{lg}_qty.csv", index=False)
        print(o.to_string(index=False))
