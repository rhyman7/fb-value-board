"""B8 (read-only): does all_off include the 'fitted' rows' reach-proof flips (NFL totals cap -> 0, CFB rung reading ->
face value, CFB TD margin -> 0)? For each build: numbers moved by a fitted row's column and by NO applied row's
column; share of them that all_off moves by the same amount."""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
LOG = Path("/home/claude/imprev/work/B/shadow/fb-value-board")
sys.path.insert(0, "/home/claude/fb-value-board/scripts"); import shadow_read as S
wl = json.load(open("/home/claude/fb-value-board/data/whats_live.json"))
applied = {r["id"] for r in wl["applied"]}; fitted = [r["id"] for r in wl["fitted"]]
K = ["kind", "key", "qty"]
for lg in ("nfl", "cfb"):
    D = S.read_league(LOG, lg)
    for b, d in D.groupby("built"):
        cols = set(d.col)
        fx = [f for f in fitted if f in cols]
        if not fx or "all_off" not in cols: continue
        idx_app = set()
        for c in cols & applied: idx_app |= set(map(tuple, d[d.col == c][K].values))
        ao = d[d.col == "all_off"].set_index(K).value
        for f in fx:
            x = d[d.col == f].set_index(K).value
            only = [i for i in x.index if i not in idx_app]
            if not only: continue
            same = sum(1 for i in only if i in ao.index and (np.isclose(ao[i], x[i]) or (pd.isna(ao[i]) and pd.isna(x[i]))))
            kinds = pd.Series([f"{i[0]}.{i[2]}" for i in only]).value_counts().head(3).to_dict()
            print(f"{lg} {str(b)[:16]} {f}: {len(only)} numbers moved only by it; all_off has the same value on {same} ({same/len(only):.0%}); {kinds}")
