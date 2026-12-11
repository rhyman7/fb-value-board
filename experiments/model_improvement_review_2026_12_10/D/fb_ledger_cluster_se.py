"""Reviewer D: fb-value-board ledger CLV SE as shown (naive, ledger._rec) vs clustered by game.
Usage: python fb_ledger_cluster_se.py <fb repo> [nfl|cfb]"""
import sys, numpy as np, pandas as pd
R, lg = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "nfl")
base = f"{R}/data" + ("" if lg == "nfl" else "/cfb")
x = pd.read_csv(f"{base}/ledger.csv", dtype=str).merge(pd.read_csv(f"{base}/ledger_results.csv", dtype=str), on="row_id")
for col in ("clv", "units"):
    v = pd.to_numeric(x[col], errors="coerce"); m = v.notna(); v = v[m]; g = x.loc[m, "game_id"]
    n = len(v); mu = v.mean(); naive = v.std(ddof=1) / np.sqrt(n)
    cs = (v - mu).groupby(g).sum(); G = len(cs)
    cl = np.sqrt(G / (G - 1) * (cs ** 2).sum()) / n
    print(f"{lg} {col}: n={n} games={G} mean={mu:+.4f} naive SE={naive:.4f} clustered SE={cl:.4f} ratio={cl/naive:.2f}")
