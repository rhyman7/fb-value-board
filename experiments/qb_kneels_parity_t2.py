"""Plan T2 (fix H13, Dec 14, 2026): parity check of the quarterback kneel-down term now that it
reaches the board. QB rush-attempt Brier at the DraftKings/FanDuel main lines, 2026 weeks 10-14,
bet-time projections from the prop log (the last logged price before kickoff for each line), every
line graded on the official count (carries + kneels) from the box scores. With kneels (the H13 fit),
without (the plain fit, the row's off), and as priced Nov 10 - Dec 14 (the official width, 0 kneels).

    python experiments/qb_kneels_parity_t2.py      # run on a scratch copy: it rebuilds the board offline (rewrites docs/)

Result on Dec 14, 2026 (main + H13): 62 lines, 44 games, 27 QBs, over rate 0.403. Brier with 0.2586,
plain fit 0.2519, as priced 0.2515, books 0.2487; with minus as priced +0.0071 ± 0.0137 (by game).
"""
def _prop_log(path):
    """The NFL prop log became weekly files under data/props/prop_log/ on Dec 19, 2026 (review item B1).
    Given the old prop_log.csv path, hand pandas the weekly files joined, header once (same rows,
    same order as nflmodel.proplog.read_log). The old file is used if it still exists."""
    import glob as _g, io as _io, os as _os
    path = str(path)
    if _os.path.exists(path):
        return path
    files = sorted(_g.glob(_os.path.join(path[:-len(".csv")], "*.csv")))
    if not files:
        return path
    parts = []
    for i, f in enumerate(files):
        with open(f, newline="") as fh:
            t = fh.read()
        parts.append(t if i == 0 else t.split("\n", 1)[1] if "\n" in t else "")
    return _io.StringIO("".join(parts))

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nflmodel import kneels, pipeline, players, props as P  # noqa: E402

cap = {}
_proj, _board = kneels.project, players.board


def project(t, *a, **k):
    cap["kin"] = t[["game_id", "player_id", "season", "carries", "kneels", "played"]].copy()
    return _proj(t, *a, **k)


def board(pproj, *a, **k):
    cap["pproj"] = pproj.copy()
    return _board(pproj, *a, **k)


kneels.project, players.board = project, board
pipeline.run(refresh=False, with_backtest=False, verbose=False)
pp, K = cap["pproj"], cap["kin"]

log = pd.read_csv(_prop_log(ROOT / "data/props/prop_log.csv"), dtype={"player_id": str}, low_memory=False)
q = log[(log.stat == "carries") & (log.pos == "QB") & (log.market == "player_rush_attempts") & (log.season == 2026)
        & (log.side.astype(str).str.lower() == "over")]
q = q[pd.to_datetime(q.time, utc=True) < pd.to_datetime(q.commence, utc=True)]
q = q.sort_values("time").drop_duplicates(["game_id", "player_id", "line"], keep="last")
q = q[q.week.between(10, 14)]
K = K[K.played.astype(bool) & (K.season == 2026)].assign(official=lambda x: x.carries.fillna(0) + x.kneels.fillna(0))
q = q.merge(K[["game_id", "player_id", "official"]], on=["game_id", "player_id"])
q = q[q.official != q.line].assign(y=lambda x: (x.official > x.line).astype(float))
d = q.merge(pp.drop(columns=["carries_proj"], errors="ignore"), on=["game_id", "player_id"], suffixes=("", "_b"))
d["carries_proj"] = d["proj"].astype(float)
m, L, y, g = P.PropModel.load(), d["line"].to_numpy(float), d["y"].to_numpy(), d["game_id"].to_numpy()
ps = {"with kneels": m.probs(d, "carries", "QB", L)[0],
      "plain fit (off)": m.probs(d.drop(columns=["kneels_proj"]), "carries", "QB", L)[0],
      "as priced (0 kneels)": m.probs(d.assign(kneels_proj=0.0), "carries", "QB", L)[0],
      "books no-vig": pd.to_numeric(d["fair"], errors="coerce").to_numpy()}
print(f"lines {len(d)}, games {d.game_id.nunique()}, QBs {d.player_id.nunique()}, over rate {y.mean():.3f}")
for k, p in ps.items():
    print(f"  {k:22s} Brier {((p - y) ** 2).mean():.4f}  mean chance {p.mean():.3f}")
for k in ("plain fit (off)", "as priced (0 kneels)"):
    diff = (ps["with kneels"] - y) ** 2 - (ps[k] - y) ** 2
    s = pd.Series(diff).groupby(g).sum()
    print(f"  with kneels minus {k}: {diff.mean():+.4f} ± {s.std(ddof=1) * np.sqrt(len(s)) / len(diff):.4f} (clustered by game)")
