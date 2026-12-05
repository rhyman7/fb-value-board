"""Diagnosis behind fix E6 (Dec 5, 2026), run before the plan was written. A look, not a test.

    PFF_DATA_DIR=<pff-data clone> python experiments/cfb_late_season_level_diag.py

Plan: Project doc claude/plan-cfb-late-season-level-2026-12-05.md ("Correction"). Prints:
  1. the Dec 3 review's lead, reproduced: the board's frozen 2026 projections (docs/cfb/archive)
     against box scores, rows chosen on the board's number;
  2. the board against the rebuilt bet-time chain with the board's fit (first_test=2026), rows chosen
     on the chain, archive weeks 1-7 (backfilled) and 8+ (frozen live) apart;
  3. result minus projection on the rebuilt bet-time chain (tests' fit), weeks 1-7 against 8+, by season;
  4. result minus projection for posted players at the 2023-25 DK/FD main lines.
Writes nothing.
"""
from __future__ import annotations

import glob
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
from cfbmodel import players as PL  # noqa: E402
import cfb_bettime_widths_test as W  # noqa: E402
import cfb_props_real_lines as R  # noqa: E402
import cfb_shutout_test as X  # noqa: E402

STATS = {"pass_yds": 120, "rec_yds": 20, "rush_yds": 20, "receptions": 2, "carries": 6}


def board_2026() -> pd.DataFrame:
    rows = []
    for fn in sorted(glob.glob(str(HERE.parent / "docs" / "cfb" / "archive" / "2026_w*.json"))):
        d = json.load(open(fn))
        full = set(d.get("full") or [])
        for g, pl in d["players"].items():
            if g not in full:
                continue
            gi = d["games"].get(g, {})
            acts = (d.get("actuals") or {}).get(g) or {}
            for p in pl:
                a = acts.get(str(p["id"]))
                for st in STATS:
                    pj = (p.get("proj") or {}).get(st)
                    if pj is not None:
                        rows.append(dict(week=d["week"], game_id=gi.get("game_id"), player_id=int(p["id"]), pos=p["pos"], stat=st, board=pj,
                                         actual=(a or {}).get(st) if a else np.nan, played=a is not None))
    return pd.DataFrame(rows)


def main():
    t, pinfo, games = X.G.table()
    bt = X.walk("cur", t, True)
    bf = PL.walk_forward(X.tables(t, True), first_test=2026)
    B = board_2026()
    x = B[B.played]
    print("1. Lead (board's number, rows chosen on it, players with a box line)")
    for st, g in x.groupby("stat"):
        g = g[(g.board >= STATS[st]) & ((st != "pass_yds") | (g.pos == "QB"))]
        m, se = W.cl(g.actual - g.board, g.game_id)
        print(f"   {st}: n={len(g)} result - board {m:+.2f} ± {se:.2f}")
    print("2. Board vs rebuilt chain (board's fit), rows chosen on the chain")
    cols = ["game_id", "player_id", "group", "att_share"] + [s + "_proj" for s in STATS]
    j = x.merge(bf[cols], on=["game_id", "player_id"])
    for st in STATS:
        g = j[j.stat == st]
        g = g[(g.att_share == 1) & (g["group"] == "QB")] if st == "pass_yds" else g[g[st + "_proj"] >= STATS[st]]
        for live, h in g.groupby(g.week >= 8):
            a, sa = W.cl(h.actual - h.board, h.game_id)
            b, sb = W.cl(h.actual - h[st + "_proj"], h.game_id)
            d, sd = W.cl(h.board - h[st + "_proj"], h.game_id)
            print(f"   {st} {'weeks 8+ (live)' if live else 'weeks 1-7 (backfilled)'}: n={len(h)} result-board {a:+.2f}±{sa:.2f} "
                  f"result-rebuilt {b:+.2f}±{sb:.2f} board-rebuilt {d:+.2f}±{sd:.2f}")
    print("3. Rebuilt bet-time chain (tests' fit): result minus projection, weeks 1-7 and 8+")
    pl = bt[bt.played.astype(bool) & (bt.appeared == 1)].copy()
    pl["half"] = np.where(pl.week >= 8, "wk8+", "wk1-7")
    for name, sel, st in (("QB passing, projected starter", (pl.group == "QB") & (pl.att_share == 1), "pass_yds"),
                          ("receiving, projection >= 20", pl.rec_yds_proj >= 20, "rec_yds"),
                          ("RB rushing, projection >= 20", (pl.group == "RB") & (pl.rush_yds_proj >= 20), "rush_yds")):
        y = pl[sel]
        tb = (y[st] - y[st + "_proj"]).groupby([y.season, y.half]).mean().unstack().round(2)
        tb["diff"] = (tb["wk8+"] - tb["wk1-7"]).round(2)
        print("   " + name)
        print(tb.T.to_string())
    print("4. Posted players at the DK/FD main lines (rebuilt bet-time chain, players with a box line)")
    for s in (2023, 2024, 2025):
        w, _ = W.main_lines(s, games)
        R.set_season(s)
        fr = R.player_frame(bt, pinfo)
        for st, grps in (("pass_yds", ["QB"]), ("rec_yds", ["WR", "TE", "RB"]), ("rush_yds", ["RB", "QB"])):
            xx = w[w.stat == st].merge(fr, on=["game_id", "nname"], how="inner")
            for g in grps:
                y = xx[(xx["group"] == g) & (xx.appeared == 1)]
                if st == "pass_yds":
                    y = y[y.started == 1]
                if len(y) < 30:
                    continue
                b, se = W.cl(y[st] - y[st + "_proj"], y.game_id)
                print(f"   {s} {st} {g}: n={len(y)} result-projection {b:+.2f}±{se:.2f} projection-line {(y[st + '_proj'] - y.line).mean():+.2f} over rate {(y[st] > y.line).mean():.3f}")


if __name__ == "__main__":
    main()
