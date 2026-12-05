"""Fix C9 (Dec 5, 2026): why the college board's live rushing projections (frozen archive weeks 8-13
of 2026) sit about 2.2 yards above the rebuilt bet-time chain. A look, not a test. Writes nothing.

    PFF_DATA_DIR=<pff-data clone> python experiments/cfb_live_rush_gap_diag.py

Compares, on the same player-games (rows chosen on the rebuilt chain, as in
cfb_late_season_level_diag.py section 2), the board's archived inputs ("why": shares, team carries,
ypc, def_ypc, chain, recent, dvp) with the rebuild's, step by step, and runs two counterfactual
rebuilds:
  A  the rebuilt bet-time chain (board's fit): walk_forward(bet-time table, first_test=2026)
  H  the same, but the calibration and volume fits read the game-day table for earlier seasons,
     as the live build does (players.build -> walk_forward(ptable)): seasons < 2026 game-day,
     2026 bet-time.
H - A isolates the fit's source; board - H is what the live inputs on the day add.
Also part 2: archive weeks 1-7 (backfilled) passing against the rebuild, step by step.
"""
from __future__ import annotations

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
import cfb_late_season_level_diag as LD  # noqa: E402
import cfb_shutout_test as X  # noqa: E402

TMP = Path("/tmp")


def cached(name, fn):
    f = TMP / f"c9_{name}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    x = fn()
    x.to_pickle(f)
    return x


def archive_why() -> pd.DataFrame:
    import glob
    import json
    rows = []
    for fn in sorted(glob.glob(str(HERE.parent / "docs" / "cfb" / "archive" / "2026_w*.json"))):
        d = json.load(open(fn))
        full = set(d.get("full") or [])
        for g, pl in d["players"].items():
            if g not in full:
                continue
            gi = d["games"].get(g, {})
            for p in pl:
                w = p.get("why") or {}
                pr = p.get("proj") or {}
                rows.append(dict(week=d["week"], game_id=gi.get("game_id"), player_id=int(p["id"]), status=p.get("status"),
                                 play_chance=p.get("play_chance"), b_rush=pr.get("rush_yds"), b_car=pr.get("carries"),
                                 b_pass=pr.get("pass_yds"), b_att=pr.get("pass_att"),
                                 pp_rush=(p.get("proj_played") or {}).get("rush_yds"), plus_rush=(p.get("avail_plus") or {}).get("rush_yds"),
                                 b_car_share=w.get("car_share"), b_car_hist=w.get("car_share_hist"), b_att_share=w.get("att_share"),
                                 b_ypc=w.get("ypc"), b_def_ypc=w.get("def_ypc"), b_ypa=w.get("ypa"), b_def_ypa=w.get("def_ypa"),
                                 b_chain_rush=(w.get("chain") or {}).get("rush_yds"), b_chain_car=(w.get("chain") or {}).get("carries"),
                                 b_rec_rush=(w.get("recent") or {}).get("rush_yds"), b_chain_pass=(w.get("chain") or {}).get("pass_yds"),
                                 b_rec_pass=(w.get("recent") or {}).get("pass_yds"),
                                 b_dvp_rush=(w.get("dvp") or {}).get("rush_yds"), b_dvp_pass=(w.get("dvp") or {}).get("pass_yds"),
                                 b_games=w.get("games")))
    return pd.DataFrame(rows)


def main():
    t, pinfo, games = X.G.table()
    tb = X.tables(t, True)
    A = cached("A", lambda: PL.walk_forward(tb, first_test=2026))
    H = cached("H", lambda: PL.walk_forward(pd.concat([t[t.season < 2026], tb[tb.season == 2026]], ignore_index=True), first_test=2026))
    G = cached("G", lambda: PL.walk_forward(t, first_test=2026))       # all game-day (hindsight active set)
    B = LD.board_2026()
    why = archive_why()
    x = B[B.played & (B.stat == "rush_yds")].merge(why, on=["week", "game_id", "player_id"], how="left")
    keep = ["game_id", "player_id", "group", "active", "car_share", "car_share_raw", "proj_team_car", "ypc", "def_ypc",
            "rush_yds_p", "carries_p", "rush_yds_proj", "carries_proj", "dvpf_rush_yds", "one_sum", "rush_yds_sum", "margin", "proj_total",
            "team_car_avg", "opp_car_allowed", "home", "wind"]
    A2 = A[keep].copy()
    A2["recent"] = (A2.rush_yds_sum / A2.one_sum.replace(0, np.nan)).fillna(0)
    j = x.merge(A2, on=["game_id", "player_id"]).merge(
        H[["game_id", "player_id", "rush_yds_proj"]].rename(columns={"rush_yds_proj": "H_proj"}), on=["game_id", "player_id"]).merge(
        G[["game_id", "player_id", "rush_yds_proj"]].rename(columns={"rush_yds_proj": "G_proj"}), on=["game_id", "player_id"])
    j = j[j.rush_yds_proj >= 20]
    j["b_team_car"] = j.b_chain_car / j.b_car_share.replace(0, np.nan)
    j["b_unshaded"] = j.pp_rush.fillna(j.b_rush - j.plus_rush.fillna(0))
    for live, h in j.groupby(j.week >= 8):
        lab = "weeks 8+ (frozen live)" if live else "weeks 1-7 (backfilled)"
        print(f"\nRUSHING {lab}: n={len(h)} (rebuilt chain >= 20, played)")
        cl = lambda s: W.cl(s, h.game_id)
        for name, s in [("board - A (the gap)", h.board - h.rush_yds_proj),
                        ("H - A (fit on game-day earlier seasons)", h.H_proj - h.rush_yds_proj),
                        ("G - A (all game-day)", h.G_proj - h.rush_yds_proj),
                        ("board - H (live inputs on the day)", h.board - h.H_proj),
                        ("board unshaded - board (Q/GTD shade)", h.b_unshaded - h.board),
                        ("result - board", h.actual - h.board), ("result - A", h.actual - h.rush_yds_proj), ("result - H", h.actual - h.H_proj)]:
            m, se = cl(s)
            print(f"   {name:45s} {m:+.2f} ± {se:.2f}")
        print("   step by step, board minus rebuild (mean, and share of rows that differ by more than 2%):")
        for name, b, a in [("car_share", h.b_car_share, h.car_share), ("car_share_hist (raw)", h.b_car_hist, h.car_share_raw),
                           ("team carries", h.b_team_car, h.proj_team_car), ("ypc", h.b_ypc, h.ypc), ("def_ypc", h.b_def_ypc, h.def_ypc),
                           ("chain carries", h.b_chain_car, h.carries_p), ("chain rush_yds", h.b_chain_rush, h.rush_yds_p),
                           ("recent rush_yds", h.b_rec_rush, h.recent), ("dvp factor", h.b_dvp_rush, h.dvpf_rush_yds)]:
            d = (b - a)
            rel = (d.abs() / a.abs().replace(0, np.nan) > 0.02).mean()
            print(f"   {name:22s} board {b.mean():8.3f} rebuild {a.mean():8.3f} diff {d.mean():+.3f}  rows differing {rel:.0%}")
    # the live inputs on the day: rows where the board's carry share differs from the rebuild's
    h = j[j.week >= 8].copy()
    h["dshare"] = h.b_car_share - h.car_share
    print("\nWeeks 8+, by how the live active set moved the player's carry share (board minus rebuild):")
    for lab, s in (("share up (a teammate listed out, a backup QB's runs zeroed)", h.dshare > 0.002),
                   ("same", h.dshare.abs() <= 0.002), ("share down (a regular back, a named starter)", h.dshare < -0.002)):
        x = h[s]
        r = [W.cl(x.actual - x[c], x.game_id) for c in ("board", "H_proj", "rush_yds_proj")]
        print(f"   {lab}: n={len(x)} result-board {r[0][0]:+.2f}±{r[0][1]:.2f} result-H {r[1][0]:+.2f}±{r[1][1]:.2f} result-A {r[2][0]:+.2f}±{r[2][1]:.2f}")
    return j


if __name__ == "__main__":
    main()
