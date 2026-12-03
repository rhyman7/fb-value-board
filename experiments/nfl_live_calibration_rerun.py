"""Rerun of the live-calibration test with measures that fit the question (Dec 3, 2026).

Plan, written before the run: Project doc claude/plan-nfl-live-calibration-rerun-2026-12-03.md. Same two
versions and pieces as experiments/nfl_live_calibration_test.py; that run judged the projection on
average miss, which rewards a projection that runs low on skewed stats.

Tuning gate (all four): squared miss on 2017-21, yardage and volume; Brier at the 2023-24 main lines,
yardage and volume (already seen). Holdout (five a piece, each better by one standard error): squared
miss on 2022-25, yardage and volume; Brier at the 2025 main lines, yardage and volume; Brier at the
floor rungs (over-only alternate yardage rungs the books read at 65-95%), 2023-25. Reported only: bias,
average miss, the 2026 live log by piece.

    python experiments/nfl_live_calibration_rerun.py     # writes experiments/out/nfl_live_calibration_rerun.json
"""
from __future__ import annotations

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
from nflmodel import props as P  # noqa: E402
import nfl_live_calibration_test as L  # noqa: E402

OUT = HERE / "out" / "nfl_live_calibration_rerun.json"
TUNE, HOLD, PIECES, KEY = L.TUNE, L.HOLD, L.PIECES, L.KEY


def sq_miss(cur, a, stat, groups, seasons):
    c = cur[cur.season.isin(seasons) & cur["group"].isin(groups)]
    j = c[KEY + ["played", "active", "active_pre", stat, stat + "_proj"]].merge(a[KEY + [stat + "_proj"]], on=KEY, suffixes=("_cur", "_a"))
    j = j[j.played.astype(bool) & (j.active == 1) & (j.active_pre == 1)]
    lo = P.SPECS[stat].min_proj or 0.0
    j = j[(j[stat + "_proj_cur"] >= lo) | (j[stat + "_proj_a"] >= lo)]
    y, pc, pa = j[stat].to_numpy(float), j[stat + "_proj_cur"].to_numpy(float), j[stat + "_proj_a"].to_numpy(float)
    m, se, n = L.cl((y - pa) ** 2 - (y - pc) ** 2, j.game_id)
    return {"n": n, "diff": m, "se": se, "rmse_current": float(np.sqrt(((y - pc) ** 2).mean())), "rmse_a": float(np.sqrt(((y - pa) ** 2).mean())),
            "bias_current": float((y - pc).mean()), "bias_a": float((y - pa).mean()),
            "avg_miss_current": float(np.abs(y - pc).mean()), "avg_miss_a": float(np.abs(y - pa).mean())}


def main():
    cur, a = L.build()
    model = P.PropModel.load()
    lines = {s: L.season_lines(s) for s in (2023, 2024, 2025)}
    named = {s: (L.named(cur, s), L.named(a, s)) for s in (2023, 2024, 2025)}
    res = {"plan": "claude/plan-nfl-live-calibration-rerun-2026-12-03.md", "tuning": TUNE, "holdout": HOLD, "pieces": {}, "accounting": {}}

    def lines_block(seasons, stat, groups, which=0, ref="fair"):
        parts = [L.at_lines(lines[s][which], *named[s], model, stat, groups, ref=ref) for s in seasons]
        parts = [p for p in parts if p is not None]
        return L.brier_block(pd.concat(parts, ignore_index=True) if parts else None), {s: (0 if p is None else int(len(p))) for s, p in zip(seasons, [L.at_lines(lines[s][which], *named[s], model, stat, groups, ref=ref) for s in seasons])}

    for piece, pc in PIECES.items():
        g = pc["groups"]
        t = {"T1_sq_miss_yards_2017_21": sq_miss(cur, a, pc["yards"], g, TUNE), "T2_sq_miss_volume_2017_21": sq_miss(cur, a, pc["volume"], g, TUNE),
             "T3_lines_2023_24_yards": lines_block((2023, 2024), pc["yards"], g)[0], "T4_lines_2023_24_volume": lines_block((2023, 2024), pc["volume"], g)[0]}
        r = {"tuning": t, "tuning_better": {k: bool(v["diff"] < 0) for k, v in t.items()}}
        r["to_holdout"] = bool(all(r["tuning_better"].values()))
        if r["to_holdout"]:
            fr, fr_rows = lines_block((2023, 2024, 2025), pc["yards"], g, which=1, ref="imp")
            h = {"1_sq_miss_yards_2022_25": sq_miss(cur, a, pc["yards"], g, HOLD), "2_sq_miss_volume_2022_25": sq_miss(cur, a, pc["volume"], g, HOLD),
                 "3_lines_2025_yards": lines_block((2025,), pc["yards"], g)[0], "4_lines_2025_volume": lines_block((2025,), pc["volume"], g)[0],
                 "5_floor_rungs_2023_25": fr}
            r["holdout"] = h
            r["holdout_better_by_1se"] = {k: bool(v.get("diff", 1) < -v.get("se", 0)) for k, v in h.items()}
            r["measures_better"] = int(sum(r["holdout_better_by_1se"].values()))
            r["kept"] = bool(r["measures_better"] == 5)
            res["accounting"][f"floor_rung_rows_{piece}"] = fr_rows
        else:
            r["kept"] = False
        res["pieces"][piece] = r
        print(piece, "tuning", {k: (round(v["diff"], 5), round(v["se"], 5)) for k, v in t.items()}, "->", "holdout" if r["to_holdout"] else "stops", flush=True)
        if r["to_holdout"]:
            print("   holdout", {k: (round(v["diff"], 5), round(v["se"], 5)) for k, v in r["holdout"].items()}, r["measures_better"], "of 5; kept", r["kept"], flush=True)

    # reported only: the 2026 live log by piece
    import nfl_prop_lean_diag as Dg
    d, _ = Dg.live()
    drop = lambda t: t[t.season == 2026].drop(columns=[k for k in ("pos", "team", "week", "season") if k in t.columns])
    for piece, pc in PIECES.items():
        live = {}
        for kind in ("yards", "volume"):
            stat = pc[kind]
            x = d[(d.stat == stat) & d.pos.isin(pc["groups"])]
            c = x.merge(drop(cur), on=KEY, how="inner", suffixes=("", "_t")).sort_values(KEY + ["line"]).reset_index(drop=True)
            aa = x.merge(drop(a), on=KEY, how="inner", suffixes=("", "_t")).sort_values(KEY + ["line"]).reset_index(drop=True)
            p_c, p_a = np.full(len(c), np.nan), np.full(len(aa), np.nan)
            for grp in pc["groups"]:
                mc, ma = (c["group"] == grp).to_numpy(), (aa["group"] == grp).to_numpy()
                if mc.any():
                    p_c[mc] = L.chance(c[mc], model, stat, grp, c.loc[mc, "line"])
                    p_a[ma] = L.chance(aa[ma], model, stat, grp, aa.loc[ma, "line"])
            m, se, n = L.cl((p_a - c.y) ** 2 - (p_c - c.y) ** 2, c.game_id)
            live[kind] = {"props": n, "logged_props": int(len(x)), "diff": m, "se": se, "brier_board_logged": float(((c.p - c.y) ** 2).mean()),
                          "brier_current_rebuilt": float(np.nanmean((p_c - c.y) ** 2)), "brier_a": float(np.nanmean((p_a - c.y) ** 2)),
                          "brier_books": float(((c.fair - c.y) ** 2).mean()), "over_rate": float(c.y.mean()),
                          "board_says": float(c.p.mean()), "current_rebuilt_says": float(np.nanmean(p_c)), "a_says": float(np.nanmean(p_a))}
        res["pieces"][piece]["reported_live_2026"] = live
    for s in sorted(set(TUNE + HOLD)):
        x = cur[(cur.season == s) & cur["group"].isin(["WR", "TE", "RB"])]
        res["accounting"][str(s)] = {"expected": int((x.active_pre == 1).sum()), "expected_and_played": int(((x.active_pre == 1) & (x.active == 1) & x.played.astype(bool)).sum())}
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
