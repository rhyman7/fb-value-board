"""Props pruning test, item C2: the college QB rushing chance shift switched off (Nov 29, 2026).

    PFF_DATA_DIR=<pff-data clone> python experiments/props_pruning_cfb_qbrush.py

Part of the pre-set props pruning test (Project doc claude/plan-props-pruning-test-2026-11-29.md;
rule in experiments/props_pruning_test.py). The plan named experiments/cfb_qb_rush_calibration_test.py
for this item, but on today's code that script's baseline already carries the shift (PropModel.load
reads chance_shift), so it measures an extra shift, not the board without it. This script scores the
same college QB rushing-yards main lines (2024, 2025; game-day and bet-time) and the 2024-25 alternate
rungs (game-day) with the board's model against the same model with its chance_shift emptied.
"diff" = without minus with (Brier); negative means the shift hurts.
Writes experiments/out/props_pruning_test_cfb_qbrush.json (scores only).
"""
from __future__ import annotations

import copy
import json
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import cfb_qb_rush_calibration_test as Q  # noqa: E402
import cfb_rush_group_calib_test as G  # noqa: E402
from cfbmodel import players as PL  # noqa: E402
from nflmodel import props as P  # noqa: E402

OUT = HERE / "out" / "props_pruning_test_cfb_qbrush.json"


def pair(a, b, key):
    j = a.merge(b[key + ["ours"]], on=key, suffixes=("_w", "_o"))
    d = Q.diff(j["ours_o"], j["ours_w"], j["hit"], j["game_id"])
    return {"n": int(len(j)), "with": round(float(((j["ours_w"] - j["hit"]) ** 2).mean()), 5),
            "without": round(float(((j["ours_o"] - j["hit"]) ** 2).mean()), 5),
            "books": round(float(((j["fair"] - j["hit"]) ** 2).mean()), 5) if "fair" in j else None,
            "diff": d["diff"], "se": d["se"]}


def main():
    t, pinfo, games = G.table()
    with_m = P.PropModel.load(Q.PARAMS)
    off_m = copy.deepcopy(with_m)
    off_m.shift = {}
    print("shift on the board:", with_m.shift, flush=True)
    tb = t.copy()
    m = tb["played"].astype(bool)
    tb.loc[m, "active"] = tb.loc[m, "expected"].astype(int)
    res = {"plan": "claude/plan-props-pruning-test-2026-11-29.md", "shift": with_m.shift, "measures": {}}
    key = ["game_id", "nname", "line"]
    for kind, tab in (("game-day", t), ("bet-time", tb)):
        proj = PL.walk_forward(tab)
        for season in (2024, 2025):
            a, b = Q.qb_lines(proj, pinfo, games, season, with_m), Q.qb_lines(proj, pinfo, games, season, off_m)
            res["measures"][f"rush_yds QB main lines {season} {kind} holdout"] = pair(a, b, key)
            if kind == "game-day":
                a, b = Q.qb_rungs(proj, pinfo, games, season, with_m), Q.qb_rungs(proj, pinfo, games, season, off_m)
                res["measures"][f"rush_yds QB alternate rungs {season} {kind} holdout"] = pair(a, b, key)
            print(kind, season, flush=True)
    import props_pruning_test as PP
    res["verdict"] = PP.judge(res["measures"], "cfb")
    print(json.dumps(res, indent=1), flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
