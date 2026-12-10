"""No-harm check on receiving for the NFL carries change (Dec 10, 2026)

    PFF_DATA_DIR=<pff-data clone> python experiments/carries_no_floor_receiving_check.py

Rule, written before any run in the Project doc claude/apply-plan-nfl-carries-no-floor-2026-12-10.md
(section 3), and asked for by Ryan on Dec 10 ("do both"):

The Dec 2 test (claude/vacated-usage-test-results-2026-12-02.md) kept NFL car_share version A (no 0.85
floor), judged on RB carries and rushing yards only. On the week-14 board the change also moves WR
receiving yards (the calibration and the boosted model are retrained). This check scores the same
carries change (A on car_share only; tgt_share and att_share unchanged) on receiving:
  stats receptions and rec_yds, groups WR, TE, RB.
Measures (12), candidate minus current, paired, SE clustered by game:
  RMSE game-day and bet-time, both stats, tuning 2014-18 and holdout 2019-25 (8)
  Brier at DK/FD main lines 2023-25, close + game-day and pricing snapshot + bet-time, both stats pooled (2)
  Brier at the 2025 receiving-yards floor rungs (65-95%), close, game-day (1)
  2026 game-day RMSE for receiving yards (1)
Rule: the carries change is applied only if no measure is worse by 1 standard error or more. Worse by
1 SE or more anywhere: it does not go live and becomes "waiting" with a shadow column (decision 0.3).
A no-harm check, not a keep test: receiving need not improve. The 2026 measure is also reported
against "not worse" on the point estimate (the plan lists it that way); the 1-SE rule decides.
Nothing on the boards changes. Writes experiments/out/carries_no_floor_receiving_check.json (scores only).
"""
from __future__ import annotations

import inspect
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import props_pruning_test as PT  # noqa: E402
from vacated_usage_test import block  # noqa: E402  (same Brier block and Murphy split as the Dec 2 test)

OUT = HERE / "out" / "carries_no_floor_receiving_check.json"
STATS = {"receptions": ("WR", "TE", "RB"), "rec_yds": ("WR", "TE", "RB")}
GROUPS = ("RB", "TE", "WR")
NO_FLOOR: set = set()


def install(mod):
    src = inspect.getsource(mod.raw_projection)
    old = 'floor = 0.0 if (c == "tgt_share" and C.TGT_SHARE_NO_FLOOR) else 0.85'
    assert src.count(old) == 1, "share step not found"
    new = 'floor = 0.0 if ((c == "tgt_share" and C.TGT_SHARE_NO_FLOOR) or c in _CHK_NO_FLOOR) else 0.85'
    mod.__dict__["_CHK_NO_FLOOR"] = NO_FLOOR
    exec(compile(src.replace(old, new), mod.__file__, "exec"), mod.__dict__)


def main():
    from nflmodel import config as C, players as PL, propbackfill as B, props as P
    import props_real_lines as RL
    from nfl_pff_prop_inputs_test import rungs
    assert not C.TGT_SHARE_NO_FLOOR, "targets switch must be off (both arms as the live board)"
    install(PL)
    t0 = time.time()
    T = PT.nfl_tables()
    R = T["R"]
    model = P.PropModel.load()

    def project(cols):
        NO_FLOOR.clear()
        NO_FLOOR.update(cols)
        try:
            return {w: PT.nfl_project(T[w], R) for w in ("gameday", "bettime")}
        finally:
            NO_FLOOR.clear()

    cur = project(set())
    print("current", round(time.time() - t0), "s", flush=True)
    new = project({"car_share"})
    print("candidate", round(time.time() - t0), "s", flush=True)

    ms = {}
    for st, grps in STATS.items():
        for w in ("gameday", "bettime"):
            for per, (lo, hi) in (("tuning", PT.TUNE["nfl"]), ("holdout", PT.HOLD["nfl"])):
                ms[f"{st} RMSE {w} {per}"] = PT.rmse(cur[w], new[w], st, grps, lo, hi, PT.nfl_mask)
    ms["rec_yds RMSE gameday 2026"] = PT.rmse(cur["gameday"], new["gameday"], "rec_yds", GROUPS, 2026, 2026, PT.nfl_mask)

    def lines(b0, b1, kind):
        rows = []
        for season in (2023, 2024, 2025):
            snaps = B.load(season, kind)
            if snaps.empty:
                continue
            a, b = RL.priced(b0, model, snaps, season), RL.priced(b1, model, snaps, season)
            if a.empty or b.empty:
                continue
            key = ["game_id", "nname", "market", "line", "book"]
            a = a[a["stat"].isin(tuple(STATS)) & a["group"].isin(GROUPS)]
            j = a.merge(b[key + ["our_over", "our_under"]].rename(columns={"our_over": "n_over", "our_under": "n_under"}), on=key)
            j = j[j["y"] != j["line"]]
            rows.append(pd.DataFrame({"game_id": j["game_id"], "season": season, "hit": (j["y"] > j["line"]).astype(float),
                                      "p_cur": j["our_over"] / (j["our_over"] + j["our_under"]),
                                      "p_new": j["n_over"] / (j["n_over"] + j["n_under"]), "books": j["fair_over"]}))
        x = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        r = block(x)
        if not x.empty:
            r["by_season"] = {int(s): int(n) for s, n in x.groupby("season").size().items()}
        return r

    ms["main lines close game-day 2023-25"] = lines(cur["gameday"], new["gameday"], "close")
    ms["main lines pricing bet-time 2023-25"] = lines(cur["bettime"], new["bettime"], "flag")
    snaps = B.load(2025, "close")
    a = rungs(cur["gameday"], model, snaps, 2025, "player_reception_yds_alternate")
    b = rungs(new["gameday"], model, snaps, 2025, "player_reception_yds_alternate")
    key = ["game_id", "player_id", "line", "book"]
    a, b = a[a["y"] != a["line"]].drop_duplicates(key), b[b["y"] != b["line"]].drop_duplicates(key)
    a = a[a["group"].isin(GROUPS)]
    j = a[key + ["y", "our_over", "books"]].merge(b[key + ["our_over"]], on=key, suffixes=("_w", "_o"))
    ms["floor rungs rec_yds 2025 game-day close"] = block(pd.DataFrame({
        "game_id": j["game_id"], "hit": (j["y"] > j["line"]).astype(float), "p_cur": j["our_over_w"],
        "p_new": j["our_over_o"], "books": j["books"]}))

    fails, notes = [], []
    for name, m in ms.items():
        if not m.get("n"):
            fails.append(f"{name}: not scorable")
            continue
        d, se = m["diff"], m["se"]
        m["z"] = round(d / se, 2) if se else None
        if se and d >= se:
            fails.append(f"{name}: worse by {d:+.5f} ({d / se:.1f} SE)")
        if "2026" in name and d > 0:
            notes.append(f"{name}: worse on the point estimate ({d:+.5f} ± {se:.5f})")
    verdict = "PASSES the no-harm check: no measure worse by 1 SE or more" if not fails else \
        f"FAILS the no-harm check: {len(fails)} of {len(ms)} measures worse by 1 SE or more"
    res = {"rule": "claude/apply-plan-nfl-carries-no-floor-2026-12-10.md section 3", "verdict": verdict,
           "fails": fails, "notes": notes, "measures": ms}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(verdict)
    for f in fails + notes:
        print("  ", f)
    print(json.dumps({k: (m.get("diff"), m.get("se"), m.get("n")) for k, m in ms.items()}, indent=1))
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
