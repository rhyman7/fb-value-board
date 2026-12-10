"""Diagnosis for the NFL backup-carries fix (Dec 10, 2026). Read-only; not a test, nothing is judged.

    PFF_DATA_DIR=<pff-data clone> python experiments/backup_carries_diagnosis.py

Background: the Dec 2 pre-set test (Project doc claude/vacated-usage-test-results-2026-12-02.md,
experiments/vacated_usage_test.py) kept NFL car_share version A (no 0.85 floor), 13 of 13. Its reported
slice showed the bet-time projection for backups barely moving (6.12 -> 6.17 carries, actual 7.58).
Ryan's Dec 9 decision (claude/fix-decisions.md) asks the apply plan to explain why before anything goes live.

Two questions:
  1. Was the regular's absence known to the bet-time arm? The slice in nfl_reported() picks regulars out
     on game day (the table's `active`, which is the game-day truth), but the bet-time table decides who
     plays from last week's roster status (players.pregame_active -> `active_pre`). Where the regular
     played last week, the bet-time projection has no reason to move under either version.
  2. How much of the share-step change survives the boosted step (players_ml) and the Questionable step?
     Reported at three points: the plain walk-forward projection, after players_ml, after questionable.

Slice (as in nfl_reported): RB player-games 2019-25 that were active and played, raw car_share 0.05+,
on a team whose RB with raw car_share 0.30+ was inactive on game day. Split by whether that regular's
active_pre was 0 in the bet-time table (known out at bet-time) or 1 (not known).
Writes experiments/out/backup_carries_diagnosis.json (aggregates only; no PFF rows).
"""
from __future__ import annotations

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

NO_FLOOR: set = set()      # share columns run without the 0.85 floor (version A of the Dec 2 test)


def install(mod):
    """Re-define mod.raw_projection so car_share can run without the floor (version A). The test's own
    switch (vacated_usage_test.install) no longer matches the code since the tgt_share switch was added."""
    import inspect
    src = inspect.getsource(mod.raw_projection)
    old = 'floor = 0.0 if (c == "tgt_share" and C.TGT_SHARE_NO_FLOOR) else 0.85'
    assert src.count(old) == 1, "share step not found"
    new = 'floor = 0.0 if ((c == "tgt_share" and C.TGT_SHARE_NO_FLOOR) or c in _DIAG_NO_FLOOR) else 0.85'
    ns = mod.__dict__
    ns["_DIAG_NO_FLOOR"] = NO_FLOOR
    exec(compile(src.replace(old, new), mod.__file__, "exec"), ns)

OUT = HERE / "out" / "backup_carries_diagnosis.json"


def project_stages(table, R):
    """The board's chain with each stage kept: plain walk-forward, boosted (players_ml), questionable."""
    from nflmodel import config as C, players as PL, players_ml as ML
    pall = PL.walk_forward(table, first_test=C.FIRST_TEST_SEASON)
    x = ML.add_features(pall, R)
    raw = ML.walk_forward(x, first=C.FIRST_TEST_SEASON)
    q = ML.questionable(raw, first=C.FIRST_TEST_SEASON, snaps=R.get("snaps"))
    key = ["game_id", "player_id"]
    keep = key + ["carries_proj", "rush_yds_proj"]
    meta = ["season", "group", "team", "carries", "rush_yds", "active", "played", "car_share_raw", "active_pre"]
    out = table[key + [c for c in meta if c in table]].drop_duplicates(key).copy()
    share = pall[key + ["car_share"]].drop_duplicates(key) if "car_share" in pall else None
    if share is not None:
        out = out.merge(share, on=key, how="left")
    for name, df in (("plain", pall), ("boosted", raw), ("final", q)):
        d = df[keep].drop_duplicates(key).rename(columns={"carries_proj": f"car_{name}", "rush_yds_proj": f"ry_{name}"})
        out = out.merge(d, on=key, how="left")
    return out


def main():
    from nflmodel import players as PL
    install(PL)
    t0 = time.time()
    T = PT.nfl_tables()
    R = T["R"]
    print("tables", round(time.time() - t0), "s", flush=True)
    res = {"note": "diagnosis only; nothing judged", "stages": {}}
    P = {}
    for when in ("bettime", "gameday"):
        for arm, cols in (("current", set()), ("A", {"car_share"})):
            NO_FLOOR.clear()
            NO_FLOOR.update(cols)
            try:
                P[(when, arm)] = project_stages(T[when], R)
            finally:
                NO_FLOOR.clear()
            print(when, arm, round(time.time() - t0), "s", flush=True)

    # the slice, defined on the game-day truth, with bet-time knowledge from the bet-time table
    bt = T["bettime"]
    reg = bt[(bt["group"] == "RB") & (bt["car_share_raw"] >= 0.30) & bt["season"].between(2019, 2025) & (bt["active"] != 1)]
    reg = reg.assign(known=(reg["active_pre"] != 1).astype(int))[["game_id", "team", "known"]]
    reg = reg.groupby(["game_id", "team"], as_index=False)["known"].max()      # any regular known out
    for when in ("bettime", "gameday"):
        rows = {}
        for arm in ("current", "A"):
            p = P[(when, arm)]
            s = p[(p["group"] == "RB") & (p["active"] == 1) & p["played"].astype(bool) & (p["car_share_raw"] >= 0.05)
                  & p["season"].between(2019, 2025)].merge(reg, on=["game_id", "team"])
            rows[arm] = s
        cur, new = rows["current"], rows["A"]
        key = ["game_id", "player_id"]
        j = cur.merge(new[key + [c for c in new if c.startswith(("car_", "ry_")) and c not in ("car_share_raw",)]],
                      on=key, suffixes=("", "_A"))
        out = {}
        for k, lab in ((1, "regular known out at bet-time"), (0, "regular NOT known at bet-time (played last week)"),
                       (None, "all")):
            x = j if k is None else j[j["known"] == k]
            if x.empty:
                out[lab] = {"rows": 0}
                continue
            r = {"rows": int(len(x)), "games": int(x["game_id"].nunique()), "actual_carries": round(float(x["carries"].mean()), 3),
                 "actual_rush_yds": round(float(x["rush_yds"].mean()), 2),
                 "share_step_current": round(float(x["car_share"].mean()), 4),
                 "share_step_A": round(float(x["car_share_A"].mean()), 4) if "car_share_A" in x else None}
            for stage in ("plain", "boosted", "final"):
                r[f"carries {stage}: current -> A"] = [round(float(x[f"car_{stage}"].mean()), 3),
                                                       round(float(x[f"car_{stage}_A"].mean()), 3)]
                r[f"rush_yds {stage}: current -> A"] = [round(float(x[f"ry_{stage}"].mean()), 2),
                                                        round(float(x[f"ry_{stage}_A"].mean()), 2)]
            out[lab] = r
        res["stages"][when] = out
        print(when, json.dumps(out, indent=1), flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
