"""Switch the role-change prop spread off in the board's prop files (fix D4, Dec 4, 2026; decision 0.2).

    python experiments/d4_role_change_off.py OUT_DIR [--nfl-off FILE]

Decision 0.2: "off" is the same refit WITHOUT the role-change term, not the term set to 0 and not the
old saved widths. Writes to OUT_DIR:
  - cfb_prop_params_off.json : data/cfb/prop_params.json with carries|RB and rush_yds|RB replaced by
    their fits without the term on the same seasons (2017-2024, experiments/cfb_propdist_test.py's
    FIT_FROM-FIT_TO) from today's college projections. Everything else is the board's file.
  - cfb_prop_params_role_on.json, nfl_prop_params_role_on.json : the board's files as they were
    (role change on), for the waiting row's "on" flip and shadow column.
The NFL off file is experiments/shadow_params_2025.py's `nfl_prop_params_live_off.json` (the board's
file with the six role-change fits refitted without the term on 2019 to date); pass it with --nfl-off
to check its based_on stamp against the board's file.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.cfb_propdist_test as T  # noqa: E402
from nflmodel import props as P  # noqa: E402

KEYS_CFB = [("carries", "RB"), ("rush_yds", "RB")]


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if "--nfl-off" in sys.argv:
        f = Path(sys.argv[sys.argv.index("--nfl-off") + 1])
        stamp = json.loads(f.read_text()).get("meta", {}).get("shadow", {}).get("based_on")
        now = hashlib.sha1(P.PARAMS_PATH.read_bytes()).hexdigest()
        print("NFL off file based_on matches the board's file:", stamp == now)
        if stamp != now:
            return 1
    shutil.copy(P.PARAMS_PATH, out / "nfl_prop_params_role_on.json")
    shutil.copy(T.CFB_PARAMS, out / "cfb_prop_params_role_on.json")

    pproj, _, _ = T.projections_2017()
    widths_only, _ = T.fit_college(T.prep(pproj), T.FIT_FROM)
    board = P.PropModel.load(T.CFB_PARAMS)
    for k in KEYS_CFB:
        if k in board.counts:
            print(k, "counts: on", board.counts[k], "-> off", widths_only.counts[k])
            board.counts[k] = widths_only.counts[k]
        if k in board.yards:
            print(k, "yards: on", board.yards[k], "-> off", widths_only.yards[k])
            board.yards[k] = widths_only.yards[k]
    board.meta = {k: v for k, v in board.meta.items() if k != "role_change"}
    board.meta["role_change_off"] = {"fix": "D4", "decision": "0.2", "written": "2026-12-04",
                                     "keys": [f"{s}|{g}" for s, g in KEYS_CFB],
                                     "note": "refitted without the term on 2017-2024 (experiments/d4_role_change_off.py)"}
    board.save(out / "cfb_prop_params_off.json")
    print("wrote", out / "cfb_prop_params_off.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
