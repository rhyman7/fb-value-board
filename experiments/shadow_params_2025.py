"""2025-fitted NFL prop parameters for the role-change shadow columns (fix D1, Dec 4, 2026).

    python experiments/shadow_params_2025.py OUT_DIR
        # nfl_prop_params_2025_on.json, _2025_off.json and nfl_prop_params_live_off.json

Why: the NFL production prop widths, and the role-change term in them, are fitted on 2019-2026
(experiments/props_calibration.py --production), so the live and switched-off role-change numbers
have both seen 2026 and can't be judged cleanly on it. These two files are the same refit on
2019-2025 only: `_on` with the role-change term on the fits in rolechange.APPLIED["nfl"], `_off`
without it. Everything else (the correction, the chance shifts, the same-game links) is the saved
file's. scripts/shadow_columns.py logs the board with each (whats_live.json, role-change-spread,
"shadow.variants"), so the January recheck can score on-vs-off on 2026 games neither fit saw.
A third file, `live_off`, is the board's own file with only the role-change fits swapped for their
fits without the term: the row's plain off column. Rerun (the "Shadow columns" Action's params
input) whenever data/prop_params.json is refitted; the shadow fails that column until then.
College role-change needs none: data/cfb/prop_params.json's role-change fits use 2017-2024.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from nflmodel import props as P, rolechange  # noqa: E402
import props_calibration as PC  # noqa: E402

LAST = 2025


def _sha(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    full = PC.load_proj(None)
    saved = P.PropModel.load()
    keys = rolechange.APPLIED["nfl"]
    rc_all = rolechange.add(full, rolechange.CATCH["nfl"])
    today = dt.date.today().isoformat()

    # 1. 2019-2025, role change on and off: the clean pair for the recheck
    proj, rc = full[full.season <= LAST], rc_all[rc_all.season <= LAST]
    for name, applied in (("on", keys), ("off", [])):
        m = P.PropModel(PC.FAMILY).fit(PC.with_kneels(proj[proj.season >= PC.FIT_FROM]))
        if applied:
            m.refit_role_change(rc[rc.season >= PC.FIT_FROM], applied)
        m.iso, m.shift, m.extra = saved.iso, saved.shift, saved.extra
        m.meta = {k: v for k, v in saved.meta.items() if k != "role_change"}
        m.meta.update({"fitted_from": PC.FIT_FROM, "fitted_through": LAST,
                       "shadow": {"role_change": name, "written": today,
                                  "note": "fix D1 shadow columns only; never the board's file"}})
        if applied:
            m.meta["role_change"] = {"keys": [f"{s}|{g}" for s, g in applied], "fitted_from": PC.FIT_FROM,
                                     "fitted_through": LAST}
        m.save(out / f"nfl_prop_params_{LAST}_{name}.json")
        print(f"wrote nfl_prop_params_{LAST}_{name}.json (role change {name}, seasons {PC.FIT_FROM}-{LAST})")

    # 2. The board's own file with only the role-change fits replaced by their fits without the term
    #    (the same seasons, 2019 to date): the row's plain "off" column (decision 0.2: off is the refit
    #    without the term, not the term set to 0). Stamped with the board file it was made from; the
    #    shadow fails the column, rather than log a wrong number, once that file is refitted.
    base = P.PropModel(PC.FAMILY).fit(PC.with_kneels(full[full.season >= PC.FIT_FROM]))
    off = P.PropModel.load()
    for k in keys:
        if k in off.counts:
            off.counts[k] = base.counts[k]
        if k in off.yards:
            off.yards[k] = base.yards[k]
    off.meta = {k: v for k, v in off.meta.items() if k != "role_change"}
    off.meta["shadow"] = {"role_change": "off", "written": today, "based_on": _sha(P.PARAMS_PATH),
                          "note": "fix D1: the board's data/prop_params.json with the role-change fits refitted "
                                  "without the term on 2019 to date; shadow columns only"}
    off.save(out / "nfl_prop_params_live_off.json")
    print("wrote nfl_prop_params_live_off.json (the board's file, role-change fits without the term)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
