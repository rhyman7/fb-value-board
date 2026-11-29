"""T1a of claude/plan-5m-backfill-tests-2026-11-29.md: the frozen rung re-reading map (version C,
experiments/frozen/rung_recalibration_map.json, frozen Nov 18 on 2025 + 2026 weeks 8-10) scored on
2023 and 2024 rungs, which it never saw (ladders pulled Nov 29). Nothing is refit."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import floor_rung_diagnosis as D
import rung_recalibration_test as R
from nflmodel import props as P, propbackfill as B, propmarket as PM


def rungs_season(p, season):
    from nfl_pff_prop_inputs_test import rungs
    from props_calibration import FAMILY
    m = P.PropModel(FAMILY).fit(p[(p.season < season) & (p.season >= 2013)])
    saved = P.PropModel.load()
    if saved is not None:
        m.iso = saved.iso
    flag = B.load(season, "flag")
    out = []
    for stat, mk in D.ALTS.items():
        r = rungs(p, m, flag, season, mk)
        if r.empty:
            continue
        ml = flag[flag["market"] == mk.removesuffix("_alternate")].copy()
        ml["nname"] = ml["player"].map(PM.norm_name)
        r = r.merge(ml.groupby(["game_id", "nname"])["line"].median().rename("main_line").reset_index(), on=["game_id", "nname"], how="left")
        out.append(r)
    x = pd.concat(out, ignore_index=True)
    x = x[x["y"] != x["line"]].drop_duplicates(["game_id", "player_id", "stat", "line", "book"]).copy()
    x["hit"], x["model"] = (x["y"] > x["line"]).astype(float), x["our_over"]
    x["books"] = D.reading(x["price"])
    return x[x["books"].between(0.65, 0.95)].reset_index(drop=True)


rec = json.load(open("experiments/frozen/rung_recalibration_map.json"))
p = D.projections()
res = {"frozen_written": rec["written"], "chosen": rec["chosen"]}
for s in (2023, 2024):
    a = rungs_season(p, s)
    if "group" not in a:
        a["group"] = a.get("pos")
    rr = R.apply_all(rec["map"], a)
    y, g = a["hit"].to_numpy(), a["game_id"].to_numpy()
    res[str(s)] = {"rungs": int(len(a)), "games": int(a.game_id.nunique()),
                   "re_read_vs_raw": R.paired(rr, a["model"].to_numpy(), y, g),
                   "books_vs_raw": R.paired(a["books"].to_numpy(), a["model"].to_numpy(), y, g),
                   "by_stat": {st: R.paired(rr[(a.stat == st).to_numpy()], a.loc[a.stat == st, "model"].to_numpy(),
                                            y[(a.stat == st).to_numpy()], g[(a.stat == st).to_numpy()]) for st in R.STATS},
                   "bands_raw": R.bands(a["model"].to_numpy(), y), "bands_re_read": R.bands(rr, y)}
json.dump(res, open("experiments/backfill_5m/rung_rescore_2023_24.json", "w"), indent=1)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ("rungs", "games", "re_read_vs_raw", "books_vs_raw", "by_stat")}) for k, v in res.items()}, indent=1))
