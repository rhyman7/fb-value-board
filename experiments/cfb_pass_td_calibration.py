"""A college correction for the model's passing-TD chance, fitted on real 2024 lines (Dec 1, 2026).

    python experiments/cfb_pass_td_calibration.py          # the test
    python experiments/cfb_pass_td_calibration.py --save   # also writes the correction

The college model's chance of a quarterback going over his passing-TD line ran high in every season
with stored lines: 2024 47.4% said / 45.1% happened, 2025 47.7% / 45.0%, 2026 weeks 10-13 (live log)
49.5% / 42.0%. Part of a wider pre-set test of a calibration map per stat, fitted on 2024's DraftKings
and FanDuel college lines and judged on 2025's lines and the 2026 live log (Project docs
claude/plan-cfb-model-leg-calibration-test-2026-12-01.md, ...-results-...). Receiving, rushing and
passing yards and anytime TD failed (the receiving lean flips by season); passing TDs passed:

  Brier, corrected minus today, clustered by game: 2025 -0.00323 +- 0.00161 (629 lines),
  2026 live -0.00253 +- 0.00237 (293 lines).

Applied at Ryan's call (Dec 1, 2026): `--save` writes "pass_td|QB" into the isotonic maps of
data/cfb/prop_params.json as today's correction followed by the 2024 map, on a 0.001 grid, so the
model's chance is exactly what the test scored. It touches the college model's passing-TD chance
only (model-priced Parlays legs, the Props page's model column); book-priced legs use the books.
PROPS.md "College passing-TD correction". Recheck in January on the full 2026 season.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import experiments.cfb_props_real_lines as R  # noqa: E402
from nflmodel import parlays as X, propdist as D, propmarket as PM, props as P  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
CFB_PARAMS = ROOT / "data" / "cfb" / "prop_params.json"
OUT = Path(__file__).resolve().parent / "out" / "cfb_pass_td_calibration.json"
KEY = "pass_td|QB"


def season_lines(season: int, model: P.PropModel) -> pd.DataFrame:
    """The model's chance and the result at every DraftKings/FanDuel college passing-TD line of a season."""
    R.set_season(season)
    pproj, pinfo, games = R.projections()
    s = R.snapshots()
    s = s.merge(R.match_events(s, games), left_on="event_id", right_index=True, how="inner")
    s["nname"] = s["player"].map(PM.norm_name)
    s["stat"] = s["market"].map(PM.MARKET_STAT)
    s = s[(s["stat"] == "pass_td") & ~s["market"].str.endswith("_alternate")]
    L = s.groupby(["game_id", "nname", "stat", "line"], as_index=False).size()[["game_id", "nname", "stat", "line"]]
    x = R.model_chances(L.merge(R.player_frame(pproj, pinfo), on=["game_id", "nname"], how="inner"), model)
    x = x[x["y"] != x["line"]].copy()
    x["p"] = x["our_over"] / (x["our_over"] + x["our_under"])
    x["hit"] = (x["y"] > x["line"]).astype(float)
    return x[["game_id", "p", "hit"]]


def clustered(a, b, hit, game):
    d = (a - hit) ** 2 - (b - hit) ** 2
    c = pd.Series(d).groupby(np.asarray(game)).sum()
    return round(float(d.mean()), 5), round(float(np.sqrt((c ** 2).sum()) / len(d)), 5)


def main():
    from sklearn.isotonic import IsotonicRegression
    model = P.PropModel.load(X.prop_params_path("cfb"))
    if KEY in model.iso:
        model.iso.pop(KEY)                  # score against the chance without this correction
    d24, d25 = season_lines(2024, model), season_lines(2025, model)
    fix = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999).fit(d24["p"], d24["hit"])
    res = {"fit_2024": {"lines": int(len(d24)), "said": round(float(d24.p.mean()), 4), "happened": round(float(d24.hit.mean()), 4)}}
    for lab, d in (("2025", d25),):
        pc = fix.predict(d["p"])
        diff, se = clustered(pc, d["p"].to_numpy(), d["hit"].to_numpy(), d["game_id"])
        res[lab] = {"lines": int(len(d)), "said": round(float(d.p.mean()), 4), "corrected": round(float(pc.mean()), 4),
                    "happened": round(float(d.hit.mean()), 4), "brier_diff": diff, "se": se}
    print(json.dumps(res, indent=1))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    if "--save" in sys.argv:
        base = model.iso.get(KEY) or model.iso.get("pass_td")
        grid = np.round(np.linspace(0, 1, 1001), 3)
        y = fix.predict(base(grid) if base is not None else grid)
        saved = P.PropModel.load(CFB_PARAMS)
        saved.iso[KEY] = D.Isotonic(x=grid, y=np.maximum.accumulate(np.asarray(y, float)))
        saved.meta["pass_td_correction"] = {
            "written": "2026-12-01", "fit": "2024 DraftKings/FanDuel college passing-TD lines, isotonic, after the NFL correction",
            "test": "2025 lines Brier %+.5f +- %.5f; 2026 live wk10-13 -0.00253 +- 0.00237" % (res["2025"]["brier_diff"], res["2025"]["se"]),
            "source": "experiments/cfb_pass_td_calibration.py; provisional, January recheck"}
        saved.save(CFB_PARAMS)
        print(f"wrote {KEY} into {CFB_PARAMS}")


if __name__ == "__main__":
    main()
