"""T10 (claude/plan-last-two-backfill-items-2026-11-29.md): two provisional college prop changes on the
2023 lines pulled Nov 29, 2026, a season neither was chosen on. Needs the private PFF data.

    PFF_DATA_DIR=<pff-data clone> python experiments/backfill_5m/cfb_t10_pff_qbrush_2023.py

1. The PFF skill pairs (Nov 13, 2026: players.CAL_EXTRA's pff_yprr, pff_pass_grade, pff_opp_cov):
   the board's walk-forward with them against the same walk-forward without them, Brier of the
   model's chance at the DK/FD main lines (passing yards, receiving yards; all four stats too).
2. The QB rushing chance shift (prop_params.json chance_shift rush_yds|QB = 0.30): with against
   without, Brier at the QB rushing-yards main lines.
Both game-day and bet-time, paired, clustered by game. Rule: removal is recommended to Ryan only
if a change is worse than its version without it by 1+ SE. Writes only aggregate numbers
(experiments/out/cfb_t10_pff_qbrush_2023.json); no PFF values.
"""
import copy, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path("experiments"); ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "backfill_5m"))
warnings.filterwarnings("ignore")
from nflmodel import props as P                    # noqa: E402
import cfb_props_real_lines as R                    # noqa: E402
import cfb_nudge_2023 as N                          # noqa: E402
from cfbmodel import players                        # noqa: E402

PFF = ("pff_yprr", "pff_pass_grade", "pff_opp_cov")
SEASON = 2023


def chance(x):
    return (x["our_over"] / (x["our_over"] + x["our_under"])).to_numpy()


def diff(a, b, x):
    hit = (x["y"] > x["line"]).astype(float).to_numpy()
    d, se = R.clustered_diff(a, b, hit, x["game_id"].to_numpy())
    return {"props": int(len(x)), "games": int(x.game_id.nunique()), "with_minus_without": round(d, 6), "se": round(se, 6),
            "z": round(d / se, 2) if se else None, "brier_with": round(float(((a - hit) ** 2).mean()), 5),
            "brier_without": round(float(((b - hit) ** 2).mean()), 5)}


def main():
    t, pinfo, games = N.table()
    cover = {c: round(float(t.loc[t.season == SEASON, c].notna().mean()), 3) if c in t else None for c in PFF}
    model = P.PropModel.load(N.PARAMS)
    noshift = copy.deepcopy(model); noshift.shift = {}
    lines = N.main_lines(SEASON, games)
    base = {k: list(v) for k, v in players.CAL_EXTRA.items()}
    res = {"season": SEASON, "pff_columns_filled_2023": cover, "chance_shift": dict(model.shift)}
    key = ["game_id", "nname", "stat", "line"]
    for kind in ("game_day", "bet_time"):
        tk = t.copy()
        if kind == "bet_time":
            m = tk["played"].astype(bool)
            tk.loc[m, "active"] = tk.loc[m, "expected"].astype(int)
        xs = {}
        for arm in ("with", "without"):
            for k in base:
                players.CAL_EXTRA[k] = list(base[k]) if arm == "with" else [c for c in base[k] if c not in PFF]
            pproj = players.walk_forward(tk, first_test=SEASON)
            x = R.model_chances(lines.merge(R.player_frame(pproj, pinfo), on=["game_id", "nname"], how="inner"), model)
            xs[arm] = x[x["y"] != x["line"]]
        for k in base:
            players.CAL_EXTRA[k] = list(base[k])
        a = xs["with"].assign(p_with=chance(xs["with"]))
        b = xs["without"].assign(p_without=chance(xs["without"]))[key + ["p_without"]]
        j = a.merge(b, on=key, how="inner")
        r = {"pff_pairs": {"all": diff(j.p_with.to_numpy(), j.p_without.to_numpy(), j)}}
        for st in N.STATS:
            g = j[j.stat == st]
            if len(g):
                r["pff_pairs"][st] = diff(g.p_with.to_numpy(), g.p_without.to_numpy(), g)
        # QB rushing shift, on the board's projections (with PFF)
        q = xs["with"]; q = q[(q.stat == "rush_yds") & (q.group == "QB")].reset_index(drop=True)
        if len(q):
            o, pu, u = noshift.probs(q, "rush_yds", "QB", q["line"].to_numpy(float))
            r["qb_rush_shift"] = diff(chance(q), o / (o + u), q)
            hit = (q["y"] > q["line"]).mean()
            r["qb_rush_shift"] |= {"cleared": round(float(hit), 4), "says_with": round(float(chance(q).mean()), 4),
                                   "says_without": round(float((o / (o + u)).mean()), 4), "books_say": round(float(q["fair"].mean()), 4)}
        res[kind] = r
        print(kind, json.dumps(r, default=float), flush=True)
    (HERE / "out" / "cfb_t10_pff_qbrush_2023.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
