"""The parts of T1 (claude/plan-5m-backfill-tests-2026-11-29.md) not run on the morning of Nov 29, 2026.
Seasons 2023 and 2024, which no rung fit has seen. Nothing is refit.

    python experiments/backfill_5m/t1_rest_2023_24.py

a1 parlays.RUNG_CAL (the books' rung price re-read by how 2025's rungs cleared) against the raw
   de-vig of the same price (odds.one_sided_fair, RUNG_MARGIN, power) and the raw implied chance,
   65-95% band. Reading: RUNG_CAL stays unless worse than the raw de-vig on both seasons by 1+ SE.
a2 The frozen main-line curve (experiments/frozen/market_ladder_shape.json, not kept) against
   RUNG_CAL on the rungs with a two-sided DK/FD main line. Reported.
c  Every-game floor rungs (floor_tag_test's tables with the season switched): the best tagged rung
   per player, game and stat at the better DK/FD price. Reported against the original bar
   (30+ bets, return above 0 by 2 SE; no closing prices were pulled for these seasons' ladders).
d  Anytime TD: each week's ten highest board chances (1 - exp(-(projected rushing + receiving
   TDs)), walk-forward) among players with a posted Yes price, graded at the better DK/FD price.
   The live list's eligibility rules (games played, usage) are not rebuilt. Reported.
Writes experiments/out/t1_rest_2023_24.json.
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent)); sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")
import floor_rung_diagnosis as D          # noqa: E402
import floor_tag_test as FT               # noqa: E402
import market_ladder_test as ML           # noqa: E402
import rung_recalibration_test as R       # noqa: E402
from nflmodel import config as C, odds as O, parlays, props as P, propbackfill as B, propmarket as PM  # noqa: E402

SEASONS = (2023, 2024)


def rungs_season(p, season):
    from nfl_pff_prop_inputs_test import rungs
    from props_calibration import FAMILY
    m = P.PropModel(FAMILY).fit(p[(p.season < season) & (p.season >= 2013)])
    saved = P.PropModel.load()
    if saved is not None:
        m.iso = saved.iso
    flag = B.load(season, "flag")
    out = [r for stat, mk in D.ALTS.items() if not (r := rungs(p, m, flag, season, mk)).empty]
    x = pd.concat(out, ignore_index=True)
    x = x[x["y"] != x["line"]].drop_duplicates(["game_id", "player_id", "stat", "line", "book"]).copy()
    x["hit"] = (x["y"] > x["line"]).astype(float)
    x["books"] = D.reading(x["price"])                       # RUNG_CAL
    return x[x["books"].between(0.65, 0.95)].reset_index(drop=True)


def se_ret(profit, games):
    g = pd.Series(np.asarray(profit, float)).groupby(np.asarray(games)).sum()
    return float(g.std(ddof=1) * np.sqrt(len(g)) / len(profit)) if len(g) > 1 else float("nan")


def part_a(p):
    shape = json.loads(ML.FROZEN.read_text())["shape"]
    res = {}
    for s in SEASONS:
        a = rungs_season(p, s)
        y, g = a["hit"].to_numpy(), a["game_id"].to_numpy()
        devig = np.array([O.one_sided_fair(float(v), parlays.RUNG_MARGIN, "power") for v in a["price"]])
        implied = O.implied_prob(a["price"].to_numpy(float))
        r = {"rungs": int(len(a)), "games": int(a.game_id.nunique()), "cleared": round(float(y.mean()), 4),
             "rung_cal_says": round(float(a.books.mean()), 4), "raw_devig_says": round(float(devig.mean()), 4), "implied_says": round(float(implied.mean()), 4),
             "rung_cal_vs_raw_devig": R.paired(a["books"].to_numpy(), devig, y, g),
             "rung_cal_vs_implied": R.paired(a["books"].to_numpy(), implied, y, g)}
        f = B.load(s, "flag")
        m = f[f["market"].isin(ML.MAIN) & f["book"].isin(ML.BOOKS)].copy()
        m["stat"], m["nname"], m["side"] = m["market"].map(ML.MAIN), m["player"].map(PM.norm_name), m["side"].str.lower()
        x = ML.attach(a, ML._fair(m.sort_values("updated"), ["game_id", "nname", "stat"]), "nname")
        if len(x):
            c = ML.curve(x, shape)
            r["curve_vs_rung_cal"] = ML.vs_books(c, x)
            fl = ML.flagged(x, c)
            pr = np.where(fl["hit"] > 0, fl["dec"] - 1, -1.0)
            r["curve_flagged_ev3"] = {"n": int(len(fl)), "return": round(float(pr.mean()), 4) if len(fl) else None,
                                      "se": round(se_ret(pr, fl["game_id"]), 4) if len(fl) > 1 else None}
        res[str(s)] = r
    return res


def part_c():
    res = {}
    for s in SEASONS:
        FT.SEASON = s
        try:
            d = FT.rung_table("nfl", *FT.nfl_inputs())
            res[str(s)] = {"rungs": int(len(d)), "best_rung_raw": FT.grade_best(d, "raw"), "best_rung_adjusted": FT.grade_best(d, "adj"),
                           "tagged_adjusted": FT.tagged(d, "adj")}
        except Exception as e:  # noqa: BLE001
            res[str(s)] = {"error": str(e)[:200]}
    return res


def part_d(p):
    res, allrows = {}, []
    for s in SEASONS:
        info = pd.read_csv(C.CACHE / f"player_info_{s}.csv", dtype={"player_id": str})
        info["nname"] = info["name"].map(PM.norm_name)
        f = B.load(s, "flag")
        t = f[(f.market == "player_anytime_td") & f.book.isin(ML.BOOKS) & (f.side.str.lower().isin(["yes", "over"]))].copy()
        t["nname"] = t.player.map(PM.norm_name)
        t = t.sort_values("updated").drop_duplicates(["game_id", "nname", "book"], keep="last")
        t["dec"] = O.american_to_decimal(t.price.to_numpy(float))
        best = t.sort_values("dec").drop_duplicates(["game_id", "nname"], keep="last")[["game_id", "nname", "book", "price", "dec"]]
        q = p[(p.season == s) & p.position.isin(["RB", "WR", "TE", "QB", "FB"])].merge(info[["player_id", "nname"]], on="player_id")
        q["chance"] = 1 - np.exp(-(q.rush_td_proj.fillna(0) + q.rec_td_proj.fillna(0)).clip(lower=0))
        q["scored"] = ((q.rush_td.fillna(0) + q.rec_td.fillna(0)) > 0).astype(int)
        q = q[q.played.astype(bool)] if "played" in q and q.played.notna().any() else q
        q = q.merge(best, on=["game_id", "nname"])
        top = q.sort_values("chance", ascending=False).groupby("week").head(10)
        top = top.assign(profit=np.where(top.scored > 0, top.dec - 1, -1.0), season=s)
        allrows.append(top)
        res[str(s)] = {"picks": int(len(top)), "weeks": int(top.week.nunique()), "scored": int(top.scored.sum()),
                       "hit_rate": round(float(top.scored.mean()), 4), "board_chance": round(float(top.chance.mean()), 4),
                       "price_implied": round(float((1 / top.dec).mean()), 4),
                       "return": round(float(top.profit.mean()), 4), "se": round(se_ret(top.profit, top.game_id), 4)}
    A = pd.concat(allrows)
    res["both"] = {"picks": int(len(A)), "scored": int(A.scored.sum()), "hit_rate": round(float(A.scored.mean()), 4),
                   "board_chance": round(float(A.chance.mean()), 4), "price_implied": round(float((1 / A.dec).mean()), 4),
                   "return": round(float(A.profit.mean()), 4), "se": round(se_ret(A.profit, A.game_id), 4)}
    return res


if __name__ == "__main__":
    p = D.projections()
    out = {"a": part_a(p), "c": part_c(), "d": part_d(p)}
    (HERE.parent / "out" / "t1_rest_2023_24.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
