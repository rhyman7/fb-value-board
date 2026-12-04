"""Pre-set test (Dec 3, 2026): the expected-shares fix in the board's real projection chain.

    PFF_DATA_DIR=<pff-data clone> python experiments/nfl_live_chain_test.py

Plan, written before any run: Project doc claude/plan-nfl-live-chain-expected-shares-test-2026-12-03.md.
The two earlier runs scored the plain projection alone; on the board, wide receivers' and running
backs' receptions, receiving yards, carries and rushing yards come from a boosted model
(players_ml.ADOPT) that takes the plain projection and the shares as inputs. Tight ends show the plain one.

  current   plain step fitted on who-played shares, applied to expected-set shares for the scored
            season; boosted model trained on earlier seasons' who-played rows (what the board does)
  A1        the scored season's plain step from the expected-set fit; boosted model trained as now
  A2        as A1, and the boosted model trained on earlier seasons' expected-set rows

Pieces: WR receiving, RB receiving, RB rushing (current, A1, A2; tie-break A1) and TE receiving
(current against A, plain step only). Tuning gate (all four): squared miss 2019-21, yardage and
volume; Brier at the 2023-24 main lines, yardage and volume. Holdout (five, each by one standard
error): squared miss 2022-25, yardage and volume; Brier at the 2025 main lines, yardage and volume;
Brier at the 2023-25 floor rungs. Writes scores only, never PFF rows.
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
from nflmodel import data, players as PL, players_ml as ML, props as P, roles  # noqa: E402
import nfl_live_calibration_rerun as RR  # noqa: E402
import nfl_live_calibration_test as L  # noqa: E402
import nfl_live_vs_backtest_proj_check as T  # noqa: E402

OUT = HERE / "out" / "nfl_live_chain_test.json"
TUNE, HOLD, KEY = [2019, 2020, 2021], [2022, 2023, 2024, 2025], L.KEY
SCORED = TUNE + HOLD + [2026]
PIECES = {"WR receiving": {"yards": "rec_yds", "volume": "receptions", "groups": ["WR"], "versions": ["A1", "A2"]},
          "RB receiving": {"yards": "rec_yds", "volume": "receptions", "groups": ["RB"], "versions": ["A1", "A2"]},
          "RB rushing": {"yards": "rush_yds", "volume": "carries", "groups": ["RB"], "versions": ["A1", "A2"]},
          "TE receiving": {"yards": "rec_yds", "volume": "receptions", "groups": ["TE"], "versions": ["A1"]}}


def chains():
    """The three versions' projections for every scored season."""
    t = T.tables()
    games, _, _ = data.load_all(refresh=False, verbose=False)
    R = roles.load_all(games, refresh_current=False, verbose=False)
    avg = PL.season_average(t)
    gd = PL.walk_forward(t.drop(columns="active_pre"), first_test=2014)                 # who played, throughout
    bet = PL.walk_forward(t, first_test=2014)                                           # expected set, throughout
    hyb = pd.concat([T.hybrid_walk(t, s) for s in SCORED], ignore_index=True)           # the live build's mix
    gdF, betF, hybF = (ML.add_features(x[x.season >= 2014].reset_index(drop=True), R) for x in (gd, bet, hyb))
    feats = ML.feats_for(gdF)
    out = {"current": hybF[hybF.season.isin(SCORED)].copy(), "A1": betF[betF.season.isin(SCORED)].copy(), "A2": betF[betF.season.isin(SCORED)].copy()}
    for v in out.values():
        for stat in ML.ADOPT:
            v[stat + "_proj_lin"] = v[stat + "_proj"]
    for stat, groups in ML.ADOPT.items():
        cols = [f.format(s=stat) for f in feats]
        for s in SCORED:
            fit = {}
            for name, tr_tab in (("gd", gdF), ("bet", betF)):
                tr = tr_tab[tr_tab.played.astype(bool) & (tr_tab.active == 1) & (tr_tab.season < s) & tr_tab["group"].isin(ML.TRAIN_GROUPS[stat])]
                fit[name] = ML._model().fit(tr[cols].to_numpy(float), tr[stat].clip(lower=0).to_numpy(float))
            for ver, model in (("current", fit["gd"]), ("A1", fit["gd"]), ("A2", fit["bet"])):
                v = out[ver]
                m = (v.season == s) & v["group"].isin(groups)
                # the boosted model reads the plain projection as an input: give it the plain one, not its own output
                X = v.loc[m, cols].copy()
                X[stat + "_proj"] = v.loc[m, stat + "_proj_lin"]
                v.loc[m, stat + "_proj"] = model.predict(X[cols].to_numpy(float))
        print("  boosted step done:", stat, flush=True)
    return {k: v.merge(avg, on=KEY, how="left", suffixes=("", "_avg")) for k, v in out.items()}, len(feats) != len(ML.FEATS)


def main():
    ch, routes_on = chains()
    model = P.PropModel.load()
    cur = ch["current"]
    lines = {s: L.season_lines(s) for s in (2023, 2024, 2025)}
    named = {v: {s: L.named(tab, s) for s in (2023, 2024, 2025)} for v, tab in ch.items()}
    res = {"plan": "claude/plan-nfl-live-chain-expected-shares-test-2026-12-03.md", "tuning": TUNE, "holdout": HOLD, "pff_route_inputs": bool(routes_on),
           "pieces": {}, "accounting": {}}

    def lb(ver, seasons, stat, groups, which=0, ref="fair"):
        parts = [L.at_lines(lines[s][which], named["current"][s], named[ver][s], model, stat, groups, ref=ref) for s in seasons]
        parts = [p for p in parts if p is not None]
        blk = L.brier_block(pd.concat(parts, ignore_index=True) if parts else None)
        blk["rows_by_season"] = {str(s): (0 if p is None else int(len(p))) for s, p in zip(seasons, [L.at_lines(lines[s][which], named["current"][s], named[ver][s], model, stat, groups, ref=ref) for s in seasons])}
        return blk

    import nfl_prop_lean_diag as Dg
    d, _ = Dg.live()
    drop = lambda t: t[t.season == 2026].drop(columns=[k for k in ("pos", "team", "week", "season") if k in t.columns])

    def live(ver, stat, groups):
        x = d[(d.stat == stat) & d.pos.isin(groups)]
        c = x.merge(drop(cur), on=KEY, how="inner", suffixes=("", "_t")).sort_values(KEY + ["line"]).reset_index(drop=True)
        a = x.merge(drop(ch[ver]), on=KEY, how="inner", suffixes=("", "_t")).sort_values(KEY + ["line"]).reset_index(drop=True)
        if c.empty:
            return {"props": 0}
        pc, pa = np.full(len(c), np.nan), np.full(len(a), np.nan)
        for g in groups:
            mc, ma = (c["group"] == g).to_numpy(), (a["group"] == g).to_numpy()
            if mc.any():
                pc[mc] = L.chance(c[mc], model, stat, g, c.loc[mc, "line"])
                pa[ma] = L.chance(a[ma], model, stat, g, a.loc[ma, "line"])
        m, se, n = L.cl((pa - c.y) ** 2 - (pc - c.y) ** 2, c.game_id)
        return {"props": n, "diff": m, "se": se, "brier_board_logged": float(((c.p - c.y) ** 2).mean()), "brier_current_chain": float(np.nanmean((pc - c.y) ** 2)),
                "brier_candidate": float(np.nanmean((pa - c.y) ** 2)), "brier_books": float(((c.fair - c.y) ** 2).mean()), "over_rate": float(c.y.mean()),
                "board_logged_proj": float(c.proj.mean()), "current_chain_proj": float(c[stat + "_proj"].mean()), "candidate_proj": float(a[stat + "_proj"].mean())}

    for piece, pc in PIECES.items():
        g, r = pc["groups"], {"versions": {}}
        for ver in pc["versions"]:
            a = ch[ver]
            t = {"T1_sq_miss_yards_2019_21": RR.sq_miss(cur, a, pc["yards"], g, TUNE), "T2_sq_miss_volume_2019_21": RR.sq_miss(cur, a, pc["volume"], g, TUNE),
                 "T3_lines_2023_24_yards": lb(ver, (2023, 2024), pc["yards"], g), "T4_lines_2023_24_volume": lb(ver, (2023, 2024), pc["volume"], g)}
            v = {"tuning": t, "tuning_better": {k: bool(x.get("diff", 1) < 0) for k, x in t.items()}}
            v["to_holdout"] = bool(all(v["tuning_better"].values()))
            if v["to_holdout"]:
                h = {"1_sq_miss_yards_2022_25": RR.sq_miss(cur, a, pc["yards"], g, HOLD), "2_sq_miss_volume_2022_25": RR.sq_miss(cur, a, pc["volume"], g, HOLD),
                     "3_lines_2025_yards": lb(ver, (2025,), pc["yards"], g), "4_lines_2025_volume": lb(ver, (2025,), pc["volume"], g),
                     "5_floor_rungs_2023_25": lb(ver, (2023, 2024, 2025), pc["yards"], g, which=1, ref="imp")}
                v["holdout"] = h
                v["holdout_better_by_1se"] = {k: bool(x.get("diff", 1) < -x.get("se", 0)) for k, x in h.items()}
                v["measures_better"] = int(sum(v["holdout_better_by_1se"].values()))
                v["passes"] = bool(v["measures_better"] == 5)
            else:
                v["passes"] = False
            v["reported_live_2026"] = {"yards": live(ver, pc["yards"], g), "volume": live(ver, pc["volume"], g)}
            r["versions"][ver] = v
            print(piece, ver, "tuning", {k[:2]: (round(x.get("diff", float("nan")), 5), round(x.get("se", float("nan")), 5)) for k, x in t.items()},
                  "->", "holdout" if v["to_holdout"] else "stops", flush=True)
            if v["to_holdout"]:
                print("    holdout", {k[:1]: (round(x.get("diff", float("nan")), 5), round(x.get("se", float("nan")), 5)) for k, x in v["holdout"].items()},
                      v["measures_better"], "of 5", flush=True)
        passed = [x for x in pc["versions"] if r["versions"][x]["passes"]]
        r["kept"] = passed[0] if passed else None
        res["pieces"][piece] = r
    for s in TUNE + HOLD:
        res["accounting"][str(s)] = {g: {"expected": int(((cur.season == s) & (cur["group"] == g) & (cur.active_pre == 1)).sum()),
                                         "expected_and_played": int(((cur.season == s) & (cur["group"] == g) & (cur.active_pre == 1) & (cur.active == 1) & cur.played.astype(bool)).sum())}
                                     for g in ("WR", "RB", "TE")}
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
