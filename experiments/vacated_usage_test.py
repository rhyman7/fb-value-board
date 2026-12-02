"""Pre-set test: passing on a missing player's usage (the 0.85 share floor), NFL and college (Dec 2, 2026)

    PFF_DATA_DIR=<pff-data clone> python experiments/vacated_usage_test.py nfl
    PFF_DATA_DIR=<pff-data clone> python experiments/vacated_usage_test.py cfb

Plan, written before any run: Project doc claude/plan-vacated-usage-allocation-test-2026-12-02.md.
This script was committed before its first run.

Today the share step (nflmodel/players.py and cfbmodel/players.py, raw_projection) divides the active
players' shares by max(total, 0.85), so usage vacated beyond 15% of the team's goes to nobody.

Pieces, each with its own switch and judged on its own:
  nfl_car  NFL car_share       cfb_car  college car_share
  nfl_tgt  NFL tgt_share       cfb_rec  college rec_share (catch share)
Every other share keeps the 0.85 rule in each piece's run.

Versions (one chosen per piece on the tuning seasons):
  A  no floor: shares / actual active total
  B  a lower floor, picked once per piece from {0.50, 0.60, 0.70, 0.75} by the piece's first RMSE
     measure (carries / receptions), game-day, tuning; written to the output before any holdout number
  C  same position first: a missing player's raw share goes to the active players of his position group
     (GROUP) in proportion to their shares; what his group cannot absorb (no active player in it)
     follows the 0.85 rule
Choice on tuning: of the versions better than the current board on every tuning measure of the piece
(the piece's two stats, RMSE, game-day and bet-time), the lowest tuning RMSE on the first stat,
game-day. None better on every tuning measure: the piece stops and its holdout is not read.

Measures per piece (candidate minus current, paired, SE clustered by game; lower is better):
  RMSE of the piece's two stats, game-day and bet-time, tuning and holdout (8)
  NFL: Brier at DK/FD main lines, the piece's two markets pooled, close + game-day and flag + bet-time,
       2023-25 (2); floor rungs 65-95%, 2025, game-day at the close (1)                      -> 11
  College: Brier at DK/FD main lines (rush yards / receiving yards), 2024 and 2025, game-day and
       bet-time (4); floor rungs 2025, game-day (1)                                            -> 13
  Unseen: 2026 game-day RMSE of the two stats, not worse (2)
Rule: kept only if better on every measure, each holdout RMSE gain at least 1 SE, and not worse on
2026. Mixed or under 1 SE: trade-off for Ryan. Pieces judged on their own. Four pieces: about a
one-in-five chance one passes by luck.
League constants from tuning seasons only; prop widths are the board's saved parameters (the same in
both arms), so the test isolates the projection. Murphy decomposition beside every Brier (descriptive).
Nothing on the boards changes. Writes experiments/out/vacated_usage_test_<league>.json (scores only).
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

FLOORS = (0.50, 0.60, 0.70, 0.75)
PIECES = {
    "nfl_car": {"league": "nfl", "col": "car_share", "stats": {"carries": ("RB",), "rush_yds": ("RB",)}, "first": "carries",
                "lines": ("carries", "rush_yds"), "alt": ("rush_yds", "player_rush_yds_alternate")},
    "nfl_tgt": {"league": "nfl", "col": "tgt_share", "stats": {"receptions": ("WR", "TE", "RB"), "rec_yds": ("WR", "TE", "RB")},
                "first": "receptions", "lines": ("receptions", "rec_yds"), "alt": ("rec_yds", "player_reception_yds_alternate")},
    "cfb_car": {"league": "cfb", "col": "car_share", "stats": {"carries": ("RB",), "rush_yds": ("RB",)}, "first": "carries",
                "line": ("rush_yds", "carries", ("RB",))},
    "cfb_rec": {"league": "cfb", "col": "rec_share", "stats": {"receptions": ("WR", "TE", "RB"), "rec_yds": ("WR", "TE", "RB")},
                "first": "receptions", "line": ("rec_yds", "receptions", ("WR", "TE", "RB"))},
}
SPEC: dict = {}           # share column -> version for the run in progress


# ----------------------------------------------------------------------------- the switch

def _alloc(c, p, raw, tot):
    v = SPEC.get(c)
    if v is None:
        return np.where(tot > 0, raw / tot.clip(lower=0.85), 0.0)
    if v[0] == "A":
        return np.where(tot > 0, raw / tot, 0.0)
    if v[0] == "B":
        return np.where(tot > 0, raw / tot.clip(lower=v[1]), 0.0)
    # C: same position first
    full = p[f"{c}_raw"].fillna(0.0)
    r0 = raw.fillna(0.0)
    key = [p["game_id"], p["team"], p["group"]]
    vac = (full - r0).clip(lower=0).groupby(key).transform("sum")
    have = r0.groupby(key).transform("sum")
    s = raw * np.where(have > 0, 1.0 + vac / have.where(have > 0, 1.0), 1.0)
    t2 = s.fillna(0.0).groupby([p["game_id"], p["team"]]).transform("sum")
    return np.where(t2 > 0, s / t2.clip(lower=0.85), 0.0)


def install(mod):
    """Re-define mod.raw_projection with the share step routed through _alloc (formula unchanged when
    SPEC is empty)."""
    src = inspect.getsource(mod.raw_projection)
    old = "p[c] = np.where(tot > 0, raw / tot.clip(lower=0.85), 0.0)"
    assert src.count(old) == 1, f"share step not found in {mod.__name__}"
    ns = mod.__dict__
    ns["_VACATED_ALLOC"] = _alloc
    exec(compile(src.replace(old, "p[c] = _VACATED_ALLOC(c, p, raw, tot)"), mod.__file__, "exec"), ns)


# ----------------------------------------------------------------------------- shared scoring

def murphy(p_cur, p_new, y):
    from nflmodel.scoring import murphy_pair
    m = murphy_pair(np.asarray(p_cur, float), np.asarray(p_new, float), np.asarray(y, float))
    keep = ("brier", "reliability", "resolution", "uncertainty")
    return {k: {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in m[k].items() if kk in keep}
            for k in ("current", "candidate")}


def cdiff(a, b, hit, game):
    d = (np.asarray(a) - hit) ** 2 - (np.asarray(b) - hit) ** 2
    cl = pd.Series(d).groupby(np.asarray(game)).sum()
    return float(d.mean()), float(cl.std(ddof=1) * np.sqrt(len(cl)) / len(d))


def block(x: pd.DataFrame) -> dict:
    """x: p_cur, p_new, books, hit, game_id."""
    if x.empty:
        return {"n": 0}
    hit = x["hit"].to_numpy(float)
    d, se = cdiff(x["p_new"], x["p_cur"], hit, x["game_id"])
    db, sb = cdiff(x["p_new"], x["books"], hit, x["game_id"])
    return {"n": int(len(x)), "games": int(x["game_id"].nunique()), "current": round(float(((x["p_cur"] - hit) ** 2).mean()), 5),
            "candidate": round(float(((x["p_new"] - hit) ** 2).mean()), 5), "books": round(float(((x["books"] - hit) ** 2).mean()), 5),
            "diff": round(d, 6), "se": round(se, 6), "z": round(d / se, 2) if se else None,
            "candidate_minus_books": round(db, 5), "murphy": murphy(x["p_cur"], x["p_new"], hit)}


def verdict(ms: dict) -> str:
    bad = []
    for name, m in ms.items():
        if not m.get("n"):
            bad.append(f"{name}: not scorable")
            continue
        d, se = m["diff"], m["se"]
        if "2026" in name:
            if d > 0:
                bad.append(f"{name}: worse on 2026")
        elif d >= 0:
            bad.append(f"{name}: not better ({d:+.5f} ± {se:.5f})")
        elif "holdout" in name and "RMSE" in name and se and -d < se:
            bad.append(f"{name}: under 1 SE ({d:+.5f} ± {se:.5f})")
    return ("KEPT (provisional)" if not bad else f"NOT KEPT / trade-off: {len(bad)} of {len(ms)} measures miss") , bad


def tuning_ok(ms: dict) -> bool:
    return all(m.get("n") and m["diff"] < 0 for k, m in ms.items() if "tuning" in k)


# ============================================================================= NFL

def nfl_run(only=None) -> dict:
    import props_pruning_test as PT
    from nflmodel import players as PL, propbackfill as B, props as P
    import props_real_lines as RL
    from nfl_pff_prop_inputs_test import rungs
    install(PL)
    T = PT.nfl_tables()
    R = T["R"]
    model = P.PropModel.load()        # the board's saved widths, both arms

    def project(spec, whens=("gameday", "bettime")):
        SPEC.clear()
        SPEC.update(spec)
        try:
            return {w: PT.nfl_project(T[w], R) for w in whens}
        finally:
            SPEC.clear()

    def rm(b0, b1, piece, periods, whens=("gameday", "bettime")):
        out = {}
        for st, grps in PIECES[piece]["stats"].items():
            for w in whens:
                for per, (lo, hi) in periods.items():
                    if per == "2026" and w != "gameday":
                        continue
                    out[f"{st} RMSE {w} {per}"] = PT.rmse(b0[w], b1[w], st, grps, lo, hi, PT.nfl_mask)
        for v in out.values():
            if v.get("n"):
                v["z"] = round(v["diff"] / v["se"], 2) if v["se"] else None
        return out

    def lines(b0, b1, kind, stats, groups):
        rows = []
        for season in (2023, 2024, 2025):
            snaps = B.load(season, kind)
            if snaps.empty:
                continue
            a, b = RL.priced(b0, model, snaps, season), RL.priced(b1, model, snaps, season)
            if a.empty or b.empty:
                continue
            key = ["game_id", "nname", "market", "line", "book"]
            a = a[a["stat"].isin(stats) & a["group"].isin(groups)]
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

    def floor_rungs(b0, b1, stat, market, groups):
        snaps = B.load(2025, "close")
        a, b = rungs(b0, model, snaps, 2025, market), rungs(b1, model, snaps, 2025, market)
        if a.empty or b.empty:
            return {"n": 0}
        key = ["game_id", "player_id", "line", "book"]
        a, b = a[a["y"] != a["line"]].drop_duplicates(key), b[b["y"] != b["line"]].drop_duplicates(key)
        a = a[a["group"].isin(groups)]
        j = a[key + ["y", "our_over", "books"]].merge(b[key + ["our_over"]], on=key, suffixes=("_w", "_o"))
        x = pd.DataFrame({"game_id": j["game_id"], "hit": (j["y"] > j["line"]).astype(float), "p_cur": j["our_over_w"],
                          "p_new": j["our_over_o"], "books": j["books"]})
        return block(x)

    t0 = time.time()
    res = {"plan": "claude/plan-vacated-usage-allocation-test-2026-12-02.md", "league": "nfl", "pieces": {}}
    OUT = HERE / "out" / (f"vacated_usage_test_nfl_{only}.json" if only else "vacated_usage_test_nfl.json")
    OUT.parent.mkdir(exist_ok=True)
    cur = project({})
    print("current board", round(time.time() - t0), "s", flush=True)
    TUNE = {"tuning": PT.TUNE["nfl"]}
    for piece in ((only,) if only else ("nfl_car", "nfl_tgt")):
        spec = PIECES[piece]
        col, first = spec["col"], spec["first"]
        grp_first = spec["stats"][first]
        info = {"versions": {}}
        # B's floor: game-day, tuning, first stat
        fl = {}
        for f in FLOORS:
            gd = project({col: ("B", f)}, ("gameday",))
            fl[f] = PT.rmse(cur["gameday"], gd["gameday"], first, grp_first, *PT.TUNE["nfl"], PT.nfl_mask)
            print(piece, "floor", f, fl[f]["without"], flush=True)
        bf = min(fl, key=lambda f: fl[f]["without"])
        info["B_floor_grid"] = {str(f): v for f, v in fl.items()}
        info["B_floor_chosen"] = bf
        res["pieces"][piece] = info
        OUT.write_text(json.dumps(res, indent=1, default=float))
        cands = {"A": ("A",), "B": ("B", bf), "C": ("C",)}
        proj, ok = {}, {}
        for v, vs in cands.items():
            proj[v] = project({col: vs})
            tm = rm(cur, proj[v], piece, TUNE)
            info["versions"][v] = {"spec": list(vs), "tuning": tm, "better_on_every_tuning_measure": tuning_ok(tm)}
            ok[v] = tuning_ok(tm)
            print(piece, v, "tuning ok" if ok[v] else "tuning not ok", {k: m["diff"] for k, m in tm.items()}, flush=True)
            OUT.write_text(json.dumps(res, indent=1, default=float))
        passing = [v for v in cands if ok[v]]
        if not passing:
            info["chosen"] = None
            info["verdict"] = "NOT KEPT: no version better than the current board on every tuning measure; holdout not read"
            print(piece, info["verdict"], flush=True)
            OUT.write_text(json.dumps(res, indent=1, default=float))
            continue
        ch = min(passing, key=lambda v: info["versions"][v]["tuning"][f"{first} RMSE gameday tuning"]["without"])
        info["chosen"] = ch
        new = proj[ch]
        ms = rm(cur, new, piece, {"tuning": PT.TUNE["nfl"], "holdout": PT.HOLD["nfl"], "2026": (2026, 2026)})
        grps = tuple(sorted({g for v in spec["stats"].values() for g in v}))
        ms["main lines close game-day 2023-25"] = lines(cur["gameday"], new["gameday"], "close", spec["lines"], grps)
        ms["main lines pricing bet-time 2023-25"] = lines(cur["bettime"], new["bettime"], "flag", spec["lines"], grps)
        ms["floor rungs 65-95% 2025 game-day close"] = floor_rungs(cur["gameday"], new["gameday"], spec["alt"][0], spec["alt"][1], grps)
        info["measures"] = ms
        info["verdict"], info["misses"] = verdict(ms)
        info["reported"] = nfl_reported(cur, new, piece)
        print(piece, ch, info["verdict"], json.dumps({k: (m.get("diff"), m.get("se")) for k, m in ms.items()}), flush=True)
        OUT.write_text(json.dumps(res, indent=1, default=float))
    print("done", round(time.time() - t0), "s")
    return res


def nfl_reported(cur, new, piece) -> dict:
    """Backups when a regular at the same position is known out (bet-time active), and team totals."""
    st = PIECES[piece]["first"]
    col = PIECES[piece]["col"] + "_raw"
    b0, b1 = cur["bettime"], new["bettime"]
    act = b0["active"] == 1
    out_reg = b0[~act & (b0[col] >= 0.30) & b0["season"].between(2019, 2025)][["game_id", "team", "group"]].drop_duplicates()
    k = b0.merge(out_reg.assign(mate_out=1), on=["game_id", "team", "group"], how="left")["mate_out"].fillna(0).to_numpy() == 1
    live = (act & b0["played"].astype(bool) & b0[st].notna() & (b0[col] >= 0.05)).to_numpy() & k
    y = b0[st].to_numpy(float)[live]
    r = {"rows": int(live.sum()), "actual": round(float(y.mean()), 3) if live.any() else None,
         "current_proj": round(float(b0[st + "_proj"].to_numpy(float)[live].mean()), 3) if live.any() else None,
         "candidate_proj": round(float(b1[st + "_proj"].to_numpy(float)[live].mean()), 3) if live.any() else None}
    return {"teammates of a regular (raw share 0.30+) known out, 2019-25, bet-time": r}


# ============================================================================= College

def cfb_run() -> dict:
    import cfb_boosted_props_test as BT
    import cfb_pff_role_test as T
    import cfb_props_real_lines as R
    import props_pruning_test as PT
    import cfb_shutout_test as S
    from cfbmodel import players as PL
    install(PL)
    t, pinfo, games, frame, pg = S.base()
    if not (t.get("route_share", 0) > 0).any():
        sys.exit("no PFF data (set PFF_DATA_DIR to the rhyman7/pff-data clone)")
    PER = {"tuning": [2017, 2018, 2019], "holdout": [2021, 2022, 2023, 2024, 2025], "2026": [2026]}
    FLOOR = {"carries": 4.0, "rush_yds": 20.0, "receptions": 1.5, "rec_yds": 15.0}

    def project(spec, whens=("gameday", "bettime")):
        SPEC.clear()
        SPEC.update(spec)
        try:
            return {w: PT.cfb_project(t, w == "bettime") for w in whens}
        finally:
            SPEC.clear()

    def rm(b0, b1, piece, pers, whens=("gameday", "bettime")):
        out = {}
        for st, grps in PIECES[piece]["stats"].items():
            for w in whens:
                r = T.rmse(b0[w], b1[w], st, list(grps), FLOOR[st], {k: v for k, v in pers.items() if not (k == "2026" and w != "gameday")})
                for per, m in r.items():
                    out[f"{st} RMSE {w} {per}"] = {"n": m["n"], "with": round(m["rmse_current"], 4), "without": round(m["rmse_new"], 4),
                                                   "diff": round(m["mse_diff"], 5), "se": round(m["se"], 5), "z": round(m["z"], 2)}
        return out

    def lines(b0, b1, piece, season, w):
        stat, vol, grps = PIECES[piece]["line"]
        saved = dict(BT.LINE_GROUPS)
        BT.LINE_GROUPS[stat] = grps
        try:
            x = BT.prop_rows(b0, b1, pinfo, games, stat, season)
        finally:
            BT.LINE_GROUPS.clear()
            BT.LINE_GROUPS.update(saved)
        if x.empty:
            return {"n": 0}
        return block(x.rename(columns={"hit": "hit"}))

    def rungs(b0, b1, piece):
        stat, vol, _ = PIECES[piece]["line"]
        R.set_season(2025)
        fr = T.floor_rungs(b0, b1, pinfo, games, stat, vol)
        fr = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in fr.items()}
        n = fr.get("n") or fr.get("rungs") or fr.get("props")
        d = fr.get("new_minus_current", fr.get("diff"))
        return {"n": n, "diff": d, "se": fr.get("se"), "raw": fr}

    t0 = time.time()
    res = {"plan": "claude/plan-vacated-usage-allocation-test-2026-12-02.md", "league": "cfb", "pieces": {}}
    OUT = HERE / "out" / "vacated_usage_test_cfb.json"
    OUT.parent.mkdir(exist_ok=True)
    cur = project({})
    print("current college board", round(time.time() - t0), "s", flush=True)
    for piece in ("cfb_car", "cfb_rec"):
        spec = PIECES[piece]
        col, first = spec["col"], spec["first"]
        info = {"versions": {}}
        fl = {}
        for f in FLOORS:
            gd = project({col: ("B", f)}, ("gameday",))
            r = T.rmse(cur["gameday"], gd["gameday"], first, list(spec["stats"][first]), FLOOR[first], {"tuning": PER["tuning"]})["tuning"]
            fl[f] = round(r["rmse_new"], 5)
            print(piece, "floor", f, fl[f], flush=True)
        bf = min(fl, key=fl.get)
        info["B_floor_grid"] = {str(k): v for k, v in fl.items()}
        info["B_floor_chosen"] = bf
        res["pieces"][piece] = info
        OUT.write_text(json.dumps(res, indent=1, default=float))
        cands = {"A": ("A",), "B": ("B", bf), "C": ("C",)}
        proj, ok = {}, {}
        for v, vs in cands.items():
            proj[v] = project({col: vs})
            tm = rm(cur, proj[v], piece, {"tuning": PER["tuning"]})
            ok[v] = tuning_ok(tm)
            info["versions"][v] = {"spec": list(vs), "tuning": tm, "better_on_every_tuning_measure": ok[v]}
            print(piece, v, "tuning ok" if ok[v] else "tuning not ok", {k: m["diff"] for k, m in tm.items()}, flush=True)
            OUT.write_text(json.dumps(res, indent=1, default=float))
        passing = [v for v in cands if ok[v]]
        if not passing:
            info["chosen"] = None
            info["verdict"] = "NOT KEPT: no version better than the current board on every tuning measure; holdout not read"
            print(piece, info["verdict"], flush=True)
            OUT.write_text(json.dumps(res, indent=1, default=float))
            continue
        ch = min(passing, key=lambda v: info["versions"][v]["tuning"][f"{first} RMSE gameday tuning"]["without"])
        info["chosen"] = ch
        new = proj[ch]
        ms = rm(cur, new, piece, PER)
        for season in (2024, 2025):
            for w in ("gameday", "bettime"):
                ms[f"main lines {season} {w}"] = lines(cur[w], new[w], piece, season, w)
        ms["floor rungs 65-95% 2025 game-day"] = rungs(cur["gameday"], new["gameday"], piece)
        info["measures"] = ms
        info["verdict"], info["misses"] = verdict(ms)
        print(piece, ch, info["verdict"], json.dumps({k: (m.get("diff"), m.get("se")) for k, m in ms.items()}), flush=True)
        OUT.write_text(json.dumps(res, indent=1, default=float))
    print("done", round(time.time() - t0), "s")
    return res


if __name__ == "__main__":
    lg = sys.argv[1] if len(sys.argv) > 1 else "nfl"
    if lg in ("nfl_car", "nfl_tgt"):      # one NFL piece alone (to run the two in parallel; same rule)
        nfl_run(lg)
    else:
        {"nfl": nfl_run, "cfb": cfb_run}[lg]()
