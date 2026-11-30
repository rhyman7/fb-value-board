"""Pre-set test: do the props additions still earn their place on today's board? (Nov 29, 2026)

    PFF_DATA_DIR=<pff-data clone> python experiments/props_pruning_test.py nfl
    PFF_DATA_DIR=<pff-data clone> python experiments/props_pruning_test.py cfb

Plan, written before any run: Project doc claude/plan-props-pruning-test-2026-11-29.md. This script
was committed before its first run.

Each addition is switched off ALONE against the full board (production code, private PFF data), and
the board without it is scored against the board with it, on the stats it touches only.

NFL (this script):
  N1 PFF route share in the boosted step          players_ml.add_features(routes=False)
  N2 PFF passing grade + opponent coverage         drop pff_pass_grade, pff_opp_cov from CAL_EXTRA["pass_yds"]
  N3 WOPR standing, WR/TE receiving yards          woprstanding.apply not run
  N5 per-start QB rushing (Nov 9)                  the starters' own rushing step skipped (no car_share_qbst)
  N7 the boosted step (Oct 31)                     the chain's projection kept for players_ml.ADOPT
  N4 role change in the prop spread and N6 the over-lean shade are distribution / pricing steps: scored
     by their own scripts on today's code (experiments/role_change_spread_test.py,
     experiments/props_over_lean_test.py), with-vs-without read as the ablation.
College: C1 PFF skill pairs, C4 big-underdog QB term, C5 Questionable/GTD shading in this script's cfb
  section; C2 QB rushing shift, C3 role change, C6 props nudge by their own scripts on today's code.

The board pipeline in both arms: players.walk_forward -> players_ml boosted step -> Questionable step ->
WOPR standing (NFL). Defense-vs-position, the last multiplier, is left out of both arms, as in the tests
that put these items on. WOPR's constants are the board's (fitted on 2014-2025), so its in-sample seasons
favour keeping it; said here, as the plan says, this test can only find additions that add nothing.

Measures, per item, on the stats it touches:
  1. RMSE, game-day and bet-time, tuning (NFL 2014-18, college 2017-19) and holdout (2019-25 / 2021-25)
  2. Brier at the DK/FD main lines: NFL 2023-25 close with game-day and pricing snapshot with bet-time;
     college 2024-25 game-day and bet-time
  3. Floor rungs (the books' reading 65-95%), pricing snapshot, bet-time, where alternate lines exist
  2026 reported, not judged. Paired by player-game, SE clustered by game.
"diff" below is (board WITHOUT the item) minus (board WITH it): negative means the item hurts.
Rule:
  - comes off (proposal to Ryan): without it is not worse by 1 paired SE on any measure and not worse at
    all on any holdout lines measure (main lines, rungs);
  - stays: without it is worse by 1 SE or more on any holdout measure;
  - otherwise "earns little", stays on.
  - two or more items that qualify to come off on the same stat are switched off together and the same
    rule is run on the pair before anything is proposed.
Nothing changes on a board. Writes experiments/out/props_pruning_test_<league>.json (scores only).
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

TUNE = {"nfl": (2014, 2018), "cfb": (2017, 2019)}
HOLD = {"nfl": (2019, 2025), "cfb": (2021, 2025)}


# ============================================================================ NFL

def nfl_tables() -> dict:
    from nflmodel import config as C
    cache = C.RAW / "props_pruning_nfl_tables.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    from nflmodel import data, extra, game_roles, injuries, model, pff_qb, players as PL, players_data, roles, weather
    from nflmodel.features_ext import PRODUCTION_METRICS, ExtRatingEngine
    games, tg, qb, _ = data.load_all(refresh=False, verbose=False, with_stats=True)
    te, qe = extra.load_extra(refresh_current=False, verbose=False)
    games = weather.fill_wind(games, verbose=False)
    inj = injuries.load_injuries(games, refresh_current=False, verbose=False)
    prior = pff_qb.load(qb, sorted(games.season.unique()))
    print("quarterback prior:", "PFF grades" if prior is not None else "flat (NOT the production model)", flush=True)
    engine = ExtRatingEngine(tg, qb, te, qe, extra_metrics=PRODUCTION_METRICS, games=games, qb_prior_model=prior)
    base = model.build_frame(games, engine, injuries=inj)
    pg, pinfo = players_data.load_player_games(refresh_current=False, verbose=False)
    avail = PL.load_availability(refresh_current=False, verbose=False)
    rush = injuries.load_pass_rush(games, refresh_current=False, verbose=False)
    R = roles.load_all(games, refresh_current=False, verbose=False)
    f0, _ = model.walk_forward(base)
    rows = PL.player_rows(PL.team_games(f0, pg), pg, avail, pinfo)
    frame, _ = model.walk_forward(game_roles.attach(base, game_roles.team_features(rows, R, avail)))
    out = {"R": R}
    for when, pre in (("gameday", False), ("bettime", True)):
        out[when] = PL.build(frame, pg, pinfo, avail, inj, rush, games=games, overrides=None, pregame=pre)
        print(when, len(out[when]), flush=True)
    C.RAW.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(cache, "wb"))
    return out


def nfl_project(table: pd.DataFrame, R: dict, off: frozenset = frozenset()) -> pd.DataFrame:
    """The board's player projections with the items in `off` switched off."""
    from nflmodel import config as C, players as PL, players_ml as ML, woprstanding as W
    saved = {k: list(v) for k, v in PL.CAL_EXTRA.items()}
    t = table
    if "N2" in off:
        PL.CAL_EXTRA["pass_yds"] = [c for c in saved["pass_yds"] if c not in ("pff_pass_grade", "pff_opp_cov")]
    if "N5" in off:
        t = table.drop(columns=[c for c in ("car_share_qbst",) if c in table])
    try:
        pall = PL.walk_forward(t, first_test=C.FIRST_TEST_SEASON)
    finally:
        PL.CAL_EXTRA.clear()
        PL.CAL_EXTRA.update(saved)
    x = ML.add_features(pall, R, routes="N1" not in off)
    raw = ML.walk_forward(x, first=C.FIRST_TEST_SEASON)
    if "N7" in off:   # the chain's own projection for the adopted stats and positions
        key = ["game_id", "player_id"]
        ch = pall.set_index(key)
        for st, grps in ML.ADOPT.items():
            sel = raw["group"].isin(grps).to_numpy()
            idx = pd.MultiIndex.from_frame(raw.loc[sel, key])
            raw.loc[sel, st + "_proj"] = ch[st + "_proj"].reindex(idx).to_numpy()
    ml = ML.questionable(raw, first=C.FIRST_TEST_SEASON, snaps=R.get("snaps"))
    if "N3" not in off:
        for s in sorted(ml.season.unique()):
            ml, _ = W.apply(ml, table, int(s))
    return ml.sort_values(["game_id", "player_id"]).reset_index(drop=True)


def nfl_mask(p: pd.DataFrame, st: str, groups) -> pd.Series:
    live = p["played"].astype(bool) & (p["active"] == 1) & (p["season"] >= 2014) & p[st].notna() & p["group"].isin(groups)
    if st == "pass_yds" or tuple(groups) == ("QB",):      # quarterbacks: projected starters
        return live & (p["pass_att_proj"] >= 10)
    if st in ("rush_yds", "carries"):
        return live & (p["rush_yds_proj"] >= 10)
    return live & (p["receptions_proj"] >= 1)


def rmse(base, cand, st, groups, lo, hi, maskf) -> dict:
    assert (base[["game_id", "player_id"]].to_numpy() == cand[["game_id", "player_id"]].to_numpy()).all()
    k = (maskf(base, st, groups) & base["season"].between(lo, hi)).to_numpy()
    y = base[st].to_numpy(float)[k]
    e0 = (base[st + "_proj"].to_numpy(float)[k] - y) ** 2
    e1 = (cand[st + "_proj"].to_numpy(float)[k] - y) ** 2
    r0, r1 = float(np.sqrt(e0.mean())), float(np.sqrt(e1.mean()))
    cl = pd.Series(e1 - e0).groupby(base["game_id"].to_numpy()[k]).sum()
    return {"n": int(k.sum()), "with": round(r0, 4), "without": round(r1, 4), "diff": round(r1 - r0, 5),
            "se": round(float(cl.std(ddof=1) * np.sqrt(len(cl)) / k.sum() / (2 * r0)), 5)}


ALT = {"rec_yds": "player_reception_yds_alternate", "rush_yds": "player_rush_yds_alternate",
       "pass_yds": "player_pass_yds_alternate"}


def nfl_rungs(base, cand, st, groups) -> dict:
    """Brier on the alternate rungs the books read at 65-95% (pricing snapshot, bet-time), 2023-25."""
    import air_yards_wopr_test as AW
    from nflmodel import propbackfill as B
    from nfl_pff_prop_inputs_test import rungs
    key = ["game_id", "player_id", "stat", "line", "book"]
    got = {"with": [], "without": []}
    for season in (2023, 2024, 2025):
        snaps = B.load(season, "flag")
        if snaps.empty:
            continue
        for k, t, m in zip(("with", "without"), (base, cand), AW._models(base, cand, season)):
            r = rungs(t, m, snaps, season, ALT[st])
            if not r.empty:
                got[k].append(r[r["group"].isin(groups)])
    if not got["with"]:
        return {"n": 0}
    a = pd.concat(got["with"], ignore_index=True)
    b = pd.concat(got["without"], ignore_index=True)
    a, b = a[a["y"] != a["line"]].drop_duplicates(key), b[b["y"] != b["line"]].drop_duplicates(key)
    j = a[key + ["y", "our_over", "books"]].merge(b[key + ["our_over"]], on=key, suffixes=("_w", "_o"))
    if j.empty:
        return {"n": 0}
    hit = (j["y"] > j["line"]).astype(float)
    d = (j["our_over_o"] - hit) ** 2 - (j["our_over_w"] - hit) ** 2
    cl = d.groupby(j["game_id"]).sum()
    return {"n": int(len(j)), "with": round(float(((j["our_over_w"] - hit) ** 2).mean()), 5),
            "without": round(float(((j["our_over_o"] - hit) ** 2).mean()), 5), "books": round(float(((j["books"] - hit) ** 2).mean()), 5),
            "diff": round(float(d.mean()), 6), "se": round(float(cl.std(ddof=1) * np.sqrt(len(cl)) / len(j)), 6)}


def nfl_lines(base, cand, kind, stats, groups) -> dict:
    import air_yards_wopr_test as AW
    r = AW.brier(base, cand, kind, stats, groups)
    return {"n": r["n"], "with": r["now"], "without": r["candidate"], "books": r["books"], "diff": r["diff"], "se": r["se"]}


NFL_ITEMS = {
    "N1": {"name": "PFF route share in the boosted step", "stats": {"receptions": ("WR", "RB"), "rec_yds": ("WR", "RB")}},
    "N2": {"name": "PFF passing grade + opponent coverage in passing yards", "stats": {"pass_yds": ("QB",)}},
    "N3": {"name": "WOPR standing in WR/TE receiving yards", "stats": {"rec_yds": ("WR", "TE")}},
    "N5": {"name": "Per-start QB rushing projections", "stats": {"rush_yds": ("QB",), "carries": ("QB",)}},
    "N7": {"name": "The boosted step", "stats": {"carries": ("RB",), "rush_yds": ("RB",), "receptions": ("WR", "RB"), "rec_yds": ("WR", "RB")}},
}


def judge(ms: dict, league: str) -> str:
    """ms: name -> measure dict with diff, se (diff = without - with; lower is better)."""
    # an item that changes nothing on these seasons (diff and se both 0) is not scorable here
    scored = {n: m for n, m in ms.items() if m.get("n") and "2026" not in n and (m["diff"] != 0 or m["se"] != 0)}
    if not scored:
        return "NOT SCORABLE on the tuning and holdout seasons (it changes nothing there); judged by its January recheck"
    hold = {n: m for n, m in scored.items() if "holdout" in n}
    if any(m["diff"] > 0 and m["diff"] >= m["se"] for m in hold.values()):
        return "STAYS: the board is worse without it by 1 SE or more on a holdout measure"
    lines_hold = [m for n, m in scored.items() if "lines" in n or "rungs" in n]
    worse_1se = any(m["diff"] > 0 and m["diff"] >= m["se"] for m in scored.values())
    if not worse_1se and all(m["diff"] <= 0 for m in lines_hold):
        return "COMES OFF (proposal): not worse by 1 SE anywhere and not worse at any lines measure"
    return "EARNS LITTLE: stays on (no holdout measure 1 SE worse without it, but not clean enough to come off)"


def nfl_score(B0: dict, B1: dict, stats: dict) -> dict:
    lg = "nfl"
    ms = {}
    for st, grps in stats.items():
        for w in ("gameday", "bettime"):
            for per, (lo, hi) in (("tuning", TUNE[lg]), ("holdout", HOLD[lg]), ("2026", (2026, 2026))):
                ms[f"{st} {'/'.join(grps)} RMSE {w} {per}"] = rmse(B0[w], B1[w], st, grps, lo, hi, nfl_mask)
    line_stats = tuple(s for s in stats if s in ("pass_yds", "rush_yds", "rec_yds", "receptions"))
    groups = tuple(sorted({g for v in stats.values() for g in v}))
    if line_stats:
        ms["main lines close game-day 2023-25 holdout"] = nfl_lines(B0["gameday"], B1["gameday"], "close", line_stats, groups)
        ms["main lines pricing bet-time 2023-25 holdout"] = nfl_lines(B0["bettime"], B1["bettime"], "flag", line_stats, groups)
    for st, grps in stats.items():
        if st in ALT:
            ms[f"{st} floor rungs 65-95% bet-time 2023-25 holdout"] = nfl_rungs(B0["bettime"], B1["bettime"], st, grps)
    return ms


def run_nfl() -> dict:
    T = nfl_tables()
    R = T["R"]
    full = {w: nfl_project(T[w], R) for w in ("gameday", "bettime")}
    print("full board projected", flush=True)
    res = {"plan": "claude/plan-props-pruning-test-2026-11-29.md", "items": {}}
    off_ok = []
    for item, spec in NFL_ITEMS.items():
        alt = {w: nfl_project(T[w], R, frozenset({item})) for w in ("gameday", "bettime")}
        ms = nfl_score(full, alt, spec["stats"])
        v = judge(ms, "nfl")
        res["items"][item] = {"name": spec["name"], "measures": ms, "verdict": v}
        print(item, v, json.dumps({k: (m.get("diff"), m.get("se")) for k, m in ms.items()}), flush=True)
        if v.startswith("COMES OFF"):
            off_ok.append(item)
        OUT("nfl").write_text(json.dumps(res, indent=1, default=str))
    # overlap check: items that qualify and share a stat are switched off together
    pairs = []
    for i, a in enumerate(off_ok):
        for b in off_ok[i + 1:]:
            shared = set(NFL_ITEMS[a]["stats"]) & set(NFL_ITEMS[b]["stats"])
            if shared:
                pairs.append((a, b, shared))
    res["overlap"] = {}
    for a, b, shared in pairs:
        alt = {w: nfl_project(T[w], R, frozenset({a, b})) for w in ("gameday", "bettime")}
        stats = {**NFL_ITEMS[a]["stats"], **NFL_ITEMS[b]["stats"]}
        ms = nfl_score(full, alt, stats)
        res["overlap"][f"{a}+{b}"] = {"measures": ms, "verdict": judge(ms, "nfl")}
        print(a, b, res["overlap"][f"{a}+{b}"]["verdict"], flush=True)
    OUT("nfl").write_text(json.dumps(res, indent=1, default=str))
    return res

# ============================================================================ College

CFB_ITEMS = {
    "C1": {"name": "PFF skill and matchup inputs", "stats": {"pass_yds": ("QB",), "rec_yds": ("WR", "TE", "RB"), "receptions": ("WR", "TE", "RB")}},
    "C4": {"name": "Quarterbacks on big underdogs", "stats": {"pass_yds": ("QB",)}},
}
CFB_PFF_COLS = ("pff_yprr", "pff_opp_cov", "pff_pass_grade")


def cfb_project(t: pd.DataFrame, bt: bool, off: frozenset = frozenset()) -> pd.DataFrame:
    import cfb_shutout_test as S
    from cfbmodel import players as PL
    saved = {k: list(v) for k, v in PL.CAL_EXTRA.items()}
    real_dog = PL.underdog_qb
    if "C1" in off:
        for st in ("receptions", "rec_yds", "pass_yds"):
            PL.CAL_EXTRA[st] = [c for c in saved[st] if c not in CFB_PFF_COLS]
    if "C4" in off:
        PL.underdog_qb = lambda p, params=None: p
    try:
        p = PL.walk_forward(S.tables(t, bt))
    finally:
        PL.CAL_EXTRA.clear()
        PL.CAL_EXTRA.update(saved)
        PL.underdog_qb = real_dog
    return p.sort_values(["game_id", "player_id"]).reset_index(drop=True)


def cfb_rows(p: pd.DataFrame, st: str, groups, item: str) -> np.ndarray:
    live = p["played"].astype(bool) & (p["appeared"] == 1) & p["group"].isin(groups) & p[st].notna()
    if st == "pass_yds":
        if item == "C4":   # the rows of the test that put it on: starters
            return (live & (p["att_share"] >= 0.5) & (p["pass_att"] > 0)).to_numpy()
        return (live & (p["pass_yds_proj"] >= 100)).to_numpy()
    return (live & ((p["rec_yds_proj"] >= 15) | (p["receptions_proj"] >= 1.5))).to_numpy()


def cfb_rmse(base, cand, st, groups, item, lo, hi) -> dict:
    assert (base[["game_id", "player_id"]].to_numpy() == cand[["game_id", "player_id"]].to_numpy()).all()
    k = cfb_rows(base, st, groups, item) & base["season"].between(lo, hi).to_numpy()
    y = base[st].to_numpy(float)[k]
    e0 = (base[st + "_proj"].to_numpy(float)[k] - y) ** 2
    e1 = (cand[st + "_proj"].to_numpy(float)[k] - y) ** 2
    if not k.any():
        return {"n": 0}
    r0, r1 = float(np.sqrt(e0.mean())), float(np.sqrt(e1.mean()))
    cl = pd.Series(e1 - e0).groupby(base["game_id"].to_numpy()[k]).sum()
    return {"n": int(k.sum()), "with": round(r0, 4), "without": round(r1, 4), "diff": round(r1 - r0, 5),
            "se": round(float(cl.std(ddof=1) * np.sqrt(len(cl)) / k.sum() / (2 * r0)), 5)}


def cfb_lines(base, cand, pinfo, games, st, grp, season) -> dict:
    import chatgpt_player_changes_test as CG
    cols = ["pass_yds_proj"] if st == "pass_yds" else ["rec_yds_proj", "receptions_proj"]
    r = CG.brier(base, cand, pinfo, games, grp, st, season, cols)
    if not r.get("props"):
        return {"n": 0}
    return {"n": r["props"], "with": r["now"], "without": r["new"], "books": r["books"], "diff": r["diff"], "se": r["se"]}


def run_cfb() -> dict:
    import cfb_shutout_test as S
    t, pinfo, games, frame, pg = S.base()
    snaps, _ = S.snaps(t, pinfo)
    def tag(p):
        p = p.merge(snaps[["game_id", "player_id"]].drop_duplicates().assign(anysnap=1), on=["game_id", "player_id"], how="left")
        p["anysnap"] = p["anysnap"].fillna(0).astype(int)
        return p
    full = {w: tag(cfb_project(t, w == "bettime")) for w in ("gameday", "bettime")}
    print("full college board projected", flush=True)
    res = {"plan": "claude/plan-props-pruning-test-2026-11-29.md", "items": {}}
    off_ok = []
    for item, spec in CFB_ITEMS.items():
        alt = {w: tag(cfb_project(t, w == "bettime", frozenset({item}))) for w in ("gameday", "bettime")}
        ms = {}
        for st, grps in spec["stats"].items():
            for w in ("gameday", "bettime"):
                for per, (lo, hi) in (("tuning", TUNE["cfb"]), ("holdout", HOLD["cfb"]), ("2026", (2026, 2026))):
                    ms[f"{st} {'/'.join(grps)} RMSE {w} {per}"] = cfb_rmse(full[w], alt[w], st, grps, item, lo, hi)
            if st in ("pass_yds", "rec_yds"):
                for grp in grps:
                    for season in (2024, 2025):
                        for w in ("gameday", "bettime"):
                            ms[f"{st} {grp} main lines {season} {w} holdout"] = cfb_lines(full[w], alt[w], pinfo, games, st, grp, season)
        v = judge(ms, "cfb")
        res["items"][item] = {"name": spec["name"], "measures": ms, "verdict": v}
        print(item, v, json.dumps({k: (m.get("diff"), m.get("se")) for k, m in ms.items()}), flush=True)
        if v.startswith("COMES OFF"):
            off_ok.append(item)
        OUT("cfb").write_text(json.dumps(res, indent=1, default=str))
    res["not scored here"] = {
        "C5 Questionable / GTD shading": "the official availability reports exist only from 2026, so the tuning and holdout seasons have nothing to switch off; it stays with its January recheck",
        "college floor rungs": "not scored in this pass (the measure was built for NFL alternate lines); main lines only"}
    if len(off_ok) == 2 and set(CFB_ITEMS[off_ok[0]]["stats"]) & set(CFB_ITEMS[off_ok[1]]["stats"]):
        res["overlap"] = "C1 and C4 both qualify and share passing yards: run them off together before proposing either"
    OUT("cfb").write_text(json.dumps(res, indent=1, default=str))
    return res


def OUT(league: str) -> Path:
    (HERE / "out").mkdir(exist_ok=True)
    return HERE / "out" / f"props_pruning_test_{league}.json"


def rejudge(league: str) -> dict:
    """Re-read the verdicts from the saved scores (after the Nov 29 judge fix: a measure that does not
    move, diff = se = 0, no longer counts as "worse by 1 SE")."""
    r = json.loads(OUT(league).read_text())
    for v in r["items"].values():
        v["verdict"] = judge(v["measures"], league)
    for v in (r.get("overlap") or {}).values() if isinstance(r.get("overlap"), dict) else []:
        v["verdict"] = judge(v["measures"], league)
    OUT(league).write_text(json.dumps(r, indent=1, default=str))
    return r


if __name__ == "__main__":
    lg = sys.argv[1] if len(sys.argv) > 1 else "nfl"
    if lg.startswith("rejudge-"):
        rejudge(lg.split("-", 1)[1])
    elif lg == "nfl-build":
        nfl_tables()
    elif lg == "nfl":
        run_nfl()
    elif lg == "cfb":
        run_cfb()
