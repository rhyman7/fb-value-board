"""Pre-set test: how much of a known-absent player's share the college projections hand to his
teammates (fix C9 section 5, Dec 5, 2026).

    PFF_DATA_DIR=<pff-data clone> python experiments/cfb_out_share_test.py

Plan, saved before any run: Project doc claude/plan-cfb-out-player-share-2026-12-05.md. This script
was committed before its first scored run.

Known absence (stand-in for "listed Out", no designation history): a played game where the player
was expected (stat in the team's previous game) and did not appear. Every backtest keeps such a
player in the team's share total; the live board removes a listed-out player and hands his share on
in full (shares rescaled, 0.85 floor).

With w the part of a known-absent player's raw share kept in the total:
    share = raw (others) / max(sum of others' raw + w x absent raw, 0.85)
Versions (per piece):
  L (current, the live practice on history): the fit never removes absences (w = 1), the projected
    season hands them on in full (w = 0)
  A full, fitted: w = 0 in the fit and the projection
  B half:         w = 0.5 in both
  C none:         w = 1 in both
Pieces, judged alone: cfb_car (car_share: carries, rushing yards, RB), cfb_rec (rec_share:
receptions, receiving yards, WR/TE/RB). The other share keeps today's rule in each run.
Fits read the same table as the projection (bet-time fits on bet-time), as in all the tests' chains.

Measures per piece, version minus L, paired, SE clustered by game, lower better (13 judged):
  RMSE of the two stats, game-day and bet-time, tuning 2017-19 and holdout 2021-25 (8)
  Brier at DK/FD main lines (rush yds / rec yds), 2024 and 2025, game-day and bet-time (4)
  Floor rungs 65-95%, 2025, game-day (1)
  plus 2026 game-day RMSE of both stats: not worse (2)
A version goes on only if better than L on every tuning measure; none: the piece stops, holdout not
read. Tie-break: lowest game-day tuning RMSE on the first stat. Kept only if better on all 13, each
holdout RMSE gain >= 1 SE, not worse on 2026. Mixed or under 1 SE: trade-off for Ryan.
Reported, not judged: 2026 weeks 8-13 with the real designations from the frozen archive.
Nothing on the boards changes. Writes experiments/out/cfb_out_share_test.json (scores only).
"""
from __future__ import annotations

import glob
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

import vacated_usage_test as V  # noqa: E402  (scoring helpers only; its own switch is not installed)

PIECES = {
    "cfb_car": {"col": "car_share", "stats": {"carries": ("RB",), "rush_yds": ("RB",)}, "first": "carries", "line": ("rush_yds", "carries", ("RB",))},
    "cfb_rec": {"col": "rec_share", "stats": {"receptions": ("WR", "TE", "RB"), "rec_yds": ("WR", "TE", "RB")}, "first": "receptions",
                "line": ("rec_yds", "receptions", ("WR", "TE", "RB"))},
}
VERSIONS = {"L": (1.0, 0.0), "A": (0.0, 0.0), "B": (0.5, 0.5), "C": (1.0, 1.0)}     # (w in the fit, w in the projection)
PER = {"tuning": [2017, 2018, 2019], "holdout": [2021, 2022, 2023, 2024, 2025], "2026": [2026]}
FLOOR = {"carries": 4.0, "rush_yds": 20.0, "receptions": 1.5, "rec_yds": 15.0}
SPEC: dict = {}           # share column -> (w_fit, w_proj) for the run in progress


def _alloc(c, p, raw, tot):
    v = SPEC.get(c)
    if v is None or "kout" not in p:
        return np.where(tot > 0, raw / tot.clip(lower=0.85), 0.0)
    w = np.where(p["_role"].to_numpy() == 0, v[0], v[1])
    kout = p["kout"].fillna(False).astype(bool).to_numpy()
    r = raw.fillna(0.0)
    others = r.where(~kout, 0.0)
    absent = (r * w).where(kout, 0.0)
    key = [p["game_id"], p["team"]]
    t2 = others.groupby(key).transform("sum") + absent.groupby(key).transform("sum")
    return np.where(t2 > 0, others / t2.clip(lower=0.85), 0.0)


def install(mod):
    """Re-define raw_projection (share step through _alloc) and walk_forward (fit rows tagged _role 0,
    projected rows _role 1). Formulas unchanged when SPEC is empty."""
    ns = mod.__dict__
    ns["_OUT_ALLOC"] = _alloc
    src = inspect.getsource(mod.raw_projection)
    old = "p[c] = np.where(tot > 0, raw / tot.clip(lower=0.85), 0.0)"
    assert src.count(old) == 1
    exec(compile(src.replace(old, "p[c] = _OUT_ALLOC(c, p, raw, tot)"), mod.__file__, "exec"), ns)
    src = inspect.getsource(mod.walk_forward)
    a = "hist = raw_projection(past, att, car)"
    b = 'cur = raw_projection(table[(table["season"] == s) & table["proj_total"].notna()], att, car)'
    assert src.count(a) == 1 and src.count(b) == 1
    src = src.replace(a, "hist = raw_projection(past.assign(_role=0), att, car)")
    src = src.replace(b, 'cur = raw_projection(table[(table["season"] == s) & table["proj_total"].notna()].assign(_role=1), att, car)')
    exec(compile(src, mod.__file__, "exec"), ns)


def archive_outs(t: pd.DataFrame, pinfo: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(game_id, player_id) of players the frozen live board listed Out/Doubtful, weeks 8+ of 2026."""
    from cfbmodel import designations as DES
    rows, n_names = [], 0
    for fn in sorted(glob.glob(str(ROOT / "docs" / "cfb" / "archive" / "2026_w*.json"))):
        d = json.load(open(fn))
        if d["week"] < 8:
            continue
        gid = {k: v.get("game_id") for k, v in d["games"].items()}
        for g, tl in d["teams"].items():
            for x in tl:
                for o in x.get("out") or []:
                    n_names += 1
                    rows.append({"game_id": gid.get(x["game"]), "abbr": x["team"], "key": DES.norm(o["name"]), "car": o.get("car_share"), "rec": o.get("rec_share")})
    o = pd.DataFrame(rows)
    # the archive's players carry team abbreviations; the table carries team names: map via archived player rows
    ab = []
    for fn in sorted(glob.glob(str(ROOT / "docs" / "cfb" / "archive" / "2026_w*.json"))):
        d = json.load(open(fn))
        for g, ps in d["players"].items():
            for p in ps:
                ab.append((d["games"][g].get("game_id"), int(p["id"]), p["team"]))
    ab = pd.DataFrame(ab, columns=["game_id", "player_id", "abbr"])
    x = t[(t.season == 2026) & (t.week >= 8)][["game_id", "team", "player_id", "expected", "appeared"]].copy()
    team_abbr = x.merge(ab, on=["game_id", "player_id"]).drop_duplicates(["game_id", "team"])[["game_id", "team", "abbr"]]
    x = x.merge(team_abbr, on=["game_id", "team"])
    x["key"] = x["player_id"].map(pinfo["name"]).fillna("").map(DES.norm)
    m = x.merge(o[["game_id", "abbr", "key"]].drop_duplicates(), on=["game_id", "abbr", "key"])
    with_share = o[(o.car.fillna(0) > 0) | (o.rec.fillna(0) > 0)]
    hit = with_share.merge(m[["game_id", "abbr", "key"]], on=["game_id", "abbr", "key"])
    acc = {"listed": n_names, "listed_with_usage": int(len(with_share)), "matched_with_usage": int(len(hit)),
           "match_rate_with_usage": round(len(hit) / max(len(with_share), 1), 3), "matched_any": int(len(m))}
    return m[["game_id", "player_id"]].drop_duplicates(), acc


def main():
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
    t["kout"] = t["played"].astype(bool) & (t["expected"] == 1) & (t["appeared"] == 0)

    def project(spec, table=None, whens=("gameday", "bettime")):
        SPEC.clear()
        SPEC.update(spec)
        try:
            return {w: PT.cfb_project(t if table is None else table, w == "bettime") for w in whens}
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

    def lines(b0, b1, piece, season):
        stat, vol, grps = PIECES[piece]["line"]
        saved = dict(BT.LINE_GROUPS)
        BT.LINE_GROUPS[stat] = grps
        try:
            x = BT.prop_rows(b0, b1, pinfo, games, stat, season)
        finally:
            BT.LINE_GROUPS.clear()
            BT.LINE_GROUPS.update(saved)
        return V.block(x) if len(x) else {"n": 0}

    def rungs(b0, b1, piece):
        stat, vol, _ = PIECES[piece]["line"]
        R.set_season(2025)
        fr = T.floor_rungs(b0, b1, pinfo, games, stat, vol)
        fr = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in fr.items()}
        return {"n": fr.get("n") or fr.get("rungs") or fr.get("props"), "diff": fr.get("new_minus_current", fr.get("diff")), "se": fr.get("se"), "raw": fr}

    t0 = time.time()
    OUT = HERE / "out" / "cfb_out_share_test.json"
    OUT.parent.mkdir(exist_ok=True)
    k = t[t["kout"]]
    res = {"plan": "claude/plan-cfb-out-player-share-2026-12-05.md", "pieces": {},
           "sample": {"known_absences_by_season": k.groupby("season").size().to_dict(),
                      "team_games_with_one_by_season": k.drop_duplicates(["game_id", "team"]).groupby("season").size().to_dict(),
                      "played_team_games_by_season": t[t.played.astype(bool)].drop_duplicates(["game_id", "team"]).groupby("season").size().to_dict()}}
    for piece, spec in PIECES.items():
        col, first = spec["col"], spec["first"]
        info = {"versions": {}}
        res["pieces"][piece] = info
        cur = project({col: VERSIONS["L"]})
        print(piece, "L built", round(time.time() - t0), "s", flush=True)
        proj, ok = {}, {}
        for v in ("A", "B", "C"):
            proj[v] = project({col: VERSIONS[v]})
            tm = rm(cur, proj[v], piece, {"tuning": PER["tuning"]})
            ok[v] = V.tuning_ok(tm)
            info["versions"][v] = {"w_fit_proj": VERSIONS[v], "tuning": tm, "better_on_every_tuning_measure": ok[v]}
            print(piece, v, "tuning ok" if ok[v] else "tuning not ok", {kk: m["diff"] for kk, m in tm.items()}, flush=True)
            OUT.write_text(json.dumps(res, indent=1, default=float))
        passing = [v for v in ("A", "B", "C") if ok[v]]
        if not passing:
            info["chosen"] = None
            info["verdict"] = "NOT KEPT: no version better than the current practice on every tuning measure; holdout not read"
            print(piece, info["verdict"], flush=True)
        else:
            ch = min(passing, key=lambda v: info["versions"][v]["tuning"][f"{first} RMSE gameday tuning"]["without"])
            info["chosen"] = ch
            new = proj[ch]
            ms = rm(cur, new, piece, PER)
            for season in (2024, 2025):
                for w in ("gameday", "bettime"):
                    ms[f"main lines {season} {w}"] = lines(cur[w], new[w], piece, season)
            ms["floor rungs 65-95% 2025 game-day"] = rungs(cur["gameday"], new["gameday"], piece)
            info["measures"] = ms
            info["verdict"], info["misses"] = V.verdict(ms)
            print(piece, ch, info["verdict"], json.dumps({kk: (m.get("diff"), m.get("se")) for kk, m in ms.items()}), flush=True)
        OUT.write_text(json.dumps(res, indent=1, default=float))
        # reported: 2026 weeks 8+ with the real designations in place of the stand-in for 2026
        real, acc = archive_outs(t, pinfo)
        t2 = t.copy()
        on26 = t2["season"] == 2026
        t2.loc[on26, "kout"] = False
        key = t2[["game_id", "player_id"]].merge(real.assign(r=True), on=["game_id", "player_id"], how="left")["r"].fillna(False).to_numpy()
        t2.loc[on26.to_numpy() & key, "kout"] = True
        rep = {"matching": acc}
        lv = project({col: VERSIONS["L"]}, t2, ("bettime",))["bettime"]
        alt = {v: project({col: VERSIONS[v]}, t2, ("bettime",))["bettime"] for v in ("A", "B", "C")}
        kt = t2[t2.kout & on26][["game_id", "team"]].drop_duplicates().assign(team_hit=True)
        for st, grps in spec["stats"].items():
            base = lv[(lv.season == 2026) & (lv.week >= 8) & lv.played.astype(bool) & (lv.appeared == 1) & lv.group.isin(grps)]
            base = base.merge(kt, on=["game_id", "team"])
            base = base[base[st + "_proj"] >= FLOOR[st]]
            row = {"n_teammates": int(len(base))}
            for v, P in [("L", lv)] + list(alt.items()):
                j = base[["game_id", "player_id", st]].merge(P[["game_id", "player_id", st + "_proj"]], on=["game_id", "player_id"])
                e = j[st] - j[st + "_proj"]
                cl = e.groupby(j.game_id).sum() - e.groupby(j.game_id).size() * e.mean()
                row[f"result_minus_{v}"] = round(float(e.mean()), 3)
                row[f"se_{v}"] = round(float(np.sqrt((cl ** 2).sum()) / len(e)), 3)
                row[f"rmse_{v}"] = round(float(np.sqrt((e ** 2).mean())), 3)
            rep[st] = row
        info["reported_2026_real_designations_bettime"] = rep
        print(piece, "2026 real designations", json.dumps(rep), flush=True)
        OUT.write_text(json.dumps(res, indent=1, default=float))
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
