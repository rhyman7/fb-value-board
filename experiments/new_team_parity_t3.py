"""Plan T3 (fix H17, review F-18): parity check of the aligned new_team mask (Dec 15, 2026).

    PFF_DATA_DIR=<pff-data clone> python experiments/new_team_parity_t3.py

Plan written before the run: Project doc claude/plan-h17-t3-new-team-parity-2026-12-15.md.
Board (new_team built with the mask misaligned, roles.py before H17) vs fixed (roles.py after H17), everything
else identical: players.walk_forward, players_ml.add_features (with PFF routes), players_ml.walk_forward from
FIRST_TEST_SEASON, the Questionable step.
Stats: the adopted ones (RB carries, RB rushing yards, WR/RB receptions, WR/RB receiving yards).
Measures, fixed minus board, paired by player-game, SEs clustered by game: RMSE game-day and bet-time on 2019-25
and on 2026 (MAE and bias reported); props check: Brier at DK/FD main lines, 2023-25 and 2026 (closing snapshot
with game-day, pricing snapshot with bet-time).
Rule: a bug fix, not a keep-rule judgement. It ships if nothing is worse by more than 1 SE; anything worse by
more than 1 SE goes to Ryan first.

Writes experiments/out/new_team_parity_t3.json (scores only, never PFF rows).
"""
from __future__ import annotations
def _prop_log(path):
    """The NFL prop log became weekly files under data/props/prop_log/ on Dec 19, 2026 (review item B1).
    Given the old prop_log.csv path, hand pandas the weekly files joined, header once (same rows,
    same order as nflmodel.proplog.read_log). The old file is used if it still exists."""
    import glob as _g, io as _io, os as _os
    path = str(path)
    if _os.path.exists(path):
        return path
    files = sorted(_g.glob(_os.path.join(path[:-len(".csv")], "*.csv")))
    if not files:
        return path
    parts = []
    for i, f in enumerate(files):
        with open(f, newline="") as fh:
            t = fh.read()
        parts.append(t if i == 0 else t.split("\n", 1)[1] if "\n" in t else "")
    return _io.StringIO("".join(parts))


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

import air_yards_wopr_test as AW  # noqa: E402
import _roles_before_h17 as ROLES_OLD  # noqa: E402
from nflmodel import config as C, players as PL, players_ml as ML, propbackfill as B, props as P, roles  # noqa: E402

OUT = HERE / "out" / "new_team_parity_t3.json"
AW.CACHE = Path("/tmp/h17/tables_pff.pkl")
HOLD, LIVE = (2019, 2025), (2026, 2026)
STATS = {"carries": ("RB",), "rush_yds": ("RB",), "receptions": ("WR", "RB"), "rec_yds": ("WR", "RB")}


def project(table, R, features) -> pd.DataFrame:
    pall = PL.walk_forward(table, first_test=C.FIRST_TEST_SEASON)
    saved = roles.features
    roles.features = features
    try:
        x = ML.add_features(pall, R)
    finally:
        roles.features = saved
    ml = ML.questionable(ML.walk_forward(x, first=C.FIRST_TEST_SEASON), first=C.FIRST_TEST_SEASON, snaps=R.get("snaps"))
    return ml.merge(PL.season_average(table), on=["game_id", "player_id"], how="left").reset_index(drop=True), x


def err(base, cand, st, groups, per) -> dict:
    k = (base["played"].astype(bool) & (base["active"] == 1) & base["group"].isin(groups) & base["season"].between(*per)
         & base[st].notna()).to_numpy()
    y = base[st].to_numpy(float)[k]
    a, b = base[st + "_proj"].to_numpy(float)[k], cand[st + "_proj"].to_numpy(float)[k]
    g = base["game_id"].to_numpy()[k]
    e0, e1 = (a - y) ** 2, (b - y) ** 2
    r0, r1 = float(np.sqrt(e0.mean())), float(np.sqrt(e1.mean()))
    cl = pd.Series(e1 - e0).groupby(g).sum()
    se_mse = float(cl.std(ddof=1) * np.sqrt(len(cl)) / k.sum())
    ad = pd.Series(np.abs(b - y) - np.abs(a - y)).groupby(g).sum()
    return {"n": int(k.sum()), "games": int(len(cl)), "rmse_board": round(r0, 4), "rmse_fixed": round(r1, 4),
            "diff": round(r1 - r0, 5), "se": round(se_mse / (2 * r0), 5), "z": round((r1 - r0) / (se_mse / (2 * r0)), 2) if se_mse else 0.0,
            "mae_diff": round(float(np.abs(b - y).mean() - np.abs(a - y).mean()), 5),
            "mae_se": round(float(ad.std(ddof=1) * np.sqrt(len(ad)) / k.sum()), 5),
            "bias_board": round(float((y - a).mean()), 3), "bias_fixed": round(float((y - b).mean()), 3),
            "avg_abs_change": round(float(np.abs(b - a).mean()), 3), "max_abs_change": round(float(np.abs(b - a).max()), 2)}


def snaps_2026(kind: str) -> pd.DataFrame:
    """2026 main lines from the live prop log in the history files' shape (the 2026 history holds anytime TD
    only): one row per book and side, the last logged price of that snapshot kind per game, player, line."""
    x = pd.read_csv(_prop_log(C.DATA / "props" / "prop_log.csv"))
    x = x[(x["season"] == 2026) & (x["snapshot"] == kind) & ~x["market"].str.endswith("_alternate")
          & (x["market"] != "player_anytime_td")].sort_values("time")
    rows = []
    for r in x.itertuples():
        for book, q in json.loads(r.books).items():
            if q and q[0] is not None and q[1] is not None:
                rows += [{"game_id": r.game_id, "player": r.player, "market": r.market, "line": r.line, "book": book, "side": "over", "price": q[0]},
                         {"game_id": r.game_id, "player": r.player, "market": r.market, "line": r.line, "book": book, "side": "under", "price": q[1]}]
    return pd.DataFrame(rows)


_PRICED = {}


def priced(base, cand, kind, season, when):
    """Both versions priced at one season's lines (cached: one model fit per version and season)."""
    import props_real_lines as RL
    key = (when, kind, season)
    if key not in _PRICED:
        snaps = snaps_2026(kind) if season == 2026 else B.load(season, kind)
        snaps = snaps[snaps["market"].isin(["player_rush_attempts", "player_rush_yds", "player_receptions", "player_reception_yds"])]
        _PRICED[key] = None if snaps.empty else [RL.priced(t, m, snaps, season) for t, m in zip((base, cand), AW._models(base, cand, season))]
    return _PRICED[key]


def brier(base, cand, kind, seasons, stats, groups, when) -> dict:
    got = {"now": [], "cand": []}
    for season in seasons:
        pr = priced(base, cand, kind, season, when)
        if pr is None:
            continue
        for k, x in zip(("now", "cand"), pr):
            got[k].append(x[x["stat"].isin(stats) & x["group"].isin(groups)])
    key = ["game_id", "nname", "market", "line", "book"]
    b0 = pd.concat(got["now"], ignore_index=True)
    x = pd.concat(got["cand"], ignore_index=True).merge(
        b0[key + ["our_over", "our_under"]].rename(columns={"our_over": "b_over", "our_under": "b_under"}), on=key, how="inner")
    x = x[x["y"].notna() & (x["y"] != x["line"])]
    if not len(x):
        return {"n": 0}
    hit = (x["y"] > x["line"]).astype(float)
    ours, was, mkt = x["our_over"] / (x["our_over"] + x["our_under"]), x["b_over"] / (x["b_over"] + x["b_under"]), x["fair_over"]
    d = (ours - hit) ** 2 - (was - hit) ** 2
    cl = d.groupby(x["game_id"]).sum()
    se = float(cl.std(ddof=1) * np.sqrt(len(cl)) / len(x))
    return {"n": int(len(x)), "games": int(len(cl)), "board": round(float(((was - hit) ** 2).mean()), 5),
            "fixed": round(float(((ours - hit) ** 2).mean()), 5), "books": round(float(((mkt - hit) ** 2).mean()), 5),
            "diff": round(float(d.mean()), 6), "se": round(se, 6), "z": round(float(d.mean()) / se, 2) if se else 0.0}


def main():
    T = AW.tables()
    R = T["R"]
    out = {"rule": "ships if nothing is worse by more than 1 SE (fixed minus board; positive = worse)", "rmse": {}, "brier": {}, "flag": {}}
    proj = {}
    cache = Path("/tmp/h17/t3_proj.pkl")
    if cache.exists():
        proj, out["flag"], out["rmse"] = pickle.load(open(cache, "rb"))
    for when in ("gameday", "bettime"):
        if when in proj:
            continue
        b, xb = project(T[when], R, ROLES_OLD.features)
        c, xc = project(T[when], R, roles.features)
        assert (b[["game_id", "player_id"]].to_numpy() == c[["game_id", "player_id"]].to_numpy()).all()
        proj[when] = (b, c)
        j = xb[["game_id", "player_id", "season", "new_team"]].merge(xc[["game_id", "player_id", "new_team"]], on=["game_id", "player_id"], suffixes=("_b", "_f"))
        out["flag"][when] = {lab: {"rows": int(len(d)), "differ": round(float((d.new_team_b != d.new_team_f).mean()), 4),
                                   "rate_board": round(float(d.new_team_b.mean()), 4), "rate_fixed": round(float(d.new_team_f.mean()), 4)}
                             for lab, d in (("2019-25", j[j.season.between(*HOLD)]), ("2026", j[j.season == 2026]))}
        for st, groups in STATS.items():
            for lab, per in (("2019-25", HOLD), ("2026", LIVE)):
                out["rmse"][f"{when} {st} {lab}"] = err(b, c, st, groups, per)
        print(when, "done", flush=True)
        pickle.dump((proj, out["flag"], out["rmse"]), open(cache, "wb"))
    for when, kind in (("gameday", "close"), ("bettime", "flag")):
        b, c = proj[when]
        for st, groups in STATS.items():
            for lab, seasons in (("2023-25", (2023, 2024, 2025)), ("2026", (2026,))):
                out["brier"][f"{when} {st} {lab}"] = brier(b, c, kind, seasons, (st,), groups, when)
        print(when, "brier done", flush=True)
    worse = [k for sec in ("rmse", "brier") for k, v in out[sec].items() if v.get("n") and v.get("se") and v["diff"] > v["se"]]
    better = [k for sec in ("rmse", "brier") for k, v in out[sec].items() if v.get("n") and v.get("se") and v["diff"] < -v["se"]]
    out["worse_by_more_than_1se"], out["better_by_more_than_1se"] = worse, better
    out["verdict"] = "ships" if not worse else "to Ryan first"
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({"verdict": out["verdict"], "worse": worse, "better": better}, indent=1))


if __name__ == "__main__":
    main()
