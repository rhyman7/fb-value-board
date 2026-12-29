"""Pre-set test: running backs' rushing touchdown share from the board's own (boosted) carries
projection (Dec 29, 2026; tracker W19).

    PFF_DATA_DIR=<pff-data clone> python experiments/rush_td_boosted_carries_test.py

Rule written and saved before any scoring run: Project doc
claude/plan-rush-td-from-boosted-carries-test-2026-12-28.md (approved by Ryan Dec 29, 2026, with the down
and up pieces named before any scoring). Lead: W6 (claude/w6-td-chances-vs-books-results-2026-12-28.md):
backs whose carry share had dropped were too high on anytime TD. The board shows RB carries from the
boosted step (players_ml), but the touchdown chance is built from the plain chain's carries.

ratio = boosted carries / plain-chain carries for a running back, straight after the boosted step (before
the Questionable multiplier), held to 0.5-2; a back with under 0.5 plain-chain carries keeps his number.
Versions (only rush_td_proj changes):
  A  re-split: each changed back's rush_td_proj x ratio, then every player on the team scaled by one factor
     so the team's projected rushing touchdowns add up as before.
  B  scale only: each changed back's rush_td_proj x ratio; teammates untouched.
Pieces, each judged on its own:
  down  only backs with ratio < 1 are changed (the board sees a shrinking role)
  up    only backs with ratio > 1 are changed
Four candidates. Neither version has a fitted number.

Measures (10), QB/RB/WR/TE who were active and played:
  1-2  anytime-TD Brier (1 - exp(-(rec + rush TD projection))), current-model chance 5%+, game-day and
       bet-time, tuning 2016-18 (the boosted step run from 2016 for this test only)
  3-4  rushing-TD RMSE, 3+ projected carries (plain chain), game-day and bet-time, tuning
  5-8  the same four on the holdout 2019-25
  9    Brier on player-games with a DraftKings/FanDuel anytime-TD price, 2023-25, close, game-day projections
  10   the same at the pricing snapshot with bet-time projections
  The books' Brier (implied chance ^ 1.125) beside 9 and 10; Murphy decomposition beside every Brier.
Rule, per piece: a version is chosen on tuning alone (better than the current model on all four tuning
  measures; if both, the lowest game-day tuning anytime-TD Brier). Neither better on all four: that piece's
  holdout and prices are not read. Kept only if better on all 10 and each holdout and price gain >= 1 paired
  SE (clustered by game). Mixed, flat or under 1 SE: a trade-off for Ryan; it does not go live.
Seen seasons: 2019-25 and the 2023-25 prices produced the idea (W6) and are labelled seen; a pass is a
  provisional keep only. 2026 is reported, not judged. Four candidates: about a one-in-five chance one
  passes by luck. W17's switch (REC_TD_POS_WEIGHT) is off in both arms, as on the live board.

Writes experiments/out/rush_td_boosted_carries_test.json (scores and counts only; no PFF rows).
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

from nflmodel import config as C, players as PL, players_ml as ML  # noqa: E402
from nflmodel.scoring import murphy_pair  # noqa: E402
import pos_rec_td_share_test as P  # noqa: E402  (shared scoring helpers; its projection patch is a pass-through)

OUT = HERE / "out" / "rush_td_boosted_carries_test.json"
TUNE, HOLD, IDEA = (2016, 2018), (2019, 2025), (2026, 2026)
ML_FIRST = 2016
GROUPS = ("QB", "RB", "WR", "TE")
P.POS = GROUPS                                   # the price join and the helpers score quarterbacks too
VERSIONS, PIECES = ("A", "B"), ("down", "up")
_cmp, chance, _hit = P._cmp, P.chance, P._hit


def ratio(table, R, base) -> np.ndarray:
    """Boosted / plain carries for running backs, 0.5-2; 1 for everyone else and where there is no boosted number."""
    ml = ML.walk_forward(ML.add_features(base, R), first=ML_FIRST, adopt={"carries": ("RB",)})
    assert (ml[["game_id", "player_id"]].to_numpy() == base[["game_id", "player_id"]].to_numpy()).all()
    lin, new = ml["carries_proj_lin"].to_numpy(float), ml["carries_proj"].to_numpy(float)
    ok = (base["group"] == "RB").to_numpy() & (base["season"] >= ML_FIRST).to_numpy() & (lin >= 0.5) & np.isfinite(new)
    return np.where(ok, np.clip(new / np.where(lin > 0, lin, 1.0), 0.5, 2.0), 1.0), ml


def candidate(base, r, version, piece) -> pd.DataFrame:
    c = base.copy()
    use = np.where(r < 1, r, 1.0) if piece == "down" else np.where(r > 1, r, 1.0) if piece == "up" else r
    old = base["rush_td_proj"].fillna(0).to_numpy(float)
    new = old * use
    if version == "A":
        key = [base["game_id"], base["team"]]
        f = (pd.Series(old).groupby([k.to_numpy() for k in key]).transform("sum") /
             pd.Series(new).groupby([k.to_numpy() for k in key]).transform("sum").replace(0, np.nan)).fillna(1.0).to_numpy()
        new = new * f
    c["rush_td_proj"] = new
    return c


def measures(base, cand, per) -> dict:
    ok = (base["played"].astype(bool) & (base["active"] == 1) & base["season"].between(*per) & base["group"].isin(GROUPS)).to_numpy()
    gid, hit = base["game_id"].to_numpy(), _hit(base)
    c0, c1 = chance(base), chance(cand)
    k = ok & (c0 >= 0.05)
    out = {"anytime Brier": _cmp((c0[k] - hit[k]) ** 2, (c1[k] - hit[k]) ** 2, gid[k])}
    if k.sum():
        out["anytime Brier"]["murphy"] = murphy_pair(c0[k], c1[k], hit[k])
    k = ok & (base["carries_proj"] >= 3).to_numpy()
    y = base["rush_td"].fillna(0).to_numpy(float)[k]
    out["rush_td RMSE"] = _cmp((base["rush_td_proj"].fillna(0).to_numpy(float)[k] - y) ** 2, (cand["rush_td_proj"].to_numpy(float)[k] - y) ** 2, gid[k], root=True)
    return out


def qb_only(base, cand, per) -> dict:
    k = (base["played"].astype(bool) & (base["active"] == 1) & base["season"].between(*per) & (base["group"] == "QB") & (base["att_share"] > 0.5)).to_numpy()
    hit, c0, c1 = _hit(base)[k], chance(base)[k], chance(cand)[k]
    return _cmp((c0 - hit) ** 2, (c1 - hit) ** 2, base["game_id"].to_numpy()[k])


def trend_table(base, cand, r, px) -> dict:
    """Reported: running backs at the 2023-25 closing prices by which way the board's carries lean."""
    rows = px["row"].to_numpy()
    b0, b1 = base.loc[rows], cand.loc[rows]
    d = pd.DataFrame({"group": b0["group"].to_numpy(), "r": r[rows], "hit": _hit(b0), "now": chance(b0), "cand": chance(b1), "books": px["fair"].to_numpy(float),
                      "rtd_p": b0["rush_td_proj"].fillna(0).to_numpy(float), "rtd_c": b1["rush_td_proj"].to_numpy(float), "rtd": b0["rush_td"].fillna(0).to_numpy(float)})
    d = d[d["group"] == "RB"]
    d["lean"] = np.where(d["r"] < 0.9, "boosted 10%+ under plain", np.where(d["r"] > 1.1, "boosted 10%+ over plain", "within 10%"))
    t = d.groupby("lean").agg(n=("hit", "size"), scored=("hit", "mean"), now=("now", "mean"), candidate=("cand", "mean"), books=("books", "mean"),
                              rush_td=("rtd", "mean"), rush_td_now=("rtd_p", "mean"), rush_td_candidate=("rtd_c", "mean"))
    return {k: {c: (int(v[c]) if c == "n" else round(float(v[c]), 4)) for c in t.columns} for k, v in t.iterrows()}


def main():
    assert C.REC_TD_POS_WEIGHT is False
    T = pickle.load(open(P.TABLES, "rb"))
    R = T["R"]
    res = {"accounting": {}}
    now, rat = {}, {}
    for k in ("gameday", "bettime"):
        t = T[k].assign(player_id=T[k]["player_id"].astype(str))
        now[k] = PL.walk_forward(t, first_test=C.FIRST_TEST_SEASON).reset_index(drop=True)
        rat[k], ml = ratio(t, R, now[k])
        if k == "gameday":       # the boosted carries for 2019 on are the board's own, whichever season the step starts in
            ref = ML.walk_forward(ML.add_features(now[k], R), first=C.HOLDOUT_FROM)
            late = (now[k]["season"] >= C.HOLDOUT_FROM).to_numpy()
            assert np.array_equal(ref["carries_proj"].to_numpy(float)[late], ml["carries_proj"].to_numpy(float)[late], equal_nan=True)
        rb = (now[k]["group"] == "RB") & now[k]["played"].astype(bool) & (now[k]["active"] == 1) & (now[k]["season"] >= ML_FIRST)
        r = rat[k][rb.to_numpy()]
        res["accounting"][f"running backs who played, 2016 on, {k}"] = {"rows": int(rb.sum()), "ratio under 1": int((r < 1).sum()), "ratio over 1": int((r > 1).sum()),
                                                                         "unchanged (under 0.5 plain carries)": int((r == 1).sum()), "at the 0.5 or 2 cap": int(((r == 0.5) | (r == 2)).sum()),
                                                                         "median ratio": round(float(np.median(r)), 3)}
    assert (now["gameday"][["game_id", "player_id"]].to_numpy() == now["bettime"][["game_id", "player_id"]].to_numpy()).all()
    res["accounting"]["rows in each table"] = int(len(now["gameday"]))
    print("projections and ratios done", json.dumps(res["accounting"]), flush=True)
    cands = {(v, pc): {k: candidate(now[k], rat[k], v, pc) for k in ("gameday", "bettime")} for v in VERSIONS for pc in PIECES}
    for c in cands.values():      # nothing but rushing touchdowns moves
        for k in ("gameday", "bettime"):
            for st in PL.STATS:
                if st != "rush_td":
                    assert np.array_equal(now[k][st + "_proj"].to_numpy(float), c[k][st + "_proj"].to_numpy(float), equal_nan=True), st
    judged = lambda d: [m for m in d.values() if "diff" in m]
    out, tun = {}, {}
    px = None
    for pc in PIECES:
        tun[pc] = {v: {f"{m} {k}": r for k in ("gameday", "bettime") for m, r in measures(now[k], cands[(v, pc)][k], TUNE).items()} for v in VERSIONS}
        for v in VERSIONS:
            print(pc, v, json.dumps({m: (r["diff"], r["se"]) for m, r in tun[pc][v].items()}), flush=True)
        ok = [v for v in VERSIONS if all(m["diff"] < 0 for m in judged(tun[pc][v]))]
        o = {"better on every tuning measure": ok}
        if not ok:
            o["verdict"] = "Neither version better on every tuning measure: this piece's holdout, prices and 2026 were not read. Not kept."
        else:
            pick = min(ok, key=lambda v: tun[pc][v]["anytime Brier gameday"]["candidate"])
            c = cands[(pick, pc)]
            o["chosen"] = pick
            o["holdout 2019-25 (seen)"] = {f"{m} {k}": r for k in ("gameday", "bettime") for m, r in measures(now[k], c[k], HOLD).items()}
            if px is None:
                px = {"close": P.price_rows(now["gameday"], "close"), "flag": P.price_rows(now["bettime"], "flag")}
                res["accounting"]["prices, closing"] = px["close"][1]
                res["accounting"]["prices, pricing snapshot"] = px["flag"][1]
            o["prices 2023-25 (seen)"] = {"closing, game-day": P.td_prices(now["gameday"], c["gameday"], px["close"][0]),
                                          "pricing snapshot, bet-time": P.td_prices(now["bettime"], c["bettime"], px["flag"][0])}
            later = list(o["holdout 2019-25 (seen)"].values()) + list(o["prices 2023-25 (seen)"].values())
            better = [m["diff"] < 0 for m in judged(tun[pc][pick]) + later]
            o["better on"] = f"{sum(better)} of {len(better)}"
            o["kept"] = bool(all(better) and all(-m["diff"] >= m["se"] for m in later))
            o["verdict"] = ("Kept (provisional; the holdout and prices were seen)." if o["kept"] else
                            "Better on every measure but a holdout or price gain is under 1 SE: a trade-off for Ryan." if all(better)
                            else "Mixed: a trade-off for Ryan, not kept by the rule.")
            p26 = {"close": P.price_rows(now["gameday"], "close", (2026,)), "flag": P.price_rows(now["bettime"], "flag", (2026,))}
            rep = {"starting quarterbacks, anytime Brier, holdout game-day": qb_only(now["gameday"], c["gameday"], HOLD),
                   "running backs by the board's lean, 2023-25 close": trend_table(now["gameday"], c["gameday"], rat["gameday"], px["close"][0]),
                   "by position and role, 2023-25 close": P.roles(now["gameday"], c["gameday"], px["close"][0]),
                   "2026 (not judged)": {f"{m} {k}": r for k in ("gameday", "bettime") for m, r in measures(now[k], c[k], IDEA).items()},
                   "likeliest list": {"2019-25": P.likeliest(now["bettime"], c["bettime"], HOLD), "2026": P.likeliest(now["bettime"], c["bettime"], IDEA)},
                   "upcoming games, ten largest moves (bet-time)": P.upcoming(now["bettime"], c["bettime"])}
            if len(p26["close"][0]):
                rep["2026 prices (not judged)"] = {"closing, game-day": P.td_prices(now["gameday"], c["gameday"], p26["close"][0]),
                                                   "pricing snapshot, bet-time": P.td_prices(now["bettime"], c["bettime"], p26["flag"][0])}
            o["reported, not judged"] = rep
        out[pc] = o
    res["tuning 2016-18"] = tun
    res["result"] = out
    sc = now["gameday"]
    k = sc["played"].astype(bool) & (sc["active"] == 1) & sc["group"].isin(GROUPS)
    res["accounting"]["QB/RB/WR/TE who played, by season (game-day)"] = {str(s): int(n) for s, n in sc[k].groupby("season").size().items()}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({pc: {a: b for a, b in o.items() if a != "reported, not judged"} for pc, o in out.items()}, default=str)[:5000], flush=True)


if __name__ == "__main__":
    main()
