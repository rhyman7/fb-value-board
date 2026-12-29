"""Pre-set test: a position term in the NFL receiving touchdown projection (Dec 28, 2026; tracker W17).

    PFF_DATA_DIR=<pff-data clone> python experiments/pos_rec_td_share_test.py

Rule written and saved before any scoring run: Project doc claude/plan-position-rec-td-share-test-2026-12-28.md
(approved by Ryan Dec 28, 2026). Lead: the W6 diagnosis (claude/w6-td-chances-vs-books-results-2026-12-28.md)
found running backs' receiving touchdowns projected about 40% high and wide receivers' about 11% low in
2019-22, 2023-25 and 2026. players.raw_projection splits a team's passing touchdowns by projected targets
x rz_tgt_rate with no position term, and the last step (walk_forward) is one fit on every position.

Versions (only rec_td_proj changes):
  A  position weight in the share: targets x rz_tgt_rate x w[position] before the team split.
     w = the position's receiving TDs per unit of (targets x rz_tgt_rate) / the same for RB+WR+TE together,
     active players' played games 2014-18 only; other positions 1. Last step unchanged.
  B  last step by position: the rec_td last step fitted on RB, on WR and on TE separately (same earlier
     seasons as now); other positions, or a group with under 200 rows of history, keep the all-positions fit.
  C  both.
It cannot split into pieces (one team pool): each version is judged whole.

Measures (10), WR/TE/RB who were active and played:
  1-2  anytime-TD Brier (1 - exp(-(rec + rush TD projection))), current-model chance 5%+, game-day and
       bet-time, tuning 2014-18
  3-4  receiving-TD RMSE, 1+ projected reception, game-day and bet-time, tuning
  5-8  the same four on the holdout 2019-25
  9    Brier on player-games with a DraftKings/FanDuel anytime-TD price, 2023-25, close, game-day projections
  10   the same at the pricing snapshot with bet-time projections
  The books' Brier (implied chance ^ 1.125, the board's rule) beside 9 and 10; Murphy decomposition beside
  every Brier, descriptive only.
Rule: a version is chosen on tuning alone (better than the current model on all four tuning measures; if
  more than one, the lowest game-day tuning anytime-TD Brier). None better on all four: the holdout and the
  prices are not read. Kept only if better on all 10 and each holdout and price gain >= 1 paired SE
  (clustered by game). Mixed, flat or under 1 SE: a trade-off for Ryan; it does not go live.
Seen seasons: 2019-25 and the 2023-25 prices produced the idea (W6) and are labelled seen; a pass is a
  provisional keep only (January reads direction on 2026 Week 17 and the playoffs; 2027 confirms). 2026 is
  reported, not judged.

Writes experiments/out/pos_rec_td_share_test.json (scores and counts only; no PFF rows).
"""
from __future__ import annotations

import json
import math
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

from nflmodel import config as C, odds as O, players as PL, propbackfill as B, propmarket as PM  # noqa: E402
from nflmodel.scoring import murphy_pair  # noqa: E402

OUT = HERE / "out" / "pos_rec_td_share_test.json"
TABLES = C.RAW / "air_yards_wopr_tables.pkl"     # the board's player tables (air_yards_wopr_test.tables())
TUNE, HOLD, IDEA = (2014, 2018), (2019, 2025), (2026, 2026)
PRICE_SEASONS = (2023, 2024, 2025)
VERSIONS = {"A": (True, False), "B": (False, True), "C": (True, True)}      # (share weight, last step by position)
POS = ("RB", "WR", "TE")
K_FAIR = math.log(0.5) / math.log(0.54)          # the board's one-sided rule: implied ^ 1.125
MODE = {"w": None}

_RAW = PL.raw_projection


def raw_projection(p, att_model, car_model):
    p = _RAW(p, att_model, car_model)
    w = MODE["w"]
    if w is None:
        return p
    key = [p["game_id"], p["team"]]
    team_ptd = (p["imp_pts"].clip(3, 45) / 7.6) * p["ptd_share"]
    rz = p["targets_p"] * p["rz_tgt_rate"] * p["group"].map(w).fillna(1.0)
    p["rec_td_p"] = (team_ptd * rz / rz.groupby(key).transform("sum").replace(0, np.nan)).fillna(0.0)
    return p


PL.raw_projection = raw_projection


def weights(t: pd.DataFrame) -> dict:
    """Version A's three numbers, from active players' played games in 2014-18 only."""
    x = t[t["season"].between(*TUNE) & t["played"].astype(bool) & (t["active"] == 1) & t["group"].isin(POS)]
    unit = x["targets"].fillna(0) * x["rz_tgt_rate"].fillna(0)
    rate = x["rec_td"].fillna(0).groupby(x["group"]).sum() / unit.groupby(x["group"]).sum()
    allr = x["rec_td"].fillna(0).sum() / unit.sum()
    return {g: float(rate[g] / allr) for g in POS}


def walk_forward(table: pd.DataFrame, by_pos: bool, first_test: int = C.FIRST_TEST_SEASON) -> pd.DataFrame:
    """players.walk_forward, line for line, with one addition: with by_pos the rec_td last step is refitted
    on each of RB, WR and TE (200+ rows of history) and replaces the all-positions number for that group.
    by_pos False must reproduce players.walk_forward exactly (checked in main)."""
    out = []
    seasons = sorted(table["season"].unique())
    tg = table.drop_duplicates(["game_id", "team"])
    for s in seasons:
        if s < first_test:
            continue
        tr_t = tg[(tg["season"] < s) & tg["played"].astype(bool) & tg["team_att"].notna()]
        tr_t = tr_t[tr_t["season"] >= s - 8]
        att = PL.Lin(5.0).fit(tr_t.reindex(columns=PL.ATT_FEATS).fillna(0), tr_t["team_att"].to_numpy(float))
        car = PL.Lin(5.0).fit(tr_t.reindex(columns=PL.CAR_FEATS).fillna(0), tr_t["team_car"].to_numpy(float))
        start = PL.history_from("", s, first_test)
        hist = PL.raw_projection(table[(table["season"] < s) & (table["season"] >= start)], att, car)
        hist = hist[hist["played"].astype(bool) & (hist["active"] == 1)]
        own = {}
        for stat in PL.OWN_HISTORY:
            st0 = PL.history_from(stat, s, first_test)
            if st0 != start:
                if st0 not in own:
                    h0 = PL.raw_projection(table[(table["season"] < s) & (table["season"] >= st0)], att, car)
                    own[st0] = h0[h0["played"].astype(bool) & (h0["active"] == 1)]
        cur = PL.raw_projection(table[table["season"] == s], att, car)
        qb_fit = hist[(hist["att_share"] > 0.5) & (hist["started"] == 1)]
        qb_cur = ((cur["group"] == "QB") & (cur["att_share"] > 0.5)).to_numpy()
        for stat in PL.STATS:
            h = qb_fit if stat in PL.PASS_STATS else hist
            st0 = PL.history_from(stat, s, first_test)
            if st0 in own:
                h = own[st0]
                h = h[(h["att_share"] > 0.5) & (h["started"] == 1)] if stat in PL.PASS_STATS else h
            m = PL.Lin(1.0).fit(PL.calib_X(h, stat), h[stat].to_numpy(float))
            X = PL.calib_X(cur, stat)
            none = (X[:, 0] == 0) & (X[:, 1] == 0)
            cur[stat + "_proj"] = np.where(none, 0.0, np.clip(m.predict(X), 0, None))
            if stat == "rec_td" and by_pos:
                for g in POS:
                    hg = h[h["group"] == g]
                    cg = (cur["group"] == g).to_numpy()
                    if len(hg) >= 200 and cg.any():
                        mg = PL.Lin(1.0).fit(PL.calib_X(hg, stat), hg[stat].to_numpy(float))
                        cur.loc[cur.index[cg], stat + "_proj"] = np.where(none[cg], 0.0, np.clip(mg.predict(X[cg]), 0, None))
            if stat in PL.QB_RUSH and "car_share_qbst" in cur and qb_cur.any() and len(qb_fit) >= 200:
                mq = PL.Lin(1.0).fit(PL.calib_X(qb_fit, stat, per_start=True), qb_fit[stat].to_numpy(float))
                Xq = PL.calib_X(cur, stat, per_start=True)
                cur.loc[cur.index[qb_cur], stat + "_proj"] = np.clip(mq.predict(Xq[qb_cur]), 0, None)
        out.append(cur)
    return pd.concat(out, ignore_index=True)


def project(table, w, by_pos):
    MODE["w"] = w
    try:
        return walk_forward(table, by_pos).reset_index(drop=True)
    finally:
        MODE["w"] = None


def _cmp(e0, e1, gid, root=False):
    d = e1 - e0
    cl = pd.Series(d).groupby(gid).sum()
    n = len(d)
    if n == 0:
        return {"n": 0}
    if root:
        r0, r1 = float(np.sqrt(e0.mean())), float(np.sqrt(e1.mean()))
        return {"n": n, "now": round(r0, 5), "candidate": round(r1, 5), "diff": round(r1 - r0, 6),
                "se": round(float(cl.std(ddof=1) * np.sqrt(len(cl)) / n / (2 * r0)), 6)}
    return {"n": n, "now": round(float(e0.mean()), 5), "candidate": round(float(e1.mean()), 5), "diff": round(float(d.mean()), 6),
            "se": round(float(cl.std(ddof=1) * np.sqrt(len(cl)) / n), 6)}


def chance(x):
    return 1 - np.exp(-(x["rec_td_proj"].fillna(0) + x["rush_td_proj"].fillna(0)).clip(lower=0).to_numpy(float))


def _hit(x):
    return ((x["rec_td"].fillna(0) + x["rush_td"].fillna(0)) > 0).to_numpy(float)


def measures(base, cand, per) -> dict:
    ok = (base["played"].astype(bool) & (base["active"] == 1) & base["season"].between(*per) & base["group"].isin(POS)).to_numpy()
    gid, hit = base["game_id"].to_numpy(), _hit(base)
    c0, c1 = chance(base), chance(cand)
    k = ok & (c0 >= 0.05)
    out = {"anytime Brier": _cmp((c0[k] - hit[k]) ** 2, (c1[k] - hit[k]) ** 2, gid[k])}
    if k.sum():
        out["anytime Brier"]["murphy"] = murphy_pair(c0[k], c1[k], hit[k])
    k = ok & (base["receptions_proj"] >= 1).to_numpy()
    y = base["rec_td"].fillna(0).to_numpy(float)[k]
    out["rec_td RMSE"] = _cmp((base["rec_td_proj"].to_numpy(float)[k] - y) ** 2, (cand["rec_td_proj"].to_numpy(float)[k] - y) ** 2, gid[k], root=True)
    return out


def ratio(x, per) -> dict:
    """Projected / actual receiving touchdowns by position, active players who played."""
    k = x["played"].astype(bool) & (x["active"] == 1) & x["season"].between(*per)
    return {g: round(float(x.loc[k & (x["group"] == g), "rec_td_proj"].sum() / max(x.loc[k & (x["group"] == g), "rec_td"].fillna(0).sum(), 1)), 3) for g in POS}


def price_rows(base, kind, seasons=PRICE_SEASONS) -> tuple[pd.DataFrame, dict]:
    """DK/FD anytime-TD prices matched to the projections, with the counts at each step."""
    got, acc = [], {}
    for season in seasons:
        s = B.load(season, kind)
        s = s[(s["market"] == "player_anytime_td") & s["side"].str.lower().isin(["yes", "over"]) & s["book"].isin(["draftkings", "fanduel"])].copy()
        if not len(s):
            acc[str(season)] = {"priced player-games": 0}
            continue
        s["nname"] = s["player"].map(PM.norm_name)
        s["fair"] = (1 / O.american_to_decimal(s["price"])) ** K_FAIR
        s = s.groupby(["game_id", "nname"], as_index=False)["fair"].mean()
        info = pd.read_csv(C.CACHE / f"player_info_{season}.csv", dtype={"player_id": str})
        b = base[base["season"] == season][["game_id", "player_id", "played", "active", "group"]].copy()
        b["row"] = b.index
        b["player_id"] = b["player_id"].astype(str)
        b = b.merge(info[["player_id", "name"]], on="player_id", how="left")
        b["nname"] = b["name"].map(PM.norm_name)
        dup = b.duplicated(["game_id", "nname"], keep=False)
        x = s.merge(b[~dup], on=["game_id", "nname"], how="left")
        twin = s.merge(b[dup].drop_duplicates(["game_id", "nname"])[["game_id", "nname"]], on=["game_id", "nname"], how="inner")
        matched = x["row"].notna()
        played = matched & x["played"].fillna(False).astype(bool) & (x["active"] == 1)
        skill = played & x["group"].isin(POS)
        un = x[~matched]
        acc[str(season)] = {"priced player-games": int(len(s)), "matched to a projection": int(matched.sum()),
                            "two players with one name in a game": int(len(twin)),
                            "no projection row (name not matched or not an offensive skill player)": int((~matched).sum() - len(twin)),
                            "matched but did not play": int((matched & ~played).sum()), "played, quarterbacks (not scored)": int((played & ~skill).sum()),
                            "scored (WR/TE/RB who played)": int(skill.sum()), "share matched": round(float(matched.mean()), 4),
                            "books' chance, matched / unmatched": [round(float(x.loc[matched, "fair"].mean()), 4), round(float(un["fair"].mean()), 4) if len(un) else None]}
        got.append(x[skill].assign(row=lambda d: d["row"].astype(int)))
    return (pd.concat(got, ignore_index=True) if got else pd.DataFrame(columns=["row", "fair", "game_id"])), acc


def td_prices(base, cand, px) -> dict:
    b0, b1 = base.loc[px["row"]], cand.loc[px["row"]]
    hit, c0, c1 = _hit(b0), chance(b0), chance(b1)
    r = _cmp((c0 - hit) ** 2, (c1 - hit) ** 2, px["game_id"].to_numpy())
    fair = px["fair"].to_numpy(float)
    r["books"] = round(float(((fair - hit) ** 2).mean()), 5)
    r["scored"] = round(float(hit.mean()), 4)
    r["murphy"] = murphy_pair(c0, c1, hit)
    return r


def roles(base, cand, px) -> dict:
    """Reported: model against scored against books by position and role (ranked by projected work, current model)."""
    b0, b1 = base.loc[px["row"]].copy(), cand.loc[px["row"]]
    work = np.where(base["group"] == "RB", base["carries_proj"].fillna(0) + 0.5 * base["targets_proj"].fillna(0), base["targets_proj"].fillna(0))
    rank = pd.Series(work, index=base.index).groupby([base["game_id"], base["team"], base["group"]]).rank(ascending=False, method="first")
    r = rank.loc[px["row"]].to_numpy()
    role = b0["group"].to_numpy() + np.where(r <= 1, "1", np.where(r <= 2, "2", np.where(r <= 3, "3", "4+")))
    d = pd.DataFrame({"role": role, "group": b0["group"].to_numpy(), "hit": _hit(b0), "now": chance(b0), "cand": chance(b1), "books": px["fair"].to_numpy(float)})
    out = {}
    for name, key in (("position", "group"), ("role", "role")):
        t = d.groupby(key).agg(n=("hit", "size"), scored=("hit", "mean"), now=("now", "mean"), candidate=("cand", "mean"), books=("books", "mean"))
        out[name] = {k: {c: (int(v[c]) if c == "n" else round(float(v[c]), 4)) for c in t.columns} for k, v in t.iterrows()}
    return out


def likeliest(base, cand, per) -> dict:
    done = set(base.loc[base["played"].astype(bool), "game_id"])
    b = base[base["season"].between(*per) & base["group"].isin(["WR", "TE", "RB", "QB"]) & base["game_id"].isin(done)]
    hit = pd.Series(_hit(b), index=b.index).where((b["active"] == 1), 0.0)
    out = {}
    for name, t in (("now", base), ("candidate", cand)):
        c = pd.Series(chance(t.loc[b.index]), index=b.index)
        top = c.groupby([b["season"], b["week"]]).rank(ascending=False, method="first") <= 15
        out[name] = {"picks": int(top.sum()), "scored": int(hit[top].sum()), "rate": round(float(hit[top].mean()), 4), "expected": round(float(c[top].mean()), 4)}
    return out


def upcoming(base, cand) -> list:
    """Reported: the ten largest moves in anytime chance on games not yet played (bet-time). Names from the public player file."""
    info = pd.read_csv(C.CACHE / "player_info_2026.csv", dtype={"player_id": str}).drop_duplicates("player_id").set_index("player_id")["name"]
    k = ~base["played"].astype(bool) & base["group"].isin(POS)
    if not k.any():
        return []
    d = pd.DataFrame({"player": base.loc[k, "player_id"].astype(str).map(info), "team": base.loc[k, "team"], "pos": base.loc[k, "group"],
                      "now": chance(base[k]), "candidate": chance(cand[k])})
    d["move"] = d["candidate"] - d["now"]
    d = d.reindex(d["move"].abs().sort_values(ascending=False).index).head(10)
    return [{c: (round(float(v), 3) if c in ("now", "candidate", "move") else v) for c, v in r.items()} for r in d.to_dict("records")]


def main():
    T = pickle.load(open(TABLES, "rb"))
    res = {"accounting": {}}
    for k in ("gameday", "bettime"):
        T[k] = T[k].assign(player_id=T[k]["player_id"].astype(str))
    g = T["gameday"]
    w = weights(g)
    res["version A weights (2014-18)"] = {k: round(v, 4) for k, v in w.items()}
    res["accounting"]["player-games in the tables by season (game-day)"] = {str(s): int(n) for s, n in g.groupby("season").size().items()}
    now = {k: project(T[k], None, False) for k in ("gameday", "bettime")}
    for k in ("gameday", "bettime"):       # the copy of walk_forward reproduces the board's own
        ref = PL.walk_forward(T[k], first_test=C.FIRST_TEST_SEASON).reset_index(drop=True)
        for st in PL.STATS:
            assert np.array_equal(ref[st + "_proj"].to_numpy(float), now[k][st + "_proj"].to_numpy(float), equal_nan=True), st
        res["accounting"][f"game-day to bet-time rows, {k}"] = int(len(now[k]))
    assert (now["gameday"][["game_id", "player_id"]].to_numpy() == now["bettime"][["game_id", "player_id"]].to_numpy()).all()
    print("current done; weights", res["version A weights (2014-18)"], flush=True)
    cands, tun, idea = {}, {}, {}
    for v, (share, by_pos) in VERSIONS.items():
        cands[v] = {k: project(T[k], w if share else None, by_pos) for k in ("gameday", "bettime")}
        for k in ("gameday", "bettime"):
            assert (now[k][["game_id", "player_id"]].to_numpy() == cands[v][k][["game_id", "player_id"]].to_numpy()).all()
            for st in PL.STATS:          # nothing but receiving touchdowns moves
                if st != "rec_td":
                    assert np.array_equal(now[k][st + "_proj"].to_numpy(float), cands[v][k][st + "_proj"].to_numpy(float), equal_nan=True), st
        tun[v] = {f"{m} {k}": r for k in ("gameday", "bettime") for m, r in measures(now[k], cands[v][k], TUNE).items()}
        tun[v]["projected / actual receiving TDs, game-day"] = {"now": ratio(now["gameday"], TUNE), "candidate": ratio(cands[v]["gameday"], TUNE)}
        print(v, json.dumps({m: (r["diff"], r["se"]) for m, r in tun[v].items() if "diff" in r}), flush=True)
    res["tuning 2014-18"] = tun
    judged = lambda d: [r for r in d.values() if "diff" in r]
    ok = [v for v in VERSIONS if all(m["diff"] < 0 for m in judged(tun[v]))]
    out = {"better on every tuning measure": ok}
    if not ok:
        out["verdict"] = "No version better on every tuning measure: the holdout, the prices and 2026 were not read. Not kept."
    else:
        pick = min(ok, key=lambda v: tun[v]["anytime Brier gameday"]["candidate"])
        c = cands[pick]
        out["chosen"] = pick
        out["holdout 2019-25 (seen)"] = {f"{m} {k}": r for k in ("gameday", "bettime") for m, r in measures(now[k], c[k], HOLD).items()}
        px = {"close": price_rows(now["gameday"], "close"), "flag": price_rows(now["bettime"], "flag")}
        res["accounting"]["prices, closing"] = px["close"][1]
        res["accounting"]["prices, pricing snapshot"] = px["flag"][1]
        out["prices 2023-25 (seen)"] = {"closing, game-day": td_prices(now["gameday"], c["gameday"], px["close"][0]),
                                        "pricing snapshot, bet-time": td_prices(now["bettime"], c["bettime"], px["flag"][0])}
        ms = judged(tun[pick]) + list(out["holdout 2019-25 (seen)"].values()) + list(out["prices 2023-25 (seen)"].values())
        better = [m["diff"] < 0 for m in ms]
        se_ok = all(-m["diff"] >= m["se"] for m in list(out["holdout 2019-25 (seen)"].values()) + list(out["prices 2023-25 (seen)"].values()))
        out["better on"] = f"{sum(better)} of {len(better)}"
        out["kept"] = bool(all(better) and se_ok)
        out["verdict"] = ("Kept (provisional; the holdout and prices were seen)." if out["kept"] else
                          "Better on every measure but a holdout or price gain is under 1 SE: a trade-off for Ryan." if all(better)
                          else "Mixed: a trade-off for Ryan, not kept by the rule.")
        rep = {"projected / actual receiving TDs, holdout, game-day": {"now": ratio(now["gameday"], HOLD), "candidate": ratio(c["gameday"], HOLD)},
               "by position and role, 2023-25 close": roles(now["gameday"], c["gameday"], px["close"][0]),
               "2026 (not judged)": {f"{m} {k}": r for k in ("gameday", "bettime") for m, r in measures(now[k], c[k], IDEA).items()},
               "likeliest list": {"2019-25": likeliest(now["bettime"], c["bettime"], HOLD), "2026": likeliest(now["bettime"], c["bettime"], IDEA)},
               "upcoming games, ten largest moves (bet-time)": upcoming(now["bettime"], c["bettime"])}
        p26 = {"close": price_rows(now["gameday"], "close", (2026,)), "flag": price_rows(now["bettime"], "flag", (2026,))}
        res["accounting"]["prices 2026, closing"] = p26["close"][1]
        res["accounting"]["prices 2026, pricing snapshot"] = p26["flag"][1]
        if len(p26["close"][0]):
            rep["2026 prices (not judged)"] = {"closing, game-day": td_prices(now["gameday"], c["gameday"], p26["close"][0]),
                                               "pricing snapshot, bet-time": td_prices(now["bettime"], c["bettime"], p26["flag"][0])}
        out["reported, not judged"] = rep
    res["result"] = out
    sc = now["gameday"]
    k = sc["played"].astype(bool) & (sc["active"] == 1) & sc["group"].isin(POS)
    res["accounting"]["WR/TE/RB who played, by season (game-day)"] = {str(s): int(n) for s, n in sc[k].groupby("season").size().items()}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(out, default=str)[:6000], flush=True)


if __name__ == "__main__":
    main()
