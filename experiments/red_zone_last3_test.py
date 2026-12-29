"""Pre-set test of Dec 28, 2026: recent red zone usage in the NFL touchdown shares.

    PFF_DATA_DIR=<pff-data clone> python experiments/red_zone_last3_test.py

Rule written before running (Project doc claude/plan-red-zone-last3-test-2026-12-28.md).
Today (players.raw_projection) a team's receiving touchdowns are shared by projected targets x
rz_tgt_rate and its rushing touchdowns by projected carries x (0.5 x rz_car_rate + gl_car_rate).
The rates are (red-zone targets + 0.1) / (targets + 1), (red-zone carries + 0.1) / (carries + 1)
and (inside-the-5 carries + 0.05) / (carries + 1) on decayed sums over the games a player was
active and played: half-life 6 games, last season x 0.6, two seasons back at most.

Versions (only the rec_td and rush_td projections change; the rates other stats read are untouched):
  A  last 3 games: the same rates and priors on flat sums over his last 3 games played, this season
     and last season only, no discount
  B  half and half: each rate is the average of the current rate and A's
  C  half-life 3: the current rule with a half-life of 3 games for these rates
Pieces, each judged on its own (listed in the plan):
  rec   rz_tgt_rate replaced, rushing touchdowns unchanged
  rush  rz_car_rate and gl_car_rate replaced, receiving touchdowns unchanged
Seasons: tuning 2014-18, holdout 2019-25. 2026 produced the idea: reported, never judged.
Measures, 10 per piece:
  anytime-TD Brier (1 - exp(-(rec + rush TD projection))), WR/TE/RB who played with a current-model
    chance of 5%+: game-day and bet-time, tuning and holdout (4)
  the piece's TD RMSE: receiving TDs, WR/TE/RB with 1+ projected reception; or rushing TDs, RB/QB
    with 3+ projected carries: game-day and bet-time, tuning and holdout (4)
  props check: the same Brier on player-games with a DraftKings/FanDuel anytime-TD price in 2023-25,
    closing prices with game-day projections and the pricing snapshot with bet-time (2); the books'
    own Brier beside it (one-sided price less ONE_SIDED_MARGIN)
Rule: for each piece the version is chosen on tuning alone (better than the current model on all 4
  tuning measures, then the lowest game-day tuning anytime-TD Brier). No version better on every
  tuning measure: the holdout and the prices are not read for that piece. Kept only if better on
  all 10 and each holdout and price gain >= 1 paired SE (clustered by game). Mixed, flat or under
  1 SE: a trade-off for Ryan. Nothing is fitted on the holdout; the versions have no fitted constants.
Reported, not judged: Murphy decomposition beside every Brier; 2026; the weekly top-15 Likeliest TD
  Scorers list from bet-time projections with a chosen version.
The 2019-25 holdout has been read by well over a hundred tests: a pass is weak evidence until the
2027 recheck.

Writes experiments/out/red_zone_last3_test.json (scores and counts only).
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

from nflmodel import config as C, odds as O, players as PL, propbackfill as B, propmarket as PM  # noqa: E402
from nflmodel.scoring import murphy_pair  # noqa: E402

OUT = HERE / "out" / "red_zone_last3_test.json"
TABLES = C.RAW / "air_yards_wopr_tables.pkl"     # the board's player tables (air_yards_wopr_test.tables())
TUNE, HOLD, IDEA = (2014, 2018), (2019, 2025), (2026, 2026)
PRICE_SEASONS = (2023, 2024, 2025)
VERSIONS, PIECES = ("A", "B", "C"), ("rec", "rush")
COUNTS = ["rz_targets", "targets", "rz_carries", "gl_carries", "carries"]
MODE = {"v": None, "piece": None}


def last3(a: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Flat sums over each player's last 3 used games before each row (this season and last only).
    `a` is sorted by player and t; unused games carry NaN in cols and are skipped."""
    vals = a[cols].to_numpy(float)
    used = ~np.isnan(vals[:, 0])
    vals = np.where(np.isnan(vals), 0.0, vals)
    sums = np.zeros_like(vals)
    season = a["season"].to_numpy()
    ent = a["player_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, ent[1:] != ent[:-1]])
    ends = np.r_[starts[1:], len(a)]
    for s0, e0 in zip(starts, ends):
        n = e0 - s0
        if n < 2:
            continue
        u = used[s0:e0].astype(int)
        c = np.cumsum(u)                                  # used games up to and including each row
        before = c - u                                    # used games strictly before each row
        idx = np.arange(n)
        earlier = idx[:, None] > idx[None, :]
        recent = (before[:, None] - c[None, :]) < 3       # among the last 3 used games before the row
        sd = season[s0:e0][:, None] - season[s0:e0][None, :]
        W = (earlier & recent & (u[None, :] == 1) & (sd <= 1)).astype(float)
        sums[s0:e0] = W @ vals[s0:e0]
    return pd.DataFrame({c + "_l3": sums[:, k] for k, c in enumerate(cols)}, index=a.index)


def rates(rz_t, tg, rz_c, gl_c, car) -> dict:
    return {"rz_tgt_rate": (rz_t + 0.1) / (tg + 1), "rz_car_rate": (rz_c + 0.1) / (car + 1), "gl_car_rate": (gl_c + 0.05) / (car + 1)}


def features(t: pd.DataFrame) -> pd.DataFrame:
    """Candidate rates per player-game for versions A, B and C, plus a check of the current ones."""
    a = t[["game_id", "player_id", "season", "week", "t", "played", "active"] + COUNTS + ["rz_tgt_rate", "rz_car_rate", "gl_car_rate"]].copy()
    use = (a["active"] == 1) & a["played"].astype(bool)
    for c in COUNTS:
        a[c] = a[c].where(use)
    a = a.sort_values(["player_id", "t"]).reset_index(drop=True)
    cur = PL.asof(a, "player_id", COUNTS, None, PL.PLAYER_HL)       # same sort, so rows line up
    s = lambda f, c: f[c + "_sum"].to_numpy(float)
    chk = rates(s(cur, "rz_targets"), s(cur, "targets"), s(cur, "rz_carries"), s(cur, "gl_carries"), s(cur, "carries"))
    for k, v in chk.items():        # the board's own rates, rebuilt: the candidate differs only in the window
        assert np.allclose(v, a[k].to_numpy(float), atol=1e-9, equal_nan=True), k
    l3 = last3(a, COUNTS)
    A = rates(*(l3[c + "_l3"].to_numpy(float) for c in COUNTS))
    h3 = PL.asof(a, "player_id", COUNTS, None, 3.0)
    Cc = rates(s(h3, "rz_targets"), s(h3, "targets"), s(h3, "rz_carries"), s(h3, "gl_carries"), s(h3, "carries"))
    out = a[["game_id", "player_id"]].copy()
    for k in chk:
        out[k + "_A"] = A[k]
        out[k + "_B"] = 0.5 * a[k].to_numpy(float) + 0.5 * A[k]
        out[k + "_C"] = Cc[k]
    return out


_RAW = PL.raw_projection


def raw_projection(p, att_model, car_model):
    p = _RAW(p, att_model, car_model)
    v, piece = MODE["v"], MODE["piece"]
    if v is None:
        return p
    key = [p["game_id"], p["team"]]
    team_td = p["imp_pts"].clip(3, 45) / 7.6
    team_ptd, team_rtd = team_td * p["ptd_share"], team_td * (1 - p["ptd_share"])
    if piece == "rec":
        w = p["targets_p"] * p[f"rz_tgt_rate_{v}"]
        p["rec_td_p"] = (team_ptd * w / w.groupby(key).transform("sum").replace(0, np.nan)).fillna(0.0)
    else:
        w = p["carries_p"] * (0.5 * p[f"rz_car_rate_{v}"] + 0.5 * p[f"gl_car_rate_{v}"] * 2)
        p["rush_td_p"] = (team_rtd * w / w.groupby(key).transform("sum").replace(0, np.nan)).fillna(0.0)
    return p


PL.raw_projection = raw_projection


def project(table, v, piece):
    MODE["v"], MODE["piece"] = v, piece
    try:
        return PL.walk_forward(table, first_test=C.FIRST_TEST_SEASON).reset_index(drop=True)
    finally:
        MODE["v"], MODE["piece"] = None, None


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


def measures(base, cand, per, piece) -> dict:
    ok = (base["played"].astype(bool) & (base["active"] == 1) & base["season"].between(*per)).to_numpy()
    gid = base["game_id"].to_numpy()
    hit = ((base["rec_td"].fillna(0) + base["rush_td"].fillna(0)) > 0).to_numpy(float)
    c0, c1 = chance(base), chance(cand)
    k = ok & base["group"].isin(["WR", "TE", "RB"]).to_numpy() & (c0 >= 0.05)
    out = {"anytime Brier": _cmp((c0[k] - hit[k]) ** 2, (c1[k] - hit[k]) ** 2, gid[k])}
    if k.sum():
        out["anytime Brier"]["murphy"] = murphy_pair(c0[k], c1[k], hit[k])
    st, filt = (("rec_td", base["group"].isin(["WR", "TE", "RB"]) & (base["receptions_proj"] >= 1)) if piece == "rec"
                else ("rush_td", base["group"].isin(["RB", "QB"]) & (base["carries_proj"] >= 3)))
    k = ok & filt.to_numpy()
    y = base[st].fillna(0).to_numpy(float)[k]
    out[st + " RMSE"] = _cmp((base[st + "_proj"].to_numpy(float)[k] - y) ** 2, (cand[st + "_proj"].to_numpy(float)[k] - y) ** 2, gid[k], root=True)
    return out


def price_rows(base, kind) -> tuple[pd.DataFrame, dict]:
    """DK/FD anytime-TD prices matched to the projections, with the counts at each step."""
    got, acc = [], {}
    for season in PRICE_SEASONS:
        s = B.load(season, kind)
        s = s[(s["market"] == "player_anytime_td") & s["side"].str.lower().isin(["yes", "over"]) & s["book"].isin(["draftkings", "fanduel"])].copy()
        s["nname"] = s["player"].map(PM.norm_name)
        s["imp"] = 1 / O.american_to_decimal(s["price"])
        s = s.groupby(["game_id", "nname"], as_index=False)["imp"].mean()
        info = pd.read_csv(C.CACHE / f"player_info_{season}.csv", dtype={"player_id": str})
        b = base[base["season"] == season][["game_id", "player_id", "played", "active"]].copy()
        b["row"] = b.index
        b["player_id"] = b["player_id"].astype(str)
        b = b.merge(info[["player_id", "name"]], on="player_id", how="left")
        b["nname"] = b["name"].map(PM.norm_name)
        dup = b.duplicated(["game_id", "nname"], keep=False)
        x = s.merge(b[~dup], on=["game_id", "nname"], how="left")
        twin = s.merge(b[dup].drop_duplicates(["game_id", "nname"])[["game_id", "nname"]], on=["game_id", "nname"], how="inner")
        matched = x["row"].notna()
        played = matched & x["played"].fillna(False).astype(bool)
        acc[str(season)] = {"priced player-games": int(len(s)), "matched to a projection": int(matched.sum()),
                            "two players with one name in a game": int(len(twin)),
                            "no projection row (name not matched or not on a roster)": int((~matched).sum() - len(twin)),
                            "matched but did not play": int((matched & ~played).sum()), "scored": int(played.sum()),
                            "share scored": round(float(played.mean()), 4) if len(s) else None}
        got.append(x[played].assign(row=lambda d: d["row"].astype(int)))
    return pd.concat(got, ignore_index=True), acc


def td_prices(base, cand, px) -> dict:
    b0, b1 = base.loc[px["row"]], cand.loc[px["row"]]
    hit = ((b0["rec_td"].fillna(0) + b0["rush_td"].fillna(0)) > 0).to_numpy(float)
    c0, c1 = chance(b0), chance(b1)
    r = _cmp((c0 - hit) ** 2, (c1 - hit) ** 2, px["game_id"].to_numpy())
    fair = (px["imp"] / (1 + PM.ONE_SIDED_MARGIN)).to_numpy()
    r["books"] = round(float(((fair - hit) ** 2).mean()), 5)
    r["scored"] = round(float(hit.mean()), 4)
    r["murphy"] = murphy_pair(c0, c1, hit)
    return r


def likeliest(base, cands, per) -> dict:
    done = set(base.loc[base["played"].astype(bool), "game_id"])        # games that have been played
    b = base[base["season"].between(*per) & base["group"].isin(["WR", "TE", "RB", "QB"]) & base["game_id"].isin(done)]
    hit = ((b["rec_td"].fillna(0) + b["rush_td"].fillna(0)) > 0).astype(float)
    hit = hit.where(b["played"].astype(bool), 0.0)
    out = {}
    for name, t in [("now", base)] + list(cands.items()):
        c = pd.Series(chance(t.loc[b.index]), index=b.index)
        top = c.groupby([b["season"], b["week"]]).rank(ascending=False, method="first") <= 15
        out[name] = {"picks": int(top.sum()), "scored": int(hit[top].sum()), "rate": round(float(hit[top].mean()), 4),
                     "expected": round(float(c[top].mean()), 4)}
    return out


def main():
    T = pickle.load(open(TABLES, "rb"))
    res = {"accounting": {}}
    for k in ("gameday", "bettime"):
        T[k] = T[k].assign(player_id=T[k]["player_id"].astype(str))
        f = features(T[k])
        n0 = len(T[k])
        T[k] = T[k].merge(f, on=["game_id", "player_id"], how="left", validate="one_to_one")
        cols = [c for c in f.columns if c not in ("game_id", "player_id")]
        res["accounting"][f"table rows, {k}"] = {"rows": n0, "after the join": len(T[k]), "with a candidate rate": int(T[k][cols].notna().all(axis=1).sum())}
    g = T["gameday"]
    res["accounting"]["player-games in the tables by season (game-day)"] = {str(s): int(n) for s, n in g.groupby("season").size().items()}
    now = {k: project(T[k], None, None) for k in ("gameday", "bettime")}
    print("current done", flush=True)
    cands, tun, idea = {}, {}, {}
    for piece in PIECES:
        for v in VERSIONS:
            name = f"{v} {piece}"
            cands[name] = {k: project(T[k], v, piece) for k in ("gameday", "bettime")}
            for k in ("gameday", "bettime"):
                assert (now[k][["game_id", "player_id"]].to_numpy() == cands[name][k][["game_id", "player_id"]].to_numpy()).all()
                other = "rush_td_proj" if piece == "rec" else "rec_td_proj"      # the other piece is untouched
                assert np.allclose(now[k][other].fillna(0), cands[name][k][other].fillna(0))
                for st in ("rec_yds_proj", "rush_yds_proj", "receptions_proj", "carries_proj"):
                    assert np.allclose(now[k][st].fillna(0), cands[name][k][st].fillna(0)), st
            tun[name] = {f"{m} {k}": r for k in ("gameday", "bettime") for m, r in measures(now[k], cands[name][k], TUNE, piece).items()}
            idea[name] = {f"{m} {k}": r for k in ("gameday", "bettime") for m, r in measures(now[k], cands[name][k], IDEA, piece).items()}
            print(name, json.dumps({m: (r["diff"], r["se"]) for m, r in tun[name].items()}), flush=True)
    res["tuning 2014-18"] = tun
    res["reported, 2026 (not judged)"] = idea
    res["pieces"] = {}
    px = None
    for piece in PIECES:
        names = [f"{v} {piece}" for v in VERSIONS]
        ok = [n for n in names if all(m["diff"] < 0 for m in tun[n].values())]
        out = {"better on every tuning measure": ok}
        if not ok:
            out["verdict"] = "No version better on every tuning measure: the holdout and the prices were not read. Not kept."
        else:
            pick = min(ok, key=lambda n: tun[n]["anytime Brier gameday"]["candidate"])
            c = cands[pick]
            out["chosen"] = pick
            out["holdout 2019-25"] = {f"{m} {k}": r for k in ("gameday", "bettime") for m, r in measures(now[k], c[k], HOLD, piece).items()}
            if px is None:
                px = {"close": price_rows(now["gameday"], "close"), "flag": price_rows(now["bettime"], "flag")}
                res["accounting"]["prices, closing"] = px["close"][1]
                res["accounting"]["prices, pricing snapshot"] = px["flag"][1]
            out["prices 2023-25"] = {"closing, game-day": td_prices(now["gameday"], c["gameday"], px["close"][0]),
                                     "pricing snapshot, bet-time": td_prices(now["bettime"], c["bettime"], px["flag"][0])}
            ms = list(tun[pick].values()) + list(out["holdout 2019-25"].values()) + list(out["prices 2023-25"].values())
            better = [m["diff"] < 0 for m in ms]
            se_ok = all(-m["diff"] >= m["se"] for m in list(out["holdout 2019-25"].values()) + list(out["prices 2023-25"].values()))
            out["better on"] = f"{sum(better)} of {len(better)}"
            out["kept"] = bool(all(better) and se_ok)
            out["verdict"] = ("Kept (provisional)." if out["kept"] else
                              "Better on every measure but a holdout or price gain is under 1 SE: a trade-off for Ryan." if all(better)
                              else "Mixed: a trade-off for Ryan, not kept by the rule.")
            bt = {pick: c["bettime"]}
            out["reported: likeliest list"] = {"2019-25": likeliest(now["bettime"], bt, HOLD), "2026": likeliest(now["bettime"], bt, IDEA)}
        res["pieces"][piece] = out
    sc = now["gameday"]
    k = sc["played"].astype(bool) & (sc["active"] == 1) & sc["group"].isin(["WR", "TE", "RB"])
    res["accounting"]["WR/TE/RB who played, by season (game-day)"] = {str(s): int(n) for s, n in sc[k].groupby("season").size().items()}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["pieces"], default=str), flush=True)


if __name__ == "__main__":
    main()
