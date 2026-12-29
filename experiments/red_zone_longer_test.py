"""Pre-set test of Dec 29, 2026: a longer memory for the red zone rates in the NFL touchdown shares.

    PFF_DATA_DIR=<pff-data clone> python experiments/red_zone_longer_test.py

Rule written before running (Project doc claude/plan-red-zone-longer-memory-test-2026-12-29.md; Dec 28
follow-ups tracker, W14). The Dec 28 test (red_zone_last3_test.py) found a shorter memory worse at
every step. This one runs the other direction with the same pieces, measures and code.

Versions (priors, last season x 0.6 and the two-season limit unchanged; the current half-life is 6 games):
  D  half-life 9 games
  E  half-life 12 games
Pieces, each judged on its own:
  rec   rz_tgt_rate replaced, rushing touchdowns unchanged
  rush  rz_car_rate and gl_car_rate replaced together, receiving touchdowns unchanged
Seasons: tuning 2014-18 (they produced the lead, so they choose and cannot prove), holdout 2019-25,
2026 reported only.
Measures, 10 per piece, as on Dec 28: anytime-TD Brier (WR/TE/RB who played, current chance 5%+) and
  the piece's own TD RMSE, each game-day and bet-time, tuning and holdout (8); the same Brier on
  player-games with a DraftKings/FanDuel anytime-TD price in 2023-25, closing prices with game-day
  projections and the pricing snapshot with bet-time (2), the books' own Brier beside it.
Rule: a version is chosen per piece on tuning alone (better on all 4, then the lowest game-day tuning
  anytime-TD Brier). None: the holdout and prices are not read for that piece. Kept only if better on
  all 10 and each holdout and price gain >= 1 paired SE (clustered by game). Mixed, flat or under
  1 SE: a trade-off for Ryan.
If both pieces are kept: the two chosen versions together, once, on all 14 of their measures; both
  go on as a pair only if better on all 14 with every holdout and price gain >= 1 SE.
Reported, not judged: Murphy decomposition, 2026, the weekly top-15 list for a chosen version.

Writes experiments/out/red_zone_longer_test.json (scores and counts only).
"""
from __future__ import annotations

import json
import pickle

import numpy as np

import red_zone_last3_test as R

PL = R.PL
OUT = R.HERE / "out" / "red_zone_longer_test.json"
HALF_LIFE = {"D": 9.0, "E": 12.0}
WHEN = ("gameday", "bettime")


def features(t):
    """Candidate rates per player-game for D and E, after rebuilding the board's own exactly."""
    a = t[["game_id", "player_id", "season", "week", "t", "played", "active"] + R.COUNTS + ["rz_tgt_rate", "rz_car_rate", "gl_car_rate"]].copy()
    use = (a["active"] == 1) & a["played"].astype(bool)
    for c in R.COUNTS:
        a[c] = a[c].where(use)
    a = a.sort_values(["player_id", "t"]).reset_index(drop=True)

    def at(hl):
        f = PL.asof(a, "player_id", R.COUNTS, None, hl)
        assert (f[["player_id", "game_id"]].to_numpy() == a[["player_id", "game_id"]].to_numpy()).all()
        return R.rates(*(f[c + "_sum"].to_numpy(float) for c in ("rz_targets", "targets", "rz_carries", "gl_carries", "carries")))

    for k, v in at(PL.PLAYER_HL).items():
        assert np.allclose(v, a[k].to_numpy(float), atol=1e-9, equal_nan=True), k
    out = a[["game_id", "player_id"]].copy()
    for v, hl in HALF_LIFE.items():
        for k, x in at(hl).items():
            out[f"{k}_{v}"] = x
    return out


def scores(now, c, per, piece):
    return {f"{m} {k}": r for k in WHEN for m, r in R.measures(now[k], c[k], per, piece).items()}


def prices(now, c, px):
    return {"closing, game-day": R.td_prices(now["gameday"], c["gameday"], px["close"][0]),
            "pricing snapshot, bet-time": R.td_prices(now["bettime"], c["bettime"], px["flag"][0])}


def verdict(tun, late):
    ms = list(tun.values()) + list(late.values())
    better = [m["diff"] < 0 for m in ms]
    se_ok = all(-m["diff"] >= m["se"] for m in late.values())
    kept = bool(all(better) and se_ok)
    return {"better on": f"{sum(better)} of {len(better)}", "kept": kept,
            "verdict": ("Kept (provisional)." if kept else
                        "Better on every measure but a holdout or price gain is under 1 SE: a trade-off for Ryan." if all(better)
                        else "Mixed: a trade-off for Ryan, not kept by the rule.")}


def together(now, cr, cu):
    """Receiving touchdowns from one candidate and rushing from the other (the pieces share no input)."""
    out = {}
    for k in WHEN:
        x = cr[k].copy()
        x["rush_td_proj"] = cu[k]["rush_td_proj"].to_numpy()
        out[k] = x
    return out


def main():
    T = pickle.load(open(R.TABLES, "rb"))
    res = {"accounting": {}}
    for k in WHEN:
        T[k] = T[k].assign(player_id=T[k]["player_id"].astype(str))
        f = features(T[k])
        n0 = len(T[k])
        T[k] = T[k].merge(f, on=["game_id", "player_id"], how="left", validate="one_to_one")
        cols = [c for c in f.columns if c not in ("game_id", "player_id")]
        res["accounting"][f"table rows, {k}"] = {"rows": n0, "after the join": len(T[k]), "with a candidate rate": int(T[k][cols].notna().all(axis=1).sum())}
    now = {k: R.project(T[k], None, None) for k in WHEN}
    cands, tun, idea = {}, {}, {}
    for piece in R.PIECES:
        for v in HALF_LIFE:
            name = f"{v} {piece}"
            c = cands[name] = {k: R.project(T[k], v, piece) for k in WHEN}
            for k in WHEN:
                assert (now[k][["game_id", "player_id"]].to_numpy() == c[k][["game_id", "player_id"]].to_numpy()).all()
                same = ["rush_td_proj" if piece == "rec" else "rec_td_proj", "rec_yds_proj", "rush_yds_proj", "receptions_proj", "carries_proj"]
                for st in same:
                    assert np.allclose(now[k][st].fillna(0), c[k][st].fillna(0)), st
            tun[name] = scores(now, c, R.TUNE, piece)
            idea[name] = scores(now, c, R.IDEA, piece)
            print(name, json.dumps({m: (r["diff"], r["se"]) for m, r in tun[name].items()}), flush=True)
    res["tuning 2014-18"], res["reported, 2026 (not judged)"], res["pieces"] = tun, idea, {}
    px, picks = None, {}
    for piece in R.PIECES:
        ok = [n for n in tun if n.endswith(" " + piece) and all(m["diff"] < 0 for m in tun[n].values())]
        out = {"better on every tuning measure": ok}
        if not ok:
            out.update(kept=False, verdict="No version better on every tuning measure: the holdout and the prices were not read. Not kept.")
        else:
            pick = picks[piece] = min(ok, key=lambda n: tun[n]["anytime Brier gameday"]["candidate"])
            c = cands[pick]
            if px is None:
                px = {"close": R.price_rows(now["gameday"], "close"), "flag": R.price_rows(now["bettime"], "flag")}
                res["accounting"]["prices, closing"], res["accounting"]["prices, pricing snapshot"] = px["close"][1], px["flag"][1]
            out["chosen"] = pick
            out["holdout 2019-25"] = scores(now, c, R.HOLD, piece)
            out["prices 2023-25"] = prices(now, c, px)
            out.update(verdict(tun[pick], {**out["holdout 2019-25"], **out["prices 2023-25"]}))
            out["reported: likeliest list"] = {lab: R.likeliest(now["bettime"], {pick: c["bettime"]}, per) for lab, per in (("2019-25", R.HOLD), ("2026", R.IDEA))}
        res["pieces"][piece] = out
    if all(res["pieces"][p]["kept"] for p in R.PIECES):
        c = together(now, cands[picks["rec"]], cands[picks["rush"]])
        t, h = ({**scores(now, c, per, "rec"), **scores(now, c, per, "rush")} for per in (R.TUNE, R.HOLD))
        p = prices(now, c, px)
        res["both pieces together"] = {"tuning": t, "holdout 2019-25": h, "prices 2023-25": p, **verdict(t, {**h, **p})}
    sc = now["gameday"]
    k = sc["played"].astype(bool) & (sc["active"] == 1) & sc["group"].isin(["WR", "TE", "RB"])
    res["accounting"]["WR/TE/RB who played, by season (game-day)"] = {str(s): int(n) for s, n in sc[k].groupby("season").size().items()}
    OUT.write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
