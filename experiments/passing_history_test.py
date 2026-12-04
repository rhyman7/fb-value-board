"""Pre-set test: how many seasons of history the passing-yards calibration uses, NFL and college (Dec 3, 2026).

    PFF_DATA_DIR=<pff-data clone> python experiments/passing_history_test.py nfl
    PFF_DATA_DIR=<pff-data clone> python experiments/passing_history_test.py cfb

Rule written before running (Project doc claude/plan-passing-calibration-history-test-2026-12-03.md).
Lead: the boards call players.walk_forward(ptable, first_test=season), which ties the calibration history
to the season being built: the previous season only in the NFL, the previous two in college (and one earlier
season for the college defense-against-position step). Every test scores up to six
(claude/board-fit-vs-test-fit-2026-11-19.md).

Versions ("up to N seasons"), passing yards only, every other stat untouched:
  NFL (current = the board, 1): A 2, B 3, C 6.
  College (current = the board: 2, defense-against-position fitted on one earlier season): A 1, B 2, C 3,
  D 6; each as one continuous walk-forward, so that step is fitted on every earlier projected season.
Pieces, each judged on its own: NFL passing yards; college passing yards.
Rows: projected starters who played (NFL: QBs with 10+ projected attempts on the tests' fit; college:
attempt share 0.5+ who threw a pass).
Measures, version minus the board, paired, standard errors clustered by game:
  NFL (7): RMSE game-day and bet-time on 2014-18 (tuning) and 2019-25 (holdout); Brier at the 2023-25 DK/FD
  main lines, closing with game-day and pricing snapshot with bet-time; Brier on the 2025 floor rungs
  (books' reading 65-95%), pricing snapshot, bet-time.
  College (8): RMSE game-day and bet-time on 2017-19 and 2021-25; Brier at the DK/FD main lines, 2024 and
  2025, game-day and bet-time.
Rule: a version is chosen on tuning alone (better than the board on both tuning measures; tie-break the
lowest game-day tuning RMSE). None better on both: nothing goes to the holdout and it is not read. Kept only
if better on every measure, each holdout RMSE gain >= 1 SE. Mixed or under 1 SE: a trade-off for Ryan.
Reported, not used: bias, MAE, every version on the holdout rows, 2026, the other passing stats, the Murphy
parts beside each Brier, the books' own number.

Writes experiments/out/passing_history_test_<league>.json (scores only, never PFF rows).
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
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from nflmodel import scoring  # noqa: E402

TMP = Path("/tmp")
KEY = ["game_id", "player_id"]


def paired(e_new, e_old, game) -> tuple[float, float]:
    d = np.asarray(e_new, float) - np.asarray(e_old, float)
    cl = pd.Series(d - d.mean()).groupby(np.asarray(game)).sum()
    return float(d.mean()), float(np.sqrt((cl ** 2).sum()) / len(d))


def err(y, a, b, game) -> dict:
    """b (version) against a (the board) on the same rows."""
    y, a, b = np.asarray(y, float), np.asarray(a, float), np.asarray(b, float)
    if not len(y):
        return {"n": 0}
    d, se = paired((b - y) ** 2, (a - y) ** 2, game)
    md, mse = paired(np.abs(b - y), np.abs(a - y), game)
    return {"n": int(len(y)), "games": int(len(set(game))), "rmse_board": round(float(np.sqrt(((a - y) ** 2).mean())), 3),
            "rmse_new": round(float(np.sqrt(((b - y) ** 2).mean())), 3), "mse_diff": round(d, 3), "mse_se": round(se, 3), "z": round(d / se, 2) if se else 0.0,
            "mae_board": round(float(np.abs(a - y).mean()), 3), "mae_new": round(float(np.abs(b - y).mean()), 3), "mae_z": round(md / mse, 2) if mse else 0.0,
            "bias_board": round(float((y - a).mean()), 2), "bias_new": round(float((y - b).mean()), 2),
            "avg_abs_change": round(float(np.abs(a - b).mean()), 2)}


def brier_out(p_old, p_new, fair, hit, game, extra=None) -> dict:
    p_old, p_new, hit = np.asarray(p_old, float), np.asarray(p_new, float), np.asarray(hit, float)
    if not len(hit):
        return {"n": 0}
    d, se = paired((p_new - hit) ** 2, (p_old - hit) ** 2, game)
    mp = scoring.murphy_pair(p_old, p_new, hit)
    part = lambda m: {k: m[k] for k in ("reliability", "resolution", "uncertainty")}
    out = {"n": int(len(hit)), "games": int(len(set(game))), "board": round(float(((p_old - hit) ** 2).mean()), 5), "new": round(float(((p_new - hit) ** 2).mean()), 5),
           "diff": round(d, 6), "se": round(se, 6), "z": round(d / se, 2) if se else 0.0,
           "books": round(float(((np.asarray(fair, float) - hit) ** 2).mean()), 5) if fair is not None else None,
           "over_rate": round(float(hit.mean()), 4), "model_over_board": round(float(p_old.mean()), 4), "model_over_new": round(float(p_new.mean()), 4),
           "murphy_board": part(mp["current"]), "murphy_new": part(mp["candidate"]), "thin": bool(len(hit) < 200)}
    out.update(extra or {})
    return out


def decide(r: dict, tune_keys, hold_keys, line_keys) -> None:
    """Fills r['chosen'] and r['verdict'] from r['tuning'][version][key]; reads the holdout only for the chosen one."""
    ok = [v for v in r["tuning"] if all(r["tuning"][v][k]["mse_diff"] < 0 for k in tune_keys)]
    r["better_on_both_tuning"] = ok
    if not ok:
        r["chosen"], r["verdict"] = None, "No version better than the board on both tuning measures: nothing carried to the holdout, nothing kept."
        return
    r["chosen"] = min(ok, key=lambda v: r["tuning"][v][tune_keys[0]]["rmse_new"])


def finish(r: dict, tune_keys, n_measures: int) -> None:
    v = r["chosen"]
    ms = [r["tuning"][v][k]["mse_diff"] < 0 for k in tune_keys] + [x["mse_diff"] < 0 for x in r["holdout"].values()] + [x["diff"] < 0 for x in r["lines"].values() if x.get("n")]
    n = int(sum(ms))
    one_se = all(x["z"] <= -1 for x in r["holdout"].values())
    r["better_on"] = f"{n} of {n_measures}"
    r["verdict"] = "KEPT (provisional)" if n == n_measures and one_se else (f"Trade-off: better on all {n_measures}, a holdout gain under 1 SE" if n == n_measures else f"Trade-off: better on {n} of {n_measures}")


# ------------------------------------------------------------------ NFL
def nfl_tables() -> dict:
    c = TMP / "passhist_nfl_tables.pkl"
    if c.exists():
        return pickle.load(open(c, "rb"))
    from nflmodel import config as C, data, extra, game_roles, injuries, model, pff_qb, players as PL, players_data, players_ml as ML, rolechange, roles, weather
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
    out = {}
    for when, pre in (("gameday", False), ("bettime", True)):
        t = PL.build(frame, pg, pinfo, avail, inj, rush, games=games, overrides=None, pregame=pre)
        pall = PL.walk_forward(t, first_test=C.FIRST_TEST_SEASON)
        p = ML.questionable(ML.walk_forward(ML.add_features(pall, R), first=C.FIRST_TEST_SEASON), first=C.FIRST_TEST_SEASON, snaps=R.get("snaps"))
        rc = rolechange.add(t, "targets").drop_duplicates(KEY)
        p = p.merge(rc[KEY + list(rolechange.COLS)], on=KEY, how="left").fillna({k: 0.0 for k in rolechange.COLS})
        vers = {}
        for n in (1, 2, 3, 6):
            # history never reaches before 2013, the floor every NFL player test uses (max(first_test - 1, s - 6))
            parts = [PL.walk_forward(t, first_test=max(s - n + 1, C.FIRST_TEST_SEASON), only={s})[KEY + ["pass_yds_proj", "pass_att_proj", "completions_proj", "pass_td_proj", "ints_proj", "rec_yds_proj"]]
                     for s in sorted(t["season"].unique()) if s >= C.FIRST_TEST_SEASON]
            vers[n] = pd.concat(parts, ignore_index=True).drop_duplicates(KEY)
            print(when, "history", n, len(vers[n]), flush=True)
        out[when] = {"frame": p.reset_index(drop=True), "versions": vers}
    pickle.dump(out, open(c, "wb"))
    return out


def with_proj(frame: pd.DataFrame, v: pd.DataFrame, col: str = "pass_yds_proj") -> pd.DataFrame:
    f = frame.merge(v[KEY + [col]].rename(columns={col: "_v"}), on=KEY, how="left", validate="m:1")
    f[col] = f["_v"].where(f["_v"].notna(), f[col])
    return f.drop(columns="_v")


def nfl_lines(base: pd.DataFrame, cand: pd.DataFrame, kind: str) -> dict:
    import props_real_lines as RL
    from nflmodel import propbackfill as B, props as P
    from props_calibration import FAMILY
    saved = P.PropModel.load()
    got, acct = {"now": [], "cand": []}, {}
    for season in (2023, 2024, 2025):
        snaps = B.load(season, kind)
        if snaps.empty:
            continue
        s = snaps[snaps["market"] == "player_pass_yds"]
        w = s.assign(side=s["side"].str.lower()).pivot_table(index=["game_id", "player", "line", "book"], columns="side", values="price", aggfunc="last").dropna()
        acct[season] = {"two_sided_lines_in": int(len(w))}
        for k, t in (("now", base), ("cand", cand)):
            mdl = P.PropModel(FAMILY).fit(t[(t.season < season) & (t.season >= 2013)])
            if saved is not None:
                mdl.iso = saved.iso
            x = RL.priced(t, mdl, snaps, season)
            got[k].append(x[x["market"] == "player_pass_yds"].assign(season=season))      # main lines only: 2023-24 also hold two-sided alternates
    key = ["game_id", "nname", "market", "line", "book"]
    b0 = pd.concat(got["now"], ignore_index=True)
    x = pd.concat(got["cand"], ignore_index=True).merge(b0[key + ["our_over", "our_under"]].rename(columns={"our_over": "b_over", "our_under": "b_under"}), on=key, how="inner")
    for season, a in acct.items():
        m = x[x["season"] == season]
        a["priced"] = int(len(m)); a["pushes_dropped"] = int((m["y"] == m["line"]).sum()); a["scored"] = a["priced"] - a["pushes_dropped"]
        a["dropped_no_match_or_not_eligible"] = a["two_sided_lines_in"] - a["priced"]; a["matched_pct"] = round(100 * a["priced"] / max(1, a["two_sided_lines_in"]), 1)
    x = x[x["y"] != x["line"]]
    hit = (x["y"] > x["line"]).astype(float)
    return brier_out(x["b_over"] / (x["b_over"] + x["b_under"]), x["our_over"] / (x["our_over"] + x["our_under"]), x["fair_over"], hit, x["game_id"].to_numpy(), {"accounting": acct})


def nfl_rungs(base: pd.DataFrame, cand: pd.DataFrame) -> dict:
    from nfl_pff_prop_inputs_test import rungs
    from nflmodel import propbackfill as B, props as P
    from props_calibration import FAMILY
    saved = P.PropModel.load()
    flag = B.load(2025, "flag")
    raw = flag[(flag["market"] == "player_pass_yds_alternate") & (flag["side"].str.lower() == "over")]
    got = []
    for t in (base, cand):
        m = P.PropModel(FAMILY).fit(t[(t.season < 2025) & (t.season >= 2013)])
        if saved is not None:
            m.iso = saved.iso
        got.append(rungs(t, m, flag, 2025, "player_pass_yds_alternate"))
    key = ["game_id", "nname", "line", "book"]
    x = got[1].merge(got[0][key + ["our_over"]].rename(columns={"our_over": "b_over"}), on=key, how="inner")
    acct = {"rungs_in_2025": int(len(raw.drop_duplicates(["game_id", "player", "line", "book"]))), "in_band_and_matched": int(len(x)), "pushes_dropped": int((x["y"] == x["line"]).sum())}
    x = x[x["y"] != x["line"]]
    hit = (x["y"] > x["line"]).astype(float)
    return brier_out(x["b_over"], x["our_over"], x["books"], hit, x["game_id"].to_numpy(), {"accounting": acct})


def run_nfl() -> dict:
    T = nfl_tables()
    names = {"A": 2, "B": 3, "C": 6}
    res = {"league": "NFL", "plan": "claude/plan-passing-calibration-history-test-2026-12-03.md", "board_history": 1, "versions": names, "tuning": {}, "check": {}}
    F, M = {}, {}
    for when in ("gameday", "bettime"):
        fr, vs = T[when]["frame"], T[when]["versions"]
        six = with_proj(fr, vs[6])
        res["check"][when + ": six seasons equals the tests' fit, max abs difference"] = round(float((six["pass_yds_proj"] - fr["pass_yds_proj"]).abs().max()), 6)
        F[when] = {n: with_proj(fr, vs[n]) for n in (1, 2, 3, 6)}
        M[when] = (fr["played"].astype(bool) & (fr["active"] == 1) & (fr["group"] == "QB") & (fr["pass_att_proj"] >= 10) & fr["pass_yds"].notna()).to_numpy()

    def e(when, n, lo, hi, extra=None):
        fr = F[when][1]
        k = M[when] & fr["season"].between(lo, hi).to_numpy()
        if extra is not None:
            k = k & extra
        return err(fr["pass_yds"].to_numpy()[k], fr["pass_yds_proj"].to_numpy()[k], F[when][n]["pass_yds_proj"].to_numpy()[k], fr["game_id"].to_numpy()[k])

    for v, n in names.items():
        res["tuning"][v] = {"gameday": e("gameday", n, 2014, 2018), "bettime": e("bettime", n, 2014, 2018)}
    res["rows"] = {when: {"projected_starter_rows_2014_25": int(((F[when][1]["group"] == "QB") & (F[when][1]["pass_att_proj"] >= 10) & F[when][1]["season"].between(2014, 2025)).sum()),
                          "of_which_played": int((M[when] & F[when][1]["season"].between(2014, 2025).to_numpy()).sum())} for when in F}
    decide(res, ("gameday", "bettime"), None, None)
    if res["chosen"]:
        n = names[res["chosen"]]
        res["holdout"] = {"gameday": e("gameday", n, 2019, 2025), "bettime": e("bettime", n, 2019, 2025)}
        res["lines"] = {"2023-25 closing, game-day": nfl_lines(F["gameday"][1], F["gameday"][n], "close"),
                        "2023-25 pricing snapshot, bet-time": nfl_lines(F["bettime"][1], F["bettime"][n], "flag"),
                        "2025 floor rungs, pricing snapshot, bet-time": nfl_rungs(F["bettime"][1], F["bettime"][n])}
        finish(res, ("gameday", "bettime"), 7)
        g = F["gameday"][1]
        after = (g["week"] >= 12).to_numpy()
        res["reported"] = {"holdout, every version": {v: {w: e(w, m, 2019, 2025) for w in ("gameday", "bettime")} for v, m in names.items()},
                           "by season, chosen version, game-day": {int(s): e("gameday", n, s, s) for s in range(2014, 2027)},
                           "2026 so far": {v: e("gameday", m, 2026, 2026) for v, m in names.items()},
                           "2026 weeks 12 on (after Nov 19)": {v: e("gameday", m, 2026, 2026, after) for v, m in names.items()}}
        other = {}
        for st in ("pass_att", "completions", "pass_td", "ints"):
            fr = T["gameday"]["frame"]
            k = M["gameday"] & fr["season"].between(2019, 2025).to_numpy() & fr[st].notna().to_numpy()
            b = with_proj(fr, T["gameday"]["versions"][1], st + "_proj")[st + "_proj"].to_numpy()
            other[st] = {v: err(fr[st].to_numpy()[k], b[k], with_proj(fr, T["gameday"]["versions"][m], st + "_proj")[st + "_proj"].to_numpy()[k], fr["game_id"].to_numpy()[k]) for v, m in names.items()}
        res["reported"]["other passing stats, holdout, game-day (not judged)"] = other
    return res


# ------------------------------------------------------------------ college
def cfb_tables() -> dict:
    c = TMP / "passhist_cfb_tables.pkl"
    if c.exists():
        return pickle.load(open(c, "rb"))
    import cfb_shutout_test as S
    from cfbmodel import config as CC, players as PL
    t, pinfo, games, frame, pg = S.base()
    snaps, _ = S.snaps(t, pinfo)
    out = {"pinfo": pinfo, "games": games}
    for when, bt in (("gameday", False), ("bettime", True)):
        tb = S.tables(t, bt)
        vers = {}
        for n in (1, 2, 3, 6):
            vers[n] = PL.walk_forward(tb, lookback=n)
            print(when, "history", n, len(vers[n]), flush=True)
        board = []
        for s in sorted(tb["season"].unique()):
            if s < CC.FIRST_TEST_SEASON:
                continue
            b = PL.walk_forward(tb, first_test=s)
            board.append(b[b["season"] == s][KEY + ["pass_yds_proj"]])
            print(when, "board", s, flush=True)
        cur = vers[6].merge(snaps[KEY].assign(anysnap=1), on=KEY, how="left")
        cur["anysnap"] = cur["anysnap"].fillna(0).astype(int)
        out[when] = {"frame": cur, "board": pd.concat(board, ignore_index=True).drop_duplicates(KEY), "versions": {n: v[KEY + ["pass_yds_proj"]].drop_duplicates(KEY) for n, v in vers.items()}}
    pickle.dump(out, open(c, "wb"))
    return out


def cfb_lines(base: pd.DataFrame, cand: pd.DataFrame, pinfo, games, season: int) -> dict:
    import cfb_props_real_lines as R
    from nflmodel import odds as O, propmarket as PM, props as P
    R.set_season(season)
    s = R.snapshots()
    s = s.merge(R.match_events(s, games), left_on="event_id", right_index=True, how="inner")
    s["nname"], s["stat"] = s["player"].map(PM.norm_name), s["market"].map(PM.MARKET_STAT)
    main = s[~s["market"].str.endswith("_alternate") & (s["stat"] == "pass_yds")]
    w = main.pivot_table(index=["game_id", "nname", "stat", "line", "book"], columns="side", values="price", aggfunc="last").reset_index().dropna(subset=["over", "under"])
    w["fair_b"] = O.no_vig_power(w["over"], w["under"])[0]
    w = w.groupby(["game_id", "nname", "stat", "line"], as_index=False)["fair_b"].mean().rename(columns={"fair_b": "fair"})
    took = base[(base["appeared"] == 1) | (base["anysnap"] == 1)]
    fr = R.player_frame(took, pinfo).merge(cand[KEY + ["pass_yds_proj"]].rename(columns={"pass_yds_proj": "n_pass_yds_proj"}), on=KEY, how="inner")
    m = w.merge(fr[fr["group"] == "QB"], on=["game_id", "nname"], how="inner")
    model = P.PropModel.load(ROOT / "data" / "cfb" / "prop_params.json")
    outs = {}
    for name in ("board", "new"):
        dd = m.copy()
        if name == "new":
            dd["pass_yds_proj"] = dd["n_pass_yds_proj"]
        x = R.model_chances(dd, model)
        outs[name] = x.set_index(["game_id", "nname", "line"], drop=False).sort_index() if not x.empty else x
    acct = {"two_sided_lines_in": int(len(w)), "matched_to_a_quarterback_who_played": int(len(m)), "priced": int(len(outs["board"]))}
    if outs["board"].empty or outs["new"].empty:
        return {"n": 0, "accounting": acct}
    idx = outs["board"].index.intersection(outs["new"].index)
    a, b = outs["board"].loc[idx], outs["new"].loc[idx]
    acct["pushes_dropped"] = int((a["y"] == a["line"]).sum())
    acct["matched_pct"] = round(100 * acct["matched_to_a_quarterback_who_played"] / max(1, acct["two_sided_lines_in"]), 1)
    k = (a["y"] != a["line"]).to_numpy()
    a, b = a[k], b[k]
    hit = (a["y"] > a["line"]).astype(float).to_numpy()
    return brier_out((a["our_over"] / (a["our_over"] + a["our_under"])).to_numpy(), (b["our_over"] / (b["our_over"] + b["our_under"])).to_numpy(), a["fair"].to_numpy(), hit, a["game_id"].to_numpy(), {"accounting": acct})


def run_cfb() -> dict:
    T = cfb_tables()
    names = {"A": 1, "B": 2, "C": 3, "D": 6}
    res = {"league": "College", "plan": "claude/plan-passing-calibration-history-test-2026-12-03.md", "board_history": 2, "versions": names, "tuning": {}}
    F, M = {}, {}
    for when in ("gameday", "bettime"):
        fr = T[when]["frame"]
        F[when] = {"board": with_proj(fr, T[when]["board"])}
        for n in (1, 2, 3, 6):
            F[when][n] = with_proj(fr, T[when]["versions"][n])
        M[when] = (fr["played"].astype(bool) & (fr["appeared"] == 1) & (fr["group"] == "QB") & (fr["att_share"] >= 0.5) & (fr["pass_att"] > 0)).to_numpy()

    def e(when, n, seasons, extra=None):
        fr = F[when]["board"]
        k = M[when] & fr["season"].isin(seasons).to_numpy()
        if extra is not None:
            k = k & extra
        return err(fr["pass_yds"].to_numpy()[k], fr["pass_yds_proj"].to_numpy()[k], F[when][n]["pass_yds_proj"].to_numpy()[k], fr["game_id"].to_numpy()[k])

    TUNE, HOLD = [2017, 2018, 2019], [2021, 2022, 2023, 2024, 2025]
    for v, n in names.items():
        res["tuning"][v] = {"gameday": e("gameday", n, TUNE), "bettime": e("bettime", n, TUNE)}
    res["rows"] = {when: {"projected_starter_rows_2017_25": int(((F[when]["board"]["group"] == "QB") & (F[when]["board"]["att_share"] >= 0.5) & F[when]["board"]["season"].isin(TUNE + HOLD)).sum()),
                          "of_which_played_and_threw": int((M[when] & F[when]["board"]["season"].isin(TUNE + HOLD).to_numpy()).sum())} for when in F}
    decide(res, ("gameday", "bettime"), None, None)
    if res["chosen"]:
        n = names[res["chosen"]]
        res["holdout"] = {"gameday": e("gameday", n, HOLD), "bettime": e("bettime", n, HOLD)}
        res["lines"] = {f"{season} {when}": cfb_lines(F[when]["board"], F[when][n], T["pinfo"], T["games"], season) for season in (2024, 2025) for when in ("gameday", "bettime")}
        finish(res, ("gameday", "bettime"), 8)
        res["reported"] = {"holdout, every version": {v: {w: e(w, m, HOLD) for w in ("gameday", "bettime")} for v, m in names.items()},
                           "by season, chosen version, game-day": {int(s): e("gameday", n, [s]) for s in TUNE + HOLD + [2026]},
                           "2026 so far": {v: e("gameday", m, [2026]) for v, m in names.items()},
                           "2026 from week 13 (after Nov 19)": {v: e("gameday", m, [2026], (F["gameday"]["board"]["week"] >= 13).to_numpy()) for v, m in names.items()}}
    return res


if __name__ == "__main__":
    league = sys.argv[1]
    r = run_nfl() if league == "nfl" else run_cfb()
    out = HERE / "out" / f"passing_history_test_{league}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(r, indent=1, default=str))
    print(league, r["verdict"], flush=True)
