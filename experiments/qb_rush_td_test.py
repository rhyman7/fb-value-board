"""Pre-set test of Dec 1, 2026: starting quarterbacks' rushing touchdowns (NFL player projections).

    PFF_DATA_DIR=<pff-data clone> python experiments/qb_rush_td_test.py

Rule written and approved before the run (Project doc claude/plan-qb-rush-td-test-2026-12-01.md,
amended at Ryan's sign-off: holdout 2019-2026, props 2023-2026).

Lead: projected starters who started run about 30% low on rushing touchdowns (0.130 projected vs 0.187
actual a game, 2019 on) while their carries are on target. Today (players.raw_projection) a team's
rushing TDs are shared out by carries_p x (0.5 x rz_car_rate + gl_car_rate), with carries_p the
per-active-game share (the Nov 9 per-start fix covers carries and rushing yards only), and the last
step for rush_td is one regression fitted on every active player.

Versions (only rush_td projections can move):
  A  the projected starter (QB, att_share > 0.5): weight from carries_qp (his per-start carries) in
     place of carries_p, over the team's weights with his swapped in; teammates left exactly as now.
     rush_td joins QB_RUSH: form = his per-start rushing TDs, a last step fitted on projected starters
     who started (the carries step's Lin(1.0) and seasons).
  B  A, with the starter's weight 0.5 x rz x r_rz + gl x r_gl; r = QB rushing TDs per red-zone
     (inside-the-5) carry / all carriers', 2014-18 only. Teammates untouched.
  C  B's QB weighting (every QB; the starter on carries_qp) inside the team's shared split, so
     teammates lose what the QB gains; plus A's last step. Every other player's rush_td last step
     refits on the new chain. Cannot split: judged whole.
Who: projected starters (group QB, att_share > 0.5) who started and played. Anytime = 1 - exp(-(rec_td
  + rush_td projection)), graded on rush + receiving TDs.
Measures, A and B (10): QB anytime-TD Brier and QB rushing-TD RMSE, game-day and bet-time, tuning
  2014-18 and holdout 2019-26 (8); DK/FD anytime-TD prices 2023-26 (history files, plus the live log for
  2026 games without a history file): close with game-day, pricing snapshot with bet-time (2).
  C (20): those 10, plus RB/WR/TE anytime-TD Brier (current chance 5%+) and RB rushing-TD RMSE (3+
  projected carries) in the same four cells (8), and RB/WR/TE DK/FD anytime prices (2).
Rule: chosen on tuning alone (better than current on every tuning measure); tie-break lowest game-day
  tuning QB Brier, B over C unless C beats B on it by 1 SE. Kept only if better on every measure with
  each holdout and price gain >= 1 paired SE (clustered by game). Mixed or under 1 SE: trade-off for
  Ryan. The holdout and prices were seen while finding the lead: a pass is a provisional keep only.
Books: DK/FD Yes prices averaged as implied, fair = odds.one_sided_fair(power, ONE_SIDED_MARGIN).

Writes experiments/out/qb_rush_td_test.json.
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

from nflmodel import config as C, odds as O, players as PL, propbackfill as B, propmarket as PM, scoring as S  # noqa: E402

OUT = HERE / "out" / "qb_rush_td_test.json"
TABLES = C.RAW / "air_yards_wopr_tables.pkl"     # air_yards_wopr_test.tables(): production inputs, game-day and bet-time
TUNE, HOLD, PRICES = (2014, 2018), (2019, 2026), (2023, 2026)
NAMED = {"00-0034857": "Josh Allen", "00-0036389": "Jalen Hurts"}
MODE = {"v": None, "r_rz": 1.0, "r_gl": 1.0}
QB_RUSH0 = PL.QB_RUSH


def add_per_start_td(t: pd.DataFrame) -> pd.DataFrame:
    """rush_td_st_sum: decayed rushing TDs in his earlier starts (the same asof as carries_st_sum)."""
    a = t[["game_id", "player_id", "season", "t", "active", "played", "rush_td", "start"]].copy()
    use = (a["active"] == 1) & a["played"].astype(bool)
    a["rush_td_st"] = np.where(use, a["rush_td"].fillna(0) * a["start"], np.nan)
    a["start_chk"] = a["start"].where(use)
    f = PL.asof(a, "player_id", ["rush_td_st"], ["start_chk"], PL.PLAYER_HL)
    m = t.merge(f[["game_id", "player_id", "rush_td_st_sum", "start_chk_sum"]], on=["game_id", "player_id"], how="left")
    gap = float(np.nanmax(np.abs(m["start_chk_sum"].to_numpy(float) - m["start_sum"].to_numpy(float))))
    assert gap < 1e-6, f"start_sum rebuilt differently ({gap})"
    return m.drop(columns="start_chk_sum")


def ratios(t: pd.DataFrame) -> dict:
    lg = t[t["played"].astype(bool) & (t["active"] == 1) & t["season"].between(*TUNE)]
    q = lg[lg["group"] == "QB"]
    td_a, td_q = lg["rush_td"].sum(), q["rush_td"].sum()
    r_rz = float((td_q / q["rz_carries"].sum()) / (td_a / lg["rz_carries"].sum()))
    r_gl = float((td_q / q["gl_carries"].sum()) / (td_a / lg["gl_carries"].sum()))
    return {"r_rz": r_rz, "r_gl": r_gl, "qb_td_per_rz_carry": float(td_q / q["rz_carries"].sum()),
            "all_td_per_rz_carry": float(td_a / lg["rz_carries"].sum()), "qb_td_per_gl_carry": float(td_q / q["gl_carries"].sum()),
            "all_td_per_gl_carry": float(td_a / lg["gl_carries"].sum())}


_RAW = PL.raw_projection


def raw_projection(p, att_model, car_model):
    p = _RAW(p, att_model, car_model)
    v = MODE["v"]
    if v is None:
        return p
    key = [p["game_id"], p["team"]]
    team_rtd = (p["imp_pts"].clip(3, 45) / 7.6) * (1 - p["ptd_share"])
    qb1 = ((p["group"] == "QB") & (p["att_share"] > 0.5)).to_numpy()
    rr, rg = (1.0, 1.0) if v == "A" else (MODE["r_rz"], MODE["r_gl"])
    car_st = p["carries_qp"].fillna(p["carries_p"])
    w_now = p["carries_p"] * (0.5 * p["rz_car_rate"] + 0.5 * p["gl_car_rate"] * 2)
    w_qb = car_st * (0.5 * p["rz_car_rate"] * rr + p["gl_car_rate"] * rg)
    if v in ("A", "B"):
        tot = w_now.groupby(key).transform("sum") - w_now.where(qb1, 0.0) + w_qb.where(qb1, 0.0).groupby(key).transform("sum")
        p["rush_td_qp"] = np.where(qb1, (team_rtd * w_qb / tot.replace(0, np.nan)).fillna(0.0), np.nan)
    else:
        isqb = (p["group"] == "QB").to_numpy()
        w_oth_qb = p["carries_p"] * (0.5 * p["rz_car_rate"] * rr + p["gl_car_rate"] * rg)
        w = pd.Series(np.where(qb1, w_qb, np.where(isqb, w_oth_qb, w_now)), index=p.index)
        p["rush_td_p"] = (team_rtd * w / w.groupby(key).transform("sum").replace(0, np.nan)).fillna(0.0)
        p["rush_td_qp"] = np.where(qb1, p["rush_td_p"], np.nan)
    return p


PL.raw_projection = raw_projection


def project(table, v):
    MODE["v"] = v
    PL.QB_RUSH = QB_RUSH0 if v is None else QB_RUSH0 + ("rush_td",)
    try:
        return PL.walk_forward(table, first_test=C.FIRST_TEST_SEASON).reset_index(drop=True)
    finally:
        MODE["v"] = None
        PL.QB_RUSH = QB_RUSH0


def _cmp(e0, e1, gid, root=False):
    d = e1 - e0
    cl = pd.Series(d).groupby(gid).sum()
    n = len(d)
    if n == 0:
        return {"n": 0, "diff": 0.0, "se": None}
    se = float(cl.std(ddof=1) * np.sqrt(len(cl)) / n)
    if root:
        r0, r1 = float(np.sqrt(e0.mean())), float(np.sqrt(e1.mean()))
        return {"n": n, "now": round(r0, 5), "candidate": round(r1, 5), "diff": round(r1 - r0, 6), "se": round(se / (2 * r0), 6)}
    return {"n": n, "now": round(float(e0.mean()), 5), "candidate": round(float(e1.mean()), 5), "diff": round(float(d.mean()), 6),
            "se": round(se, 6)}


def chance(x):
    return 1 - np.exp(-(x["rec_td_proj"].fillna(0) + x["rush_td_proj"].fillna(0)).clip(lower=0).to_numpy(float))


def qb_rows(t, per):
    return ((t["group"] == "QB") & (t["att_share"] > 0.5) & (t["started"] == 1) & t["played"].astype(bool)
            & (t["active"] == 1) & t["season"].between(*per)).to_numpy()


def hit_of(t):
    return ((t["rec_td"].fillna(0) + t["rush_td"].fillna(0)) > 0).to_numpy(float)


def brier(base, cand, k):
    hit, c0, c1 = hit_of(base), chance(base), chance(cand)
    r = _cmp((c0[k] - hit[k]) ** 2, (c1[k] - hit[k]) ** 2, base["game_id"].to_numpy()[k])
    if k.sum():
        r["murphy"] = S.murphy_pair(c0[k], c1[k], hit[k])
        r["mean_chance_now"], r["mean_chance_candidate"], r["scored"] = (round(float(c0[k].mean()), 4), round(float(c1[k].mean()), 4),
                                                                         round(float(hit[k].mean()), 4))
    return r


def rmse(base, cand, k):
    y = base["rush_td"].fillna(0).to_numpy(float)[k]
    r = _cmp((base["rush_td_proj"].to_numpy(float)[k] - y) ** 2, (cand["rush_td_proj"].to_numpy(float)[k] - y) ** 2,
             base["game_id"].to_numpy()[k], root=True)
    r["mean_proj_now"], r["mean_proj_candidate"], r["mean_actual"] = (round(float(base["rush_td_proj"].to_numpy(float)[k].mean()), 4),
                                                                      round(float(cand["rush_td_proj"].to_numpy(float)[k].mean()), 4),
                                                                      round(float(y.mean()), 4))
    return r


def other_rows(base, per):
    return (base["played"].astype(bool) & (base["active"] == 1) & base["season"].between(*per)).to_numpy()


def cell_measures(now, cand, per, with_others):
    out = {}
    for k in ("gameday", "bettime"):
        b, c = now[k], cand[k]
        q = qb_rows(b, per)
        out[f"QB anytime Brier {k}"] = brier(b, c, q)
        out[f"QB rush_td RMSE {k}"] = rmse(b, c, q)
        if with_others:
            ok = other_rows(b, per)
            o = ok & b["group"].isin(["WR", "TE", "RB"]).to_numpy() & (chance(b) >= 0.05)
            out[f"RB/WR/TE anytime Brier {k}"] = brier(b, c, o)
            r = ok & (b["group"] == "RB").to_numpy() & (b["carries_proj"] >= 3).to_numpy()
            out[f"RB rush_td RMSE {k}"] = rmse(b, c, r)
    return out


# ---------------------------------------------------------------- prices
def _hist_prices(season, kind):
    s = B.load(season, kind)
    if not len(s):
        return pd.DataFrame(columns=["game_id", "nname", "imp"])
    s = s[(s["market"] == "player_anytime_td") & s["side"].astype(str).str.lower().isin(["yes", "over"])
          & s["book"].isin(["draftkings", "fanduel"])].copy()
    s["nname"] = s["player"].map(PM.norm_name)
    s["imp"] = O.implied_prob(s["price"].astype(float))
    return s.groupby(["game_id", "nname"], as_index=False)["imp"].mean()


def _log_prices(kind, skip_games):
    l = pd.read_csv(_prop_log(C.ROOT / "data" / "props" / "prop_log.csv"), low_memory=False, dtype={"player_id": str})
    l = l[(l["stat"] == "anytime_td") & (l["side"] == "over") & (l["snapshot"] == kind) & ~l["game_id"].isin(skip_games)]
    l = l.sort_values("time").groupby(["game_id", "player_id"]).tail(1)
    rows = []
    for r in l.itertuples():
        try:
            bk = json.loads(r.books)
        except Exception:
            continue
        px = [v[0] for b, v in bk.items() if b in ("draftkings", "fanduel") and v and v[0] is not None]
        if px:
            rows.append((r.game_id, r.player_id, float(np.mean(O.implied_prob(np.array(px, float))))))
    return pd.DataFrame(rows, columns=["game_id", "player_id", "imp"])


def priced(base, kind):
    """Player-games with a DK/FD anytime price, 2023-26, joined to the projection rows; plus accounting."""
    hist, acct = [], {}
    names = []
    for s in range(PRICES[0], PRICES[1] + 1):
        h = _hist_prices(s, kind)
        h["season"] = s
        hist.append(h)
        inf = pd.read_csv(C.CACHE / f"player_info_{s}.csv", dtype={"player_id": str})[["player_id", "name"]]
        names.append(inf)
    h = pd.concat(hist, ignore_index=True)
    nm = pd.concat(names).drop_duplicates("player_id")
    b = base[base["season"].between(*PRICES) & base["played"].astype(bool) & (base["active"] == 1)].copy()
    b["row"] = b.index
    b["player_id"] = b["player_id"].astype(str)
    b = b.merge(nm, on="player_id", how="left")
    b["nname"] = b["name"].map(PM.norm_name)
    dup = b.duplicated(["game_id", "nname"], keep=False)
    x1 = h.merge(b[~dup], on=["game_id", "nname"], how="inner")[["row", "imp"]]
    lg = _log_prices(kind, set(h["game_id"]))
    x2 = lg.merge(b[["game_id", "player_id", "row"]], on=["game_id", "player_id"], how="inner")[["row", "imp"]]
    x = pd.concat([x1.assign(src="history"), x2.assign(src="log")]).drop_duplicates("row")
    acct = {"history_price_rows": int(len(h)), "history_matched": int(len(x1)), "log_price_rows": int(len(lg)), "log_matched": int(len(x2)),
            "name_duplicates_dropped": int(dup.sum()), "history_games": int(h["game_id"].nunique()), "log_games": int(lg["game_id"].nunique())}
    return x.set_index("row"), acct, set(h["game_id"]) | set(lg["game_id"])


def price_measure(base, cand, kind, rows_mask, label):
    x, acct, games = priced(base, kind)
    idx = np.array([i for i in x.index if rows_mask[i]], dtype=int)
    hit, c0, c1 = hit_of(base)[idx], chance(base)[idx], chance(cand)[idx]
    gid = base["game_id"].to_numpy()[idx]
    r = _cmp((c0 - hit) ** 2, (c1 - hit) ** 2, gid)
    # imp is already an implied probability: the power method of odds.one_sided_fair, applied to it
    kpow = np.log(0.5) / np.log((1 + PM.ONE_SIDED_MARGIN) / 2)
    fair = x.loc[idx, "imp"].to_numpy(float) ** kpow
    r["books"] = round(float(((fair - hit) ** 2).mean()), 5) if len(idx) else None
    r["mean_chance_now"], r["mean_chance_candidate"], r["books_mean"], r["scored"] = (
        round(float(c0.mean()), 4), round(float(c1.mean()), 4), round(float(fair.mean()), 4), round(float(hit.mean()), 4)) if len(idx) else (None,) * 4
    if len(idx):
        r["murphy"] = S.murphy_pair(c0, c1, hit)
        r["murphy_books"] = S.murphy_pair(fair, fair, hit)["current"]
    # accounting for the rows this measure is about
    want = np.where(rows_mask & base["season"].between(*PRICES).to_numpy())[0]
    seasons = base["season"].to_numpy()
    covered = base["game_id"].isin(games).to_numpy()
    got = np.zeros(len(base), bool)
    got[idx] = True
    by = {}
    for s in range(PRICES[0], PRICES[1] + 1):
        w = want[seasons[want] == s]
        by[str(s)] = {"rows": int(len(w)), "matched": int(got[w].sum()), "game_has_no_prices": int((~covered[w]).sum()),
                      "game_priced_player_missing": int((covered[w] & ~got[w]).sum()),
                      "matched_pct": round(float(got[w].mean()) * 100, 1) if len(w) else None}
    r["accounting"] = {**acct, label: by}
    if label == "QB starters" and len(want):
        miss = want[~got[want] & covered[want]]
        r["accounting"]["unmatched_in_priced_games_mean_proj_carries"] = round(float(base["carries_proj"].to_numpy(float)[miss].mean()), 2) if len(miss) else None
        r["accounting"]["matched_mean_proj_carries"] = round(float(base["carries_proj"].to_numpy(float)[idx].mean()), 2) if len(idx) else None
    return r


def price_measures(now, cand, with_others):
    out = {}
    for k, kind, lab in (("gameday", "close", "close, game-day"), ("bettime", "flag", "pricing snapshot, bet-time")):
        b, c = now[k], cand[k]
        out[f"QB DK/FD anytime Brier {lab}"] = price_measure(b, c, kind, qb_rows(b, PRICES), "QB starters")
        if with_others:
            o = other_rows(b, PRICES) & b["group"].isin(["WR", "TE", "RB"]).to_numpy()
            out[f"RB/WR/TE DK/FD anytime Brier {lab}"] = price_measure(b, c, kind, o, "RB/WR/TE")
    return out


# ---------------------------------------------------------------- checks and reports
def untouched(now, cand, v):
    """A, B: nothing but the starters' rush_td moves. C: nothing but rush_td moves."""
    out = {}
    for k in ("gameday", "bettime"):
        b, c = now[k], cand[k]
        assert (b[["game_id", "player_id"]].to_numpy() == c[["game_id", "player_id"]].to_numpy()).all()
        qb1 = ((b["group"] == "QB") & (b["att_share"] > 0.5)).to_numpy()
        projs = [s + "_proj" for s in PL.STATS]
        other_stats = max(float(np.nanmax(np.abs(b[p].to_numpy(float) - c[p].to_numpy(float)))) for p in projs if p != "rush_td_proj")
        rt = np.abs(b["rush_td_proj"].to_numpy(float) - c["rush_td_proj"].to_numpy(float))
        out[k] = {"max_change_other_stats": other_stats,
                  "max_change_rush_td_non_starters": float(np.nanmax(rt[~qb1])) if (~qb1).any() else 0.0}
    if v in ("A", "B"):
        assert all(o["max_change_other_stats"] == 0 and o["max_change_rush_td_non_starters"] == 0 for o in out.values()), out
    else:
        assert all(o["max_change_other_stats"] == 0 for o in out.values()), out
    return out


def report_buckets(now, cand, per):
    b, c = now["bettime"], cand["bettime"]
    q = qb_rows(b, per)
    hit, c0, c1 = hit_of(b), chance(b), chance(c)
    cb = pd.cut(b["carries_proj"], [-0.01, 2, 4, 6, 8, 99], labels=["0-2", "2-4", "4-6", "6-8", "8+"]).astype(str).to_numpy()
    out = {}
    for lab in ["0-2", "2-4", "4-6", "6-8", "8+"]:
        k = q & (cb == lab)
        out[f"carries {lab}"] = {"n": int(k.sum()), "now": round(float(c0[k].mean()), 4), "candidate": round(float(c1[k].mean()), 4),
                                 "scored": round(float(hit[k].mean()), 4), "brier_diff": round(float(((c1[k] - hit[k]) ** 2 - (c0[k] - hit[k]) ** 2).mean()), 5)}
    pid = b["player_id"].astype(str).to_numpy()
    for i, nm in NAMED.items():
        k = q & (pid == i)
        out[nm] = {"n": int(k.sum()), "now": round(float(c0[k].mean()), 4), "candidate": round(float(c1[k].mean()), 4),
                   "scored": round(float(hit[k].mean()), 4)}
    return out


def likeliest(base, cand, per):
    done = set(base.loc[base["played"].astype(bool), "game_id"])
    b = base[base["season"].between(*per) & base["group"].isin(["WR", "TE", "RB", "QB"]) & base["game_id"].isin(done)]
    hit = ((b["rec_td"].fillna(0) + b["rush_td"].fillna(0)) > 0).astype(float).where(b["played"].astype(bool), 0.0)
    out = {}
    for name, t in (("now", base), ("candidate", cand)):
        c = pd.Series(chance(t.loc[b.index]), index=b.index)
        top = c.groupby([b["season"], b["week"]]).rank(ascending=False, method="first") <= 15
        out[name] = {"picks": int(top.sum()), "scored": int(hit[top].sum()), "rate": round(float(hit[top].mean()), 4),
                     "qbs_on_list": int((b.loc[top, "group"] == "QB").sum())}
    return out


def this_week(now, cand):
    b, c = now["bettime"], cand["bettime"]
    k = (b["season"] == 2026) & (b["week"] == 13) & (b["group"] == "QB") & (b["att_share"] > 0.5)
    info = pd.read_csv(C.CACHE / "player_info_2026.csv", dtype={"player_id": str})[["player_id", "name"]]
    x = pd.DataFrame({"game_id": b.loc[k, "game_id"], "player_id": b.loc[k, "player_id"].astype(str),
                      "now": chance(b)[k.to_numpy()].round(3), "candidate": chance(c)[k.to_numpy()].round(3)}).merge(info, on="player_id", how="left")
    return x.sort_values("candidate", ascending=False)[["game_id", "name", "now", "candidate"]].to_dict("records")


def accounting(now):
    out = {}
    g, bt = now["gameday"], now["bettime"]
    for s in range(TUNE[0], HOLD[1] + 1):
        gs = g[g["season"] == s]
        proj = ((gs["group"] == "QB") & (gs["att_share"] > 0.5) & gs["played"].astype(bool))
        st = proj & (gs["started"] == 1) & (gs["active"] == 1)
        bs = bt[bt["season"] == s]
        bproj = ((bs["group"] == "QB") & (bs["att_share"] > 0.5) & bs["played"].astype(bool))
        bst = bproj & (bs["started"] == 1) & (bs["active"] == 1)
        out[str(s)] = {"gameday_projected_starters_played": int(proj.sum()), "gameday_measured_started": int(st.sum()),
                       "gameday_dropped_did_not_start": int((proj & ~st).sum()),
                       "bettime_projected_starters_played": int(bproj.sum()), "bettime_measured_started": int(bst.sum()),
                       "bettime_dropped_did_not_start": int((bproj & ~bst).sum())}
    return out


def main():
    T = pickle.load(open(TABLES, "rb"))
    for k in ("gameday", "bettime"):
        T[k] = add_per_start_td(T[k].assign(player_id=T[k]["player_id"].astype(str)))
    rat = ratios(T["gameday"])
    MODE["r_rz"], MODE["r_gl"] = rat["r_rz"], rat["r_gl"]
    res = {"inputs": {k: round(v, 4) for k, v in rat.items()}}
    print(json.dumps(res["inputs"]), flush=True)
    now = {k: project(T[k], None) for k in ("gameday", "bettime")}
    res["sample_accounting"] = accounting(now)
    print("current done", flush=True)
    cands, tun, checks = {}, {}, {}
    for v in ("A", "B", "C"):
        cands[v] = {k: project(T[k], v) for k in ("gameday", "bettime")}
        checks[v] = untouched(now, cands[v], v)
        tun[v] = cell_measures(now, cands[v], TUNE, v == "C")
        print(v, json.dumps({m: (r["diff"], r["se"]) for m, r in tun[v].items()}), flush=True)
    res["untouched_checks"] = checks
    res["tuning"] = tun
    ok = [v for v in tun if all(m["diff"] < 0 for m in tun[v].values())]
    res["better_on_every_tuning_measure"] = ok
    if not ok:
        res["verdict"] = "No version better on every tuning measure: nothing carried to the holdout, nothing kept."
        pick = None
    else:
        pick = min(ok, key=lambda v: tun[v]["QB anytime Brier gameday"]["candidate"])
        if pick == "C" and "B" in ok:
            hit = hit_of(cands["B"]["gameday"])
            q = qb_rows(now["gameday"], TUNE)
            cb, cc = chance(cands["B"]["gameday"]), chance(cands["C"]["gameday"])
            d = _cmp((cb[q] - hit[q]) ** 2, (cc[q] - hit[q]) ** 2, now["gameday"]["game_id"].to_numpy()[q])
            res["tie_break_C_minus_B"] = d
            if -d["diff"] < d["se"]:
                pick = "B"
        res["chosen"] = pick
        c = cands[pick]
        res["holdout"] = cell_measures(now, c, HOLD, pick == "C")
        res["prices_2023_26"] = price_measures(now, c, pick == "C")
        ms = list(tun[pick].values()) + list(res["holdout"].values()) + list(res["prices_2023_26"].values())
        better = [m["diff"] < 0 for m in ms]
        se_ok = [(-m["diff"] >= m["se"]) for m in list(res["holdout"].values()) + list(res["prices_2023_26"].values())]
        res["better_on"] = f"{sum(better)} of {len(better)}"
        res["holdout_and_prices_gain_at_least_1_se"] = f"{sum(se_ok)} of {len(se_ok)}"
        res["kept"] = bool(all(better) and all(se_ok))
        res["verdict"] = ("Kept (provisional; holdout and prices were seen)." if res["kept"] else
                          "Better on every measure but a holdout or price gain is under 1 SE: a trade-off for Ryan." if all(better)
                          else "Mixed: a trade-off for Ryan, not kept by the rule.")
    if pick is None:     # the holdout is not read: tuning-only reports
        rep = min(tun, key=lambda v: tun[v]["QB anytime Brier gameday"]["candidate"])
        res["reported"] = {"version": rep, "by_starter_type_2014_18_bettime": report_buckets(now, cands[rep], TUNE)}
    else:
        c = cands[pick]
        res["reported"] = {"version": pick,
                           "2026_alone": cell_measures(now, c, (2026, 2026), pick == "C"),
                           "by_starter_type_2019_26_bettime": report_buckets(now, c, HOLD),
                           "by_starter_type_2014_18_bettime": report_buckets(now, c, TUNE),
                           "likeliest_list_2019_25": likeliest(now["bettime"], c["bettime"], (2019, 2025)),
                           "likeliest_list_2026": likeliest(now["bettime"], c["bettime"], (2026, 2026)),
                           "this_week_starters_bettime": this_week(now, c)}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in res if k not in ("reported", "sample_accounting")}, default=str)[:6000], flush=True)


if __name__ == "__main__":
    main()
