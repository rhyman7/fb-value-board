"""Pre-set test, stage 1 (Dec 1, 2026): a QB rushing-TD last step that keeps the spread between quarterbacks.

    PFF_DATA_DIR=<pff-data clone> python experiments/qb_rush_td_spread_test.py

Rule written and approved before the run (Project doc claude/plan-qb-rush-td-spread-test-2026-12-01.md;
Ryan approved Dec 1, 2026, 15:13 ET). Follows experiments/qb_rush_td_test.py (Dec 1, not kept: its linear
last step on (chain, form) pulled every starter toward the average starter).

Every season 2013 to 2026 week 12 has been looked at for this question, so this stage is a SCREEN on
seen seasons: it can only reject. The decision is stage 2, in January, on NFL games kicked off after
Nov 30, 2026 (January recheck row in claude/january-recheck-additions-nov20.md).

The projected starter only (QB, att_share > 0.5); teammates and every other stat exactly as now.
chain = the Dec 1 version A chain: team rushing TDs x his red-zone weight from carries_qp (per-start
carries), over the team's weights with his swapped in. form = his decayed per-start rushing TDs
(rush_td_st_sum / start_sum), the chain where start_sum < 0.3. Fitted walk-forward inside the board's own
loop (players.walk_forward, copied below with one hook), on projected starters who started in the same
fitting seasons as the board's last steps.
  D  rush_td = k x chain,  k = sum(actual) / sum(chain)
  E  log rush_td = a + b log(chain + 0.01) + c log(form + 0.01), Poisson ML (PoissonRegressor, alpha 0)
  F  rush_td = (rush_td_st_sum + m k chain) / (start_sum + m), k as D, m from {1,2,4,8,16,32} by Poisson
     log-likelihood
Measures (10): QB anytime-TD Brier and QB rushing-TD RMSE, game-day and bet-time, on 2014-18 (4) and on
  2019 to 2026 week 12 (4); Brier at DK/FD anytime prices 2023 to 2026 week 12, close with game-day and
  pricing snapshot with bet-time (2).
Rule: a version goes forward only if better than current on all 10 (no SE bar: these seasons cannot
  confirm). Tie-break: lowest game-day 2014-18 QB Brier. One version goes forward, frozen. None: closed,
  and January reports only.
Reported: Murphy decomposition for every Brier; projected-carry buckets (0-2 ... 8+) and Allen/Hurts.

Writes experiments/out/qb_rush_td_spread_test.json.
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import qb_rush_td_test as Q  # noqa: E402  (patches players.raw_projection; MODE "A" adds rush_td_qp only)
from nflmodel import config as C, players as PL  # noqa: E402

OUT = HERE / "out" / "qb_rush_td_spread_test.json"
TUNE, SEEN, PRICES = (2014, 2018), (2019, 2026), (2023, 2026)
VERSIONS = ("D", "E", "F")
GRID = (1, 2, 4, 8, 16, 32)
FITS = {}
KEY = {"k": None}


def _form(x):
    st = x["start_sum"].to_numpy(float)
    f = x["rush_td_st_sum"].to_numpy(float) / np.where(st > 0.3, st, np.nan)
    return np.where(np.isnan(f), x["rush_td_qp"].to_numpy(float), f)


def _pll(y, mu):
    mu = np.clip(mu, 1e-6, None)
    return float((y * np.log(mu) - mu).sum())


def hook(qb_fit, cur, qb_cur, s):
    fit = qb_fit[qb_fit["rush_td_qp"].notna()]
    y = fit["rush_td"].fillna(0).to_numpy(float)
    ch_f, ch_c = fit["rush_td_qp"].to_numpy(float), cur["rush_td_qp"].to_numpy(float)[qb_cur]
    k = float(y.sum() / ch_f.sum())
    fo_f, fo_c = _form(fit), _form(cur)[qb_cur]
    out = {"D": k * ch_c}
    Xf = np.column_stack([np.log(ch_f + 0.01), np.log(fo_f + 0.01)])
    pr = PoissonRegressor(alpha=0.0, max_iter=1000).fit(Xf, y)
    out["E"] = pr.predict(np.column_stack([np.log(ch_c + 0.01), np.log(fo_c + 0.01)]))
    sf, nf = fit["rush_td_st_sum"].fillna(0).to_numpy(float), fit["start_sum"].fillna(0).to_numpy(float)
    ll = {m: _pll(y, (sf + m * k * ch_f) / (nf + m)) for m in GRID}
    m = max(ll, key=ll.get)
    sc, nc = cur["rush_td_st_sum"].fillna(0).to_numpy(float)[qb_cur], cur["start_sum"].fillna(0).to_numpy(float)[qb_cur]
    out["F"] = (sc + m * k * ch_c) / (nc + m)
    FITS.setdefault(KEY["k"], {})[int(s)] = {"rows": int(len(fit)), "k": round(k, 4), "E_coef": [round(float(pr.intercept_), 4)] + [round(float(c), 4) for c in pr.coef_],
                    "F_m": m}
    for v in VERSIONS:
        col = np.full(len(cur), np.nan)
        col[qb_cur] = np.clip(out[v], 0, None)
        cur["rush_td_proj_" + v] = col


def wf(table: pd.DataFrame, first_test: int) -> pd.DataFrame:
    """players.walk_forward as it stands (Dec 1, 2026), with the hook after the board's last steps."""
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
        hist = PL.raw_projection(table[(table["season"] < s) & (table["season"] >= max(first_test - 1, s - 6))], att, car)
        hist = hist[hist["played"].astype(bool) & (hist["active"] == 1)]
        cur = PL.raw_projection(table[table["season"] == s], att, car)
        qb_fit = hist[(hist["att_share"] > 0.5) & (hist["started"] == 1)]
        qb_cur = ((cur["group"] == "QB") & (cur["att_share"] > 0.5)).to_numpy()
        for stat in PL.STATS:
            h = qb_fit if stat in PL.PASS_STATS else hist
            m = PL.Lin(1.0).fit(PL.calib_X(h, stat), h[stat].to_numpy(float))
            X = PL.calib_X(cur, stat)
            none = (X[:, 0] == 0) & (X[:, 1] == 0)
            cur[stat + "_proj"] = np.where(none, 0.0, np.clip(m.predict(X), 0, None))
            if stat in PL.QB_RUSH and "car_share_qbst" in cur and qb_cur.any() and len(qb_fit) >= 200:
                mq = PL.Lin(1.0).fit(PL.calib_X(qb_fit, stat, per_start=True), qb_fit[stat].to_numpy(float))
                Xq = PL.calib_X(cur, stat, per_start=True)
                cur.loc[cur.index[qb_cur], stat + "_proj"] = np.clip(mq.predict(Xq[qb_cur]), 0, None)
        if qb_cur.any() and len(qb_fit) >= 200:
            hook(qb_fit, cur, qb_cur, s)
        else:
            for v in VERSIONS:
                cur["rush_td_proj_" + v] = np.nan
        out.append(cur)
    return pd.concat(out, ignore_index=True)


def main():
    T = pickle.load(open(Q.TABLES, "rb"))
    now, cands = {}, {v: {} for v in VERSIONS}
    Q.MODE["v"] = "A"          # adds rush_td_qp (the per-start chain) and changes nothing else
    try:
        for k in ("gameday", "bettime"):
            KEY["k"] = k
            t = Q.add_per_start_td(T[k].assign(player_id=T[k]["player_id"].astype(str)))
            p = wf(t, C.FIRST_TEST_SEASON).reset_index(drop=True)
            base = PL.walk_forward(t, first_test=C.FIRST_TEST_SEASON).reset_index(drop=True)   # the board's own loop
            assert (base[["game_id", "player_id"]].to_numpy() == p[["game_id", "player_id"]].to_numpy()).all()
            gap = max(float(np.nanmax(np.abs(base[s + "_proj"].to_numpy(float) - p[s + "_proj"].to_numpy(float)))) for s in PL.STATS)
            assert gap == 0.0, f"copied walk_forward differs from players.walk_forward ({gap})"
            now[k] = p
            for v in VERSIONS:
                c = p.copy()
                c["rush_td_proj"] = c["rush_td_proj_" + v].fillna(c["rush_td_proj"])
                cands[v][k] = c
            print(k, "done", flush=True)
    finally:
        Q.MODE["v"] = None
    res = {"sample_accounting": Q.accounting(now)}
    res["fits_by_season"] = FITS
    checks, scr = {}, {}
    for v in VERSIONS:
        checks[v] = Q.untouched(now, cands[v], "A")
        m = {}
        for lab, per in (("2014-18", TUNE), ("2019-26wk12", SEEN)):
            for name, r in Q.cell_measures(now, cands[v], per, False).items():
                m[f"{name} {lab}"] = r
        m.update(Q.price_measures(now, cands[v], False))
        scr[v] = m
        print(v, json.dumps({n: (r["diff"], r["se"]) for n, r in m.items()}), flush=True)
    res["untouched_checks"] = checks
    res["screen"] = scr
    ok = [v for v in VERSIONS if all(r["diff"] < 0 for r in scr[v].values())]
    res["better_on_all_10"] = ok
    res["count_better"] = {v: f"{sum(r['diff'] < 0 for r in scr[v].values())} of {len(scr[v])}" for v in VERSIONS}
    if ok:
        pick = min(ok, key=lambda v: scr[v]["QB anytime Brier gameday 2014-18"]["candidate"])
        res["forward_to_january"] = pick
        res["verdict"] = f"Version {pick} passes the screen and goes to the January stage, frozen. Nothing kept or applied."
    else:
        res["forward_to_january"] = None
        res["verdict"] = "No version better on all 10 screen measures: closed. January reports only."
    res["reported_buckets"] = {v: {"2014-18": Q.report_buckets(now, cands[v], TUNE), "2019-26wk12": Q.report_buckets(now, cands[v], SEEN)}
                               for v in VERSIONS}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(res["verdict"], res["count_better"], flush=True)


if __name__ == "__main__":
    main()
