"""Dec 15, 2026 (D13): run by rhyman7/kalshi-data's maker-fill.yml (score = yes); the raw batches live there.
Forward test of two Kalshi resting-order habits on games after Nov 30, 2026 (Ryan, Dec 2, 2026).

The rule was written before any December data was looked at, in the Project doc
`claude/plan-kalshi-resting-order-forward-test-2026-12-02.md`, and is repeated here. A measurement of betting
habits, not a model change: nothing here feeds the boards, the ledger, the alerts or the grades. No key, no
Odds API credits. Run it only after both fetches are in (experiments/kalshi_maker_fill.py --fetch-only into
experiments/out/kalshi_maker_fill/forward_1 and forward_2); it reads those folders and nothing else from Kalshi.

    python experiments/kalshi_habits_forward.py

Games: NFL and college football kicking off Dec 1, 2026 through Jan 10, 2027, finished. Posted price as on
Dec 1 (option A): the break-even cent against Pinnacle's no-vig chance, net of the maker fee, resting below
Kalshi's quote. Fills from Kalshi's hourly candles: certain (traded through), possible (traded at), none.

Pieces, each judged on its own:
  Piece 1  re-check and re-post: an order ends at the next stored change of the break-even cent for the same
           game, market, side and line, and the order at the new price takes over; otherwise it rests until
           kickoff. Compared with the same orders left until kickoff. An order with no whole hour before the
           next change counts as unfilled.
  Piece 2  post 2 cents below the break-even cent (only where that is 1c or more), left until kickoff.
           Compared with the order at the break-even cent at the same moment, left until kickoff.

Measures, per order posted (an unfilled order counts as zero; per $1 risked, net of the maker fee; candidate
minus comparison, paired, standard errors clustered by game):
  1 EV at Pinnacle's close, certain fills only      2 EV at Kalshi's last pregame price, certain fills only
  3 EV at Pinnacle's close, certain + possible      4 EV at Kalshi's last pregame price, certain + possible
  5 the candidate's own per-order EV at Pinnacle's close, certain + possible
Rule: a piece passes only if measures 1-4 each favour the candidate by at least 2 standard errors and measure 5
is above zero by at least 1 standard error. Anything else is reported as a trade-off or a fail. A pass is
provisional and is rechecked on the 2027 regular season.

Reported, not judged: fill shares and hours to fill by league, market and gap; realized return; the taker
comparison; NFL and college separately; college regular season against bowls and playoffs (kickoff on or after
Dec 14, 2026, ET); Piece 1's share of orders cut short and median window. Writes
experiments/out/kalshi_maker_fill/forward_result.json.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kalshi_maker_fill as K  # noqa: E402

BASE = K.OUT
PARTS = ("forward_1", "forward_2")
BET = ["event_id", "market", "side", "line"]
BOWLS_FROM = int(pd.Timestamp("2026-12-14", tz="America/New_York").timestamp())
MEASURES = [("pin", "mk_ev_pclose", ("certain",)), ("kal", "mk_ev_kclose", ("certain",)),
            ("pin", "mk_ev_pclose", ("certain", "possible")), ("kal", "mk_ev_kclose", ("certain", "possible"))]


def load():
    rows, cand, summ = [], {}, {}
    for p in PARTS:
        d = BASE / p
        rows.append(pd.read_csv(d / "rows_unscored.csv.gz"))
        cand.update(json.loads(gzip.open(d / "candles.json.gz", "rt").read()))
        summ[p] = json.loads((d / "summary.json").read_text())
    r = pd.concat(rows, ignore_index=True).drop_duplicates(["event_id", "market", "side", "line", "t0", "post"])
    r["line"] = r["line"].fillna(0.0)
    return r.reset_index(drop=True), cand, summ


def per_order(d: pd.DataFrame, col: str, states) -> pd.Series:
    """EV per order posted: the column where the order filled, 0 where it did not; NaN where it filled but the
    closing price is missing (dropped from that measure)."""
    hit = d["fill"].isin(states)
    return pd.Series(np.where(hit, d[col], 0.0), index=d.index).where(~(hit & d[col].isna()))


def paired(cand_d, comp_d, col, states):
    a, b = per_order(cand_d, col, states), per_order(comp_d, col, states)
    ok = a.notna() & b.notna()
    return K.mean_se((a - b)[ok], cand_d["event_id"][ok])


def judge(cand_d, comp_d):
    out, ok = {}, True
    for i, (nm, col, st) in enumerate(MEASURES, 1):
        m = paired(cand_d, comp_d, col, st)
        out[f"m{i}_{nm}_{'+'.join(st)}"] = m
        ok &= bool(m and m["se"] and m["mean"] >= 2 * m["se"])
    own = K.mean_se(per_order(cand_d, "mk_ev_pclose", ("certain", "possible")), cand_d["event_id"])
    out["m5_own_pin_certain+possible"] = own
    ok &= bool(own and own["se"] and own["mean"] >= own["se"])
    out["passes"] = ok
    return out


def shares(d):
    return {s: round(float((d["fill"] == s).mean()), 4) for s in ("certain", "possible", "none")} | {"orders": int(len(d)), "games": int(d["event_id"].nunique())}


def realized(d):
    return {tag: K.mean_se(per_order(d, "mk_ret", st), d["event_id"]) for tag, st in (("certain", ("certain",)), ("certain+possible", ("certain", "possible")))}


def main() -> int:
    all_rows, cand, summ = load()
    rows = all_rows[all_rows["ticker"].notna()].copy()
    base = K.fills(rows, cand)
    base = base[base["fill"].notna()].copy()                    # at least one whole hour before kickoff

    # Piece 1: the window ends at the next row for the same bet (a new break-even cent), or kickoff
    a = rows.sort_values(BET + ["t0"]).copy()
    a["end"] = a.groupby(BET)["t0"].shift(-1).fillna(a["tk"]).clip(upper=a["tk"])
    fa = K.fills(a.assign(tk=a["end"]), cand)[["fill", "window_hours"]]
    p1 = base.copy()
    p1["fill"] = fa.loc[p1.index, "fill"].fillna("none")        # no whole hour before the next change: unfilled
    p1["window_hours"] = fa.loc[p1.index, "window_hours"]
    cut = (a.loc[p1.index, "end"] < a.loc[p1.index, "tk"])

    # Piece 2: two cents below the break-even cent, same posting moments, left until kickoff
    r2 = rows.loc[base.index]
    r2 = r2[r2["post"] - 2 >= 1].copy()
    r2["post"] = r2["post"] - 2
    r2["gap"] = r2["ask"] - r2["post"]
    p2 = K.fills(r2, cand)
    comp2 = base.loc[p2.index]

    res = {"rule": "claude/plan-kalshi-resting-order-forward-test-2026-12-02.md",
           "fetch": {p: {k: s.get(k) for k in ("run_utc", "window", "fetch", "rows_accounting", "matching")} for p, s in summ.items()},
           "accounting": K.accounting(K.fills(all_rows, cand)),
           "piece1_recheck_and_repost": judge(p1, base),
           "piece2_two_cents_below": judge(p2, comp2)}
    res["piece1_recheck_and_repost"].update(share_cut_short=round(float(cut.mean()), 3),
                                            median_window_hours={"piece": float(p1["window_hours"].median()), "comparison": float(base["window_hours"].median())})
    rep = {}
    for name, d in (("comparison_leave_until_kickoff", base), ("piece1", p1), ("piece2", p2)):
        rep[name] = {"all": shares(d), "realized_per_order": realized(d)}
        for lg, g in d.groupby("league"):
            rep[name][lg] = shares(g)
        cfb = d[d["league"] == "cfb"]
        rep[name]["cfb_regular_season"] = shares(cfb[cfb["tk"] < BOWLS_FROM])
        rep[name]["cfb_bowls_and_playoffs"] = shares(cfb[cfb["tk"] >= BOWLS_FROM])
    rep["by_league_market_gap_and_taker"] = K.analyse(base)
    res["reported_not_judged"] = rep
    (BASE / "forward_result.json").write_text(json.dumps(res, indent=1, default=str))
    for k in ("piece1_recheck_and_repost", "piece2_two_cents_below"):
        print(k, json.dumps(res[k], default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
