"""Pre-set test: one book's low rungs priced off the other book's main line, NFL yardage (Dec 3, 2026).

    python experiments/cross_book_low_rungs_test.py tuning      # 2025
    python experiments/cross_book_low_rungs_test.py holdout     # 2026 weeks 8-13, only after tuning passes

Rule written before running (Project doc claude/plan-cross-book-low-rungs-test-2026-12-03.md). Follows
experiments/cross_book_props_test.py Part R, whose one-bet-per-player rule let long shots crowd out the
low rungs. No model projection goes in; nothing is fitted (the gamma spread frozen on Nov 19, 2026 from
2023-24 main lines is reused: experiments/out/cross_book_spread_frozen.json).

A candidate: a DraftKings or FanDuel alternate over rung for passing, rushing or receiving yards whose
line is below the OTHER book's two-sided main line and whose price is -100 to -499.
Reference chance: the other book's main line, power-method fair chance, carried to the rung through the
curve. Bet when the reference gives +3% or more at the posted price; one bet per player and stat (the
highest value); flat stake.
Measures (4): return per $1 and the price move to the close (bet decimal / the same book's closing decimal
for the same rung - 1), on 2025 (tuning) and on 2026 weeks 8-13 from the live prop log (holdout).
Rule: tuning return or price move at or below zero -> stop, the holdout is not read. All four above zero ->
a tracked tag, no stake. Staked candidate only at 30+ holdout bets with both above zero by 2 SE.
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
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import book_consistency_common as K  # noqa: E402
import cross_book_props_test as X  # noqa: E402
from nflmodel import config as C, odds as O  # noqa: E402

OUT = HERE / "out" / "cross_book_low_rungs_test.json"
SHAPE = json.loads((HERE / "out" / "cross_book_spread_frozen.json").read_text())["shape"]
EV_FLAG = 0.03
LO, HI = 1 + 100 / 499, 2.0            # decimal prices of -499 and -100


def candidates(alt: pd.DataFrame, mains: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """alt: over rungs with y (result); mains: two-sided main lines with p_over. Returns candidates and counts."""
    acct = {"rungs_with_a_result": int(len(alt))}
    b = mains[["game_id", "nname", "stat", "book", "line", "p_over"]].rename(columns={"book": "book_b", "line": "line_b", "p_over": "p_b"})
    a = alt.merge(b, on=["game_id", "nname", "stat"])
    a = a[a["book"] != a["book_b"]].copy()
    acct["with_the_other_books_main_line"] = int(len(a))
    a = a[a["line"] < a["line_b"]].copy()
    acct["below_it"] = int(len(a))
    a["dec"] = K.dec(a["price"])
    a["p_ref"] = np.nan
    for st in X.STATS:
        k = (a["stat"] == st).to_numpy()
        if k.any():
            a.loc[k, "p_ref"] = X.ref_over(a.loc[k, "line"], a.loc[k, "line_b"], a.loc[k, "p_b"], SHAPE[st])
    a["ev"] = a["p_ref"] * a["dec"] - 1
    a["win"] = np.where(a["y"] == a["line"], np.nan, (a["y"] > a["line"]).astype(float))
    a["profit"] = np.where(a["win"].isna(), 0.0, np.where(a["win"] == 1, a["dec"] - 1, -1.0))
    a["depth"] = a["line"] / a["line_b"]
    a["in_range"] = a["dec"].between(LO, HI)
    acct["in_the_price_range"] = int(a["in_range"].sum())
    return a, acct


def pick(a: pd.DataFrame) -> pd.DataFrame:
    return a[a["ev"] >= EV_FLAG].sort_values("ev", ascending=False).drop_duplicates(["game_id", "nname", "stat"])


def summ(f: pd.DataFrame, cuts: bool = True) -> dict:
    if f.empty:
        return {"bets": 0}
    w = f["win"].dropna()
    o = {"bets": int(len(f)), "games": int(f["game_id"].nunique()), "record": f"{int((w == 1).sum())}-{int((w == 0).sum())}",
         "return": K.mean_se(f["profit"], f["game_id"]), "avg_price_decimal": round(float(f["dec"].mean()), 3),
         "said": round(float(f["p_ref"].mean()), 4), "books_implied": round(float((1 / f["dec"]).mean()), 4), "cleared": round(float((w == 1).mean()), 4)}
    c = f.dropna(subset=["dec_close"]) if "dec_close" in f else f.iloc[0:0]
    o["price_move_to_close"] = K.mean_se(c["dec"] / c["dec_close"] - 1, c["game_id"]) if len(c) else {"n": 0}
    o["bets_with_a_closing_price"] = int(len(c))
    o["boost_25pct_return"] = K.mean_se(np.where(f["win"] == 1, 1.25 * (f["dec"] - 1), np.where(f["win"].isna(), 0.0, -1.0)), f["game_id"])
    if cuts:
        o["by_stat"] = {s: summ(f[f["stat"] == s], False) for s in X.STATS}
        o["by_book"] = {s: summ(f[f["book"] == s], False) for s in K.BOOKS}
        o["by_depth"] = {n: summ(f[(f["depth"] >= lo) & (f["depth"] < hi)], False) for n, (lo, hi) in {"under 60% of the main line": (0, 0.6), "60-80%": (0.6, 0.8), "80%+": (0.8, 9)}.items()}
    return o


def score(a: pd.DataFrame, acct: dict) -> dict:
    rng = a[a["in_range"]]
    f = pick(rng)
    acct["flagged_rungs"] = int((rng["ev"] >= EV_FLAG).sum())
    acct["bets_one_per_player_and_stat"] = int(len(f))
    rest = rng[rng["ev"] < EV_FLAG].sort_values("ev", ascending=False).drop_duplicates(["game_id", "nname", "stat"])
    return {"accounting": acct, "rule": summ(f), "not_flagged_same_range_best_per_player": summ(rest, False), "rule_without_the_price_range": summ(pick(a), False)}


def tuning() -> dict:
    alt = K.with_results(K.alts(2025, "flag"), 2025)
    raw = len(K.alts(2025, "flag"))
    a, acct = candidates(alt, K.with_results(K.mains(2025, "flag"), 2025))
    acct = {"rungs_in": int(raw), **acct}
    close = K.alts(2025, "close")[["game_id", "nname", "stat", "book", "line", "price"]].rename(columns={"price": "close_price"})
    a = a.merge(close, on=["game_id", "nname", "stat", "book", "line"], how="left")
    a["dec_close"] = np.where(a["close_price"].notna(), K.dec(a["close_price"].fillna(-110)), np.nan)
    return score(a, acct)


def log_2026(weeks=range(8, 14)) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Rungs (flag, with results), main lines (flag) and closing rung prices from the live prop log."""
    log = pd.read_csv(_prop_log(C.DATA / "props" / "prop_log.csv"), low_memory=False)
    log = log[log["week"].isin(list(weeks)) & log["stat"].isin(X.STATS)]
    # the log files the next week's early games under the current board week: keep games whose own id is in range
    log = log[log["game_id"].str.slice(5, 7).astype(int).isin(list(weeks))]
    res = pd.read_csv(C.DATA / "props" / "prop_results.csv", low_memory=False).drop_duplicates("row_id", keep="last")
    main = log[(log["snapshot"] == "flag") & log["market"].isin(K.MAIN) & (log["side"] == "over")].sort_values("time").drop_duplicates(["game_id", "player_id", "stat", "line"], keep="last")
    rows = []
    for r in main.itertuples(index=False):
        for bk, pr in json.loads(r.books).items():
            if bk in K.BOOKS and len(pr) == 2 and pr[0] is not None and pr[1] is not None:
                rows.append({"game_id": r.game_id, "nname": r.player_id, "stat": r.stat, "book": bk, "line": float(r.line), "over": float(pr[0]), "under": float(pr[1])})
    m = pd.DataFrame(rows)
    m["p_over"] = O.no_vig_power(m["over"].to_numpy(), m["under"].to_numpy())[0]
    m = m.assign(d=(m["p_over"] - 0.5).abs()).sort_values("d").drop_duplicates(["game_id", "nname", "stat", "book"]).drop(columns="d")
    alt = log[log["market"].isin(K.ALT) & (log["side"] == "over") & log["book"].isin(K.BOOKS)]
    f = alt[alt["snapshot"] == "flag"].sort_values("time").drop_duplicates(["game_id", "player_id", "stat", "book", "line"], keep="last")
    raw = len(f)
    f = f.merge(res[["row_id", "result", "actual"]], on="row_id", how="inner")
    f = f[f["result"].isin(["win", "loss", "push"]) & f["actual"].notna()]
    f = f.rename(columns={"player_id": "nname", "actual": "y"})[["game_id", "nname", "stat", "book", "line", "price", "y"]]
    c = alt[alt["snapshot"] == "close"].sort_values("time").drop_duplicates(["game_id", "player_id", "stat", "book", "line"], keep="last")
    c = c.rename(columns={"player_id": "nname", "price": "close_price"})[["game_id", "nname", "stat", "book", "line", "close_price"]]
    return f, m, c, raw


def holdout() -> dict:
    f, m, c, raw = log_2026()
    a, acct = candidates(f, m)
    acct = {"rungs_in": int(raw), **acct}
    a = a.merge(c, on=["game_id", "nname", "stat", "book", "line"], how="left")
    a["dec_close"] = np.where(a["close_price"].notna(), K.dec(a["close_price"].fillna(-110)), np.nan)
    return score(a, acct)


if __name__ == "__main__":
    stage = sys.argv[1]
    res = json.loads(OUT.read_text()) if OUT.exists() else {"plan": "claude/plan-cross-book-low-rungs-test-2026-12-03.md"}
    if stage == "tuning":
        res["tuning_2025"] = tuning()
        t = res["tuning_2025"]["rule"]
        ok = t.get("bets", 0) > 0 and t["return"]["mean"] > 0 and t["price_move_to_close"].get("mean", -1) > 0
        res["tuning_passes"] = bool(ok)
        res["verdict"] = "Tuning passes: the holdout (2026 weeks 8-13) is scored once week 13 is graded." if ok else "Not a strategy: tuning return or price move at or below zero. The holdout is not read."
    elif stage == "holdout":
        if not res.get("tuning_passes"):
            sys.exit("tuning did not pass: the holdout is not read")
        res["holdout_2026_weeks_8_13"] = holdout()
        t, h = res["tuning_2025"]["rule"], res["holdout_2026_weeks_8_13"]["rule"]
        four = h.get("bets", 0) > 0 and h["return"]["mean"] > 0 and h["price_move_to_close"].get("mean", -1) > 0
        staked = four and h["bets"] >= 30 and h["return"]["mean"] >= 2 * h["return"]["se"] and h["price_move_to_close"]["mean"] >= 2 * h["price_move_to_close"]["se"]
        res["verdict"] = ("All four above zero and the holdout clears the staking bar: a staked candidate for Ryan." if staked else
                          "All four above zero: a tracked tag, no stake." if four else "Not a strategy: the holdout return or price move is at or below zero.")
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(res["verdict"])
