"""NFL sack props: a clean read on 2026 closing prices (pre-set rule, Dec 29, 2026).

    PFF_DATA_DIR=../pff-data SACK_STATS_DIR=../sackdata python experiments/sack_props_2026_read.py

Plan (saved before any 2026 sack price was pulled): Project doc
claude/plan-sack-props-2026-clean-read-2026-12-29.md. Nothing on the boards, the model, the
stakes or the scheduled tasks changes. PFF rows are read from the private checkout; only scores
are saved.

RULE (fixed; nothing is chosen from 2026)
  Model   B from experiments/sack_pressure_check.py, as in sack_props_price_test.py, fitted on
          2017-2025 only.
  Bet     at the CLOSING snapshot, any posted side whose expected value at the model's chance
          is 5% or more, at the better price of DraftKings and FanDuel for the same line and
          side. Flat stake. One bet per player, game and side.
  Games   2026 regular season, every week with PFF pass-rush data and official sacks on hand.

MEASURE  return at the closing price, SE clustered by game. Passes only if it is above zero by
  1 SE on 100+ bets. Under 100 bets is too small to judge; above zero under 1 SE is a trade-off.

Reported, not judged: by side and book; the same rule at the pricing snapshot with its price
move; every posted over and every DraftKings under 0.25 at the close; Brier of B, S and the
books' raw over price; the same bets picked with S.

Writes experiments/out/sack_props_2026_read.json (scores only).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import sack_props_price_test as T  # noqa: E402
from nflmodel import odds as O  # noqa: E402

SEASON, THRESHOLD, MIN_BETS = 2026, 0.05, 100


def _view(b) -> dict:
    if b.empty:
        return {"bets": 0}
    w, l, p = int((b.res > 0).sum()), int((b.res < 0).sum()), int((b.res == 0).sum())
    return {"bets": len(b), "record": f"{w}-{l}-{p}", "return": T._stat(b["profit"], b["game"]),
            "avg_price_decimal": round(float(O.american_to_decimal(b["price"].to_numpy(float)).mean()), 3)}


def main():
    T.TUNING, T.HOLDOUT = [], [SEASON]
    rows = T.model_rows()
    fl, cl, acct = T.build([SEASON], rows)
    acct[0]["model_weeks"] = [int(rows["week"].min()), int(rows["week"].max())]
    acct[0]["close_sides_in_playoff_or_unmodelled_weeks"] = int((cl["week"] > rows["week"].max()).sum())
    b = T.bets(cl, cl, "B", THRESHOLD)
    r = _view(b)
    st = r.get("return") or {}
    if r["bets"] < MIN_BETS:
        verdict = "too small to judge"
    elif st["mean"] - st["se"] > 0:
        verdict = "pass"
    elif st["mean"] > 0:
        verdict = "trade-off: above zero, under 1 SE"
    else:
        verdict = "not kept"
    rep = {"season": SEASON, "threshold": THRESHOLD, "accounting": acct, "judged": r, "verdict": verdict,
           "by_side": {s: _view(g) for s, g in b.groupby("side")} if len(b) else {},
           "by_side_line": {f"{s} {ln}": _view(g) for (s, ln), g in b.groupby(["side", "line"])} if len(b) else {},
           "by_book": {s: _view(g) for s, g in b.groupby("book")} if len(b) else {},
           "by_week_half": {k: _view(g) for k, g in b.groupby(np.where(b["week"] <= 8, "weeks 1-8", "weeks 9 on"))} if len(b) else {},
           "picked_with_S": _view(T.bets(cl, cl, "S", THRESHOLD)),
           "pricing_snapshot_rule": T.version_table(fl, cl)[str(THRESHOLD)] if len(fl) else {"bets": 0},
           "books_vs_model_close": T.books_vs_model(cl), "books_vs_model_flag": T.books_vs_model(fl) if len(fl) else {}}
    u = cl[(cl["side"] == "under") & cl["gsis"].notna() & np.isclose(cl["line"], 0.25) & (cl["book"] == "draftkings")].copy()
    if len(u):
        res = T.settle(u)
        dec = O.american_to_decimal(u["price"].to_numpy(float))
        rep["every_dk_under_025_close"] = {"return": T._stat(np.where(res > 0, dec - 1, -1.0), u["game"].to_numpy()),
                                           "hit_rate": round(float((res > 0).mean()), 4),
                                           "mean_implied": round(float(O.implied_prob(u["price"].to_numpy(float)).mean()), 4)}
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "sack_props_2026_read.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
