"""One-off (fix G7, Dec 16, 2026): correct the NFL prop record for three grading faults.

    python scripts/regrade_g7.py            # dry run: prints the before-and-after, writes nothing
    python scripts/regrade_g7.py --write    # after Ryan's OK

data/props/prop_results.csv is append-only; this is a sanctioned correction to it, like
scripts/regrade_kneels.py. For each graded row:
- pass attempts: `actual` becomes the official count, spikes included (players_data.SETTLE_EXTRA);
- anytime TD: `actual` counts return and fumble-recovery touchdowns too; a player whose only
  touchdown was one of those, graded void or as a 0 before, is now graded on it;
- alternate rungs whose CLV was carried from an arbitrary closing rung (`clv_note` "line moved
  to ..."): the close columns are blanked and the note says "no close at this rung", as
  proplog.grade_row now does.
`result` and `profit_flat` follow from `actual`. Every other row keeps its text exactly. Safe to
run again.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import odds as O, proplog as PL  # noqa: E402

CLOSE = ["close_line", "close_price", "close_fair", "clv_fair", "clv_ev"]


def summary(res: pd.DataFrame, log: pd.DataFrame) -> dict:
    x = res.merge(log[["row_id", "stat", "market"]], on="row_id", how="left")
    g = x[x["result"].isin(["win", "loss", "push"])]
    out = {"graded": len(g), "void": int((x["result"] == "void").sum()),
           "roi_flat": round(float(pd.to_numeric(g["profit_flat"]).mean()) * 100, 2),
           "clv_n": int(pd.to_numeric(g["clv_ev"], errors="coerce").notna().sum()),
           "clv_ev": round(float(pd.to_numeric(g["clv_ev"], errors="coerce").mean()) * 100, 2)}
    for st in ("pass_att", "anytime_td"):
        y = g[g["stat"] == st]
        out[st] = f"{len(y)} graded, {int((y['result'] == 'win').sum())}-{int((y['result'] == 'loss').sum())}, " \
                  f"ROI {pd.to_numeric(y['profit_flat']).mean() * 100:+.2f}%"
    alt = g[g["market"].astype(str).str.endswith("_alternate")]
    a = pd.to_numeric(alt["clv_ev"], errors="coerce")
    out["alternates"] = f"{len(alt)} graded, CLV on {int(a.notna().sum())}, mean {a.mean() * 100:+.2f}%"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    log = pd.read_csv(PL.LOG, low_memory=False, dtype={"player_id": str})
    lg = log.drop_duplicates("row_id").set_index("row_id")
    with PL.RESULTS.open(newline="") as f:
        rd = csv.DictReader(f)
        cols, rows = rd.fieldnames, list(rd)
    before = summary(pd.DataFrame(rows), log)
    st = PL.Settle(lg["season"].dropna().astype(int).unique())
    n_val = n_flip = n_clv = n_unvoid = 0
    for r in rows:
        if r["row_id"] not in lg.index:
            continue
        g = lg.loc[r["row_id"]]
        if g["stat"] in PL.SETTLE_EXTRA and r["result"] in ("win", "loss", "push", "void"):
            pid = str(g["player_id"])
            if r["result"] == "void":
                # graded void because he had no box-score line; a return / fumble-recovery TD means he played
                if not (g["stat"] == "anytime_td" and (g["game_id"], pid) in st.extra.index
                        and st.extra.loc[(g["game_id"], pid), "other_td"] > 0):
                    continue
            y = st.value(g["game_id"], pid, g["stat"])
            old = float(r["actual"]) if r["actual"] not in ("", None) else None
            if old is None or y != old:
                line, dec = float(g["line"]), float(O.american_to_decimal(g["price"]))
                win = y > line if g["side"] == "over" else y < line
                res = "push" if y == line else ("win" if win else "loss")
                if res != r["result"]:
                    n_flip += 1
                    print(f"  week {int(PL.game_week(g['game_id'], g['week']))} {g['player']} {g['market']} {g['side']} {line}: "
                          f"{r['actual'] or '-'} -> {y:g}, {r['result']} -> {res}")
                n_unvoid += r["result"] == "void"
                r["actual"], r["result"] = str(y), res
                r["profit_flat"] = str(0.0 if res == "push" else (round(dec - 1, 5) if win else -1.0))
                n_val += 1
        if str(g["market"]).endswith("_alternate") and str(r.get("clv_note", "")).startswith("line moved"):
            for c in CLOSE:
                r[c] = ""
            r["clv_note"] = "no close at this rung"
            n_clv += 1
    after = summary(pd.DataFrame(rows), log)
    print(f"\n{n_val} actuals corrected ({n_unvoid} were void), {n_flip} results changed; {n_clv} alternate CLVs blanked")
    print("before:", before)
    print("after: ", after)
    if a.write:
        with PL.RESULTS.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print("written")


if __name__ == "__main__":
    main()
