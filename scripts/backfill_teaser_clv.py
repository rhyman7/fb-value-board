#!/usr/bin/env python3
"""One-time correction (fix B3, Dec 5, 2026, Ryan's OK): fill closing line value on the Wong
teaser Recommended picks graded before the fix.

On data/recommended/nfl_results.csv, for each graded teaser row whose clv is empty and whose
every leg has a stored sharp close (market.closing_quotes, the same quotes the board's grading
reads), fill close_prob, clv and close_book (recommended.teaser_close: each teased leg's cover
chance at its closing spread through the key-number curve, joint chance at -120), and append
the legs to data/recommended/nfl_teaser_legs.csv. Nothing else changes: result and units are
not touched, and no results row is added or removed. A teaser with a leg that has no close
stays empty.

Prop unders need nothing: none of the 36 published picks' games has a closing prop snapshot.

    python scripts/backfill_teaser_clv.py          # dry run: prints what would change
    python scripts/backfill_teaser_clv.py --write
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflmodel import bets, data, recommended as R               # noqa: E402
from scripts.backfill_close_novig import nfl_close                # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    close, _ = nfl_close()
    games = data.load_games(refresh=False)
    season = int(games[games.played].season.max())
    dist = bets.fit_distribution(games, season)
    curve = lambda df: bets.curves(df, dist, "line")              # noqa: E731  (as pipeline.py passes it)

    picks = pd.read_csv(R.picks_path("nfl"), dtype=str)
    picks = picks[picks["track"] == "nfl_wong_teaser"].set_index("row_id")
    rp = R.results_path("nfl")
    res = pd.read_csv(rp, dtype={"row_id": str})
    for c in ("close_book",):
        res[c] = res[c].astype(object)
    lp = R.teaser_legs_path()
    have = set(pd.read_csv(lp, dtype=str)["row_id"]) if lp.exists() else set()
    legs_out, filled, no_close = [], 0, 0
    for i, r in res.iterrows():
        if r["row_id"] not in picks.index or pd.notna(r["clv"]) or r["result"] not in ("W", "L", "P"):
            continue
        p = picks.loc[r["row_id"]]
        tc = R.teaser_close(json.loads(p["legs"]), float(p["odds"]), close, curve)
        if tc is None:
            no_close += 1
            continue
        cv, legs = tc
        for k in ("close_prob", "clv", "close_book"):
            res.at[i, k] = cv[k]
        if r["row_id"] not in have:
            legs_out += [{"row_id": r["row_id"], **x} for x in legs]
        filled += 1
        print(f"  {p['pick']}: {r['result']}, close {cv['close_prob']:.3f}, CLV {cv['clv']:+.4f}; "
              + "; ".join(f"{x['team']} {x['line']:+g} closed {x['close_line']:+g} ({x['leg_close_prob']:.3f})" for x in legs))
    print(f"teasers filled {filled}, a leg with no close {no_close}; leg rows {len(legs_out)}")
    if args.write and filled:
        res.to_csv(rp, index=False)
        R._append(lp, legs_out, R.LEG_COLS)
        R.write("nfl")                                            # the page's nfl.js, with the new CLV


if __name__ == "__main__":
    main()
