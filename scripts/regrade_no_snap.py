"""One-off (Dec 4, 2026; fix B1): void the props already graded for players who never took a snap.

    python scripts/regrade_no_snap.py            # print what would change
    python scripts/regrade_no_snap.py --write    # change data/props/prop_results.csv

data/props/prop_results.csv is append-only; this is its second sanctioned correction (the first is
scripts/regrade_kneels.py). Before Dec 4, 2026 `proplog.grade` graded any player marked active as a
zero when he had no box-score line, even if he never got on the field; DraftKings and FanDuel void
those props (FanDuel: void "only when a player does not play a snap"). A player who took only
special-teams snaps did play, and his zeros stand. The rule is `proplog.no_stats_status`, the one
the grader now uses. For each graded row it returns 'void' for, `result` becomes void, `actual`
blank, `profit_flat` 0 and the closing-line columns blank (a void row carries none). Nothing else in
the file changes. Safe to run again: rows already void are left alone.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import proplog as PL  # noqa: E402

CLOSE_COLS = ("close_line", "close_price", "close_fair", "clv_fair", "clv_ev", "clv_note")


def main(write: bool = False) -> int:
    log = PL.read_log()
    log = log[log["snapshot"] == "flag"].drop_duplicates("row_id").set_index("row_id")
    with PL.RESULTS.open(newline="") as f:
        rd = csv.DictReader(f)
        cols, rows = rd.fieldnames, list(rd)
    pg, _ = PL.outcomes(sorted(log["season"].dropna().astype(int).unique()))
    box = set(zip(pg["game_id"], pg["player_id"])) if len(pg) else set()
    snaps = PL.snap_info(sorted(log["season"].dropna().astype(int).unique()))
    changed, who = 0, {}
    for r in rows:
        if r["result"] not in ("win", "loss", "push") or r["row_id"] not in log.index:
            continue
        g = log.loc[r["row_id"]].to_dict()
        if (g["game_id"], str(g["player_id"])) in box:
            continue
        if PL.no_stats_status(g, snaps) != "void":
            continue
        who.setdefault((int(g["week"]), g["player"], g["team"]), []).append(r["result"])
        r["actual"], r["result"], r["profit_flat"] = "", "void", "0.0"
        for c in CLOSE_COLS:
            if c in r:
                r[c] = ""
        changed += 1
    for (wk, player, team), res in sorted(who.items()):
        print(f"  week {wk} {player} ({team}): {len(res)} rows "
              f"({res.count('win')} wins, {res.count('loss')} losses, {res.count('push')} pushes) -> void")
    if write and changed:
        with PL.RESULTS.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)      # the csv module's default line ending, as proplog._append writes
            w.writeheader()
            w.writerows(rows)
    print(f"{changed} rows {'voided' if write else 'would be voided'} ({len(who)} player-games)")
    return changed


if __name__ == "__main__":
    main(write="--write" in sys.argv)
