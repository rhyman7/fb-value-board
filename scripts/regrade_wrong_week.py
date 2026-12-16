"""One-off (Dec 15, 2026; open item A12): regrade the props voided because the log carried the wrong week.

    python scripts/regrade_wrong_week.py            # print what would change
    python scripts/regrade_wrong_week.py --write    # change data/props/prop_results.csv

data/props/prop_results.csv is append-only; this is its third sanctioned correction (after
scripts/regrade_kneels.py and scripts/regrade_no_snap.py; Ryan's OK, Dec 15, 2026). Until Dec 15, 2026
`run_props.py` stamped each prop_log row with the board's week rather than its game's, so rows priced
before the board turned over carry the previous week (6,803 rows, 2,125 of them pricing rows). The
grader looked the player up in that week's availability, so a player who was not active the week
before was graded void even though he played. Wins, losses and pushes were unaffected (they read the
box score by game). `proplog.Settle.status` now takes the week from the game id.

For each pricing row whose logged week differs from its game's and whose result is void, this regrades
it with `proplog.grade_row` (the grader's own rule, now with the game's week). A row still void stays
as it is; one that now grades replaces its void line in place (result, actual, profit_flat and the
closing-line columns). Nothing else in the file changes. On Dec 15, 2026 that is 23 rows: Tutu Atwell
22 and Ronnie Rivers 1 (2026_12_GB_LA; both active with snaps, no stats, so a real 0). None was a
flagged bet. Safe to run again: rows no longer void are left alone.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import proplog as PL  # noqa: E402

FIELDS = ("actual", "result", "profit_flat", "close_line", "close_price", "close_fair", "clv_fair", "clv_ev", "clv_note")


def main(write: bool = False) -> int:
    log = PL.read_log()
    flag = log[log["snapshot"] == "flag"].drop_duplicates("row_id")
    wrong = flag[flag["game_id"].map(PL.game_week) != flag["week"]].set_index("row_id")
    with PL.RESULTS.open(newline="") as f:
        rd = csv.DictReader(f)
        cols, rows = rd.fieldnames, list(rd)
    todo = [r for r in rows if r["result"] == "void" and r["row_id"] in wrong.index]
    if not todo:
        print("0 rows to regrade")
        return 0
    st = PL.Settle(sorted(wrong["season"].dropna().astype(int).unique()))
    close = log[log["snapshot"] == "close"]
    changed, who = 0, {}
    for r in todo:
        g = dict(wrong.loc[r["row_id"]].to_dict(), row_id=r["row_id"])
        rec = PL.grade_row(g, st, close)
        if rec is None or rec["result"] == "void":
            continue
        for c in FIELDS:
            if c in r:
                v = rec.get(c, "")
                r[c] = "" if v is None else str(v)
        who.setdefault((g["game_id"], g["player"]), []).append(rec["result"])
        changed += 1
    for (gid, player), res in sorted(who.items()):
        print(f"  {gid} {player}: {len(res)} rows void -> {res.count('win')} wins, {res.count('loss')} losses, "
              f"{res.count('push')} pushes")
    if write and changed:
        with PL.RESULTS.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)      # the csv module's default line ending, as proplog._append writes
            w.writeheader()
            w.writerows(rows)
    print(f"{changed} rows {'regraded' if write else 'would be regraded'} ({len(who)} player-games)")
    return changed


if __name__ == "__main__":
    main(write="--write" in sys.argv)
