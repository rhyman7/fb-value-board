"""Odds API credits used by the whole account, from the balance column of data/props/api_usage.csv
(review item B7, Dec 18, 2026).

The account (5M a month from Nov 29, 2026) is shared by fb-value-board, Prop Ladder, bb-value-board
and the nfl dashboard, but only this repo's calls write rows here. Each row's `remaining` is the
account's balance after that call, so the drop in the balance between two rows counts every repo's
calls; summing `cost` counts football's alone. Quote the account figure, not the row sum.

Credits used are counted off the lowest balance seen so far: rows from runs going at the same time are
written slightly out of order, so a small rise is an older reading and is skipped. A rise of more than
RESET (the monthly top-up or a plan change) starts a new stretch and is counted under "resets".

    python scripts/credit_use.py                 # by month
    python scripts/credit_use.py --days 14       # by day, last 14 days
    python scripts/credit_use.py --since 2026-12-01
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from collections import OrderedDict
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "data" / "props" / "api_usage.csv"
RESET = 5_000        # a rise bigger than this is a top-up (Oct-Dec 2026: out-of-order rises were at most 1,050, top-ups 19,745 and up)


def rows(path: Path = LOG):
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("remaining"):
                continue
            try:
                yield dt.datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S"), int(float(r["remaining"])), int(float(r["cost"] or 0))
            except ValueError:
                continue


def use(path: Path = LOG, key=lambda t: t.strftime("%Y-%m"), since: dt.datetime | None = None) -> "OrderedDict[str, dict]":
    """Per period: account credits used (drops of the lowest balance seen), football's own
    row sum, everything else (the difference), resets seen, and the first and last balance."""
    out: "OrderedDict[str, dict]" = OrderedDict()
    prev = None
    for t, rem, cost in sorted(rows(path)):
        if since and t < since:
            prev = rem if prev is None or rem < prev or rem > prev + RESET else prev
            continue
        p = out.setdefault(key(t), {"account": 0, "football": 0, "resets": 0, "first": rem, "last": rem})
        p["football"] += cost
        if prev is not None:
            if rem < prev:
                p["account"] += prev - rem
                prev = rem
            elif rem > prev + RESET:
                p["resets"] += 1
                prev = rem
        else:
            prev = rem
        p["last"] = rem
    for p in out.values():
        p["other"] = max(p["account"] - p["football"], 0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=int, help="by day, for the last N days")
    ap.add_argument("--since", help="YYYY-MM-DD")
    a = ap.parse_args()
    since = dt.datetime.fromisoformat(a.since) if a.since else None
    if a.days:
        since = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).replace(hour=0, minute=0, second=0, microsecond=0) - dt.timedelta(days=a.days - 1)
        key = lambda t: t.strftime("%Y-%m-%d")
    else:
        key = (lambda t: t.strftime("%Y-%m-%d")) if since else (lambda t: t.strftime("%Y-%m"))
    print(f"{'period':<11} {'account':>10} {'football':>10} {'other repos':>12} {'balance':>10}  resets")
    for k, p in use(key=key, since=since).items():
        print(f"{k:<11} {p['account']:>10,} {p['football']:>10,} {p['other']:>12,} {p['last']:>10,}  {p['resets'] or ''}")


if __name__ == "__main__":
    main()
