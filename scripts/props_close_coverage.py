"""Closing prop snapshot coverage, NFL (fix C1, Dec 4, 2026).

For every game in the prop log that has kicked off: whether it has a closing snapshot and how many
minutes before kickoff it was taken. The target is one per game, 5 to 30 minutes before kickoff.
Reads the prop log (data/props/prop_log/) only; no Odds API credits.

    python scripts/props_close_coverage.py                 # every week, then the summary
    python scripts/props_close_coverage.py --since 2026-12-04   # games kicking off from that date (UTC)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import proplog as PL   # the log is weekly files since Dec 18, 2026 (B1)


def coverage(log: pd.DataFrame, now: pd.Timestamp, since: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per game kicked off before `now`: week, kickoff, close time and minutes before kickoff."""
    log = log.copy()
    log["time"] = pd.to_datetime(log["time"], utc=True)
    log["commence"] = pd.to_datetime(log["commence"], utc=True, errors="coerce")
    g = log.groupby("game_id").agg(week=("week", "first"), kickoff=("commence", "max")).reset_index()
    close = log[log["snapshot"] == "close"].groupby("game_id")["time"].min()
    g["close"] = g["game_id"].map(close)
    g = g[g["kickoff"].notna() & (g["kickoff"] < now)]
    if since is not None:
        g = g[g["kickoff"] >= since]
    g["mins_before"] = (g["kickoff"] - g["close"]).dt.total_seconds() / 60
    g["on_target"] = g["mins_before"].between(5, 30)
    return g.sort_values("kickoff").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="only games kicking off on or after this UTC date/time")
    a = ap.parse_args()
    log = PL.read_log(usecols=["time", "snapshot", "week", "game_id", "commence"], low_memory=False, dtype=None)
    g = coverage(log, pd.Timestamp.now(tz="UTC"), pd.Timestamp(a.since, tz="UTC") if a.since else None)
    if g.empty:
        print("No finished games in range.")
        return
    for wk, d in g.groupby("week"):
        print(f"Week {wk}: {d['close'].notna().sum()} of {len(d)} with a close, {d['on_target'].sum()} at 5-30 minutes")
        for r in d.itertuples():
            when = "none" if pd.isna(r.close) else f"{r.mins_before:.0f} min before"
            print(f"  {r.game_id:18} {r.kickoff:%a %m-%d %H:%M}Z  close: {when}")
    n, have, ok = len(g), int(g["close"].notna().sum()), int(g["on_target"].sum())
    print(f"All: {have} of {n} games have a closing snapshot ({have / n:.0%}); {ok} of {n} at 5-30 minutes ({ok / n:.0%}).")


if __name__ == "__main__":
    main()
