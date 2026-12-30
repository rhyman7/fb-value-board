"""Shared pieces of the Picks record blind replay (plan: private archive repo,
claude/plan-picks-record-blind-replay-2026-12-29.md). BACKTEST, never the live record."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
WORK = Path(os.environ.get("REPLAY_DIR", "/tmp/replay"))
SEASONS = {"nfl": range(2020, 2026), "cfb": range(2021, 2026)}
RETAIL = ("draftkings", "fanduel")
FINISH = pd.Timedelta(hours=5)                      # a game counts as finished this long after kickoff
STALE = pd.Timedelta(minutes=60)
ERR = {"nfl": (3.0, 4.0), "cfb": (4.0, 5.0)}        # clear-error limits off the reference (spread, total)
ERR_ML, HOLD = 0.10, (1.0, 1.12)
OUTCOME = ["home_score", "away_score", "result", "total", "overtime", "spread_line", "total_line", "home_moneyline", "away_moneyline",
           "home_spread_odds", "away_spread_odds", "over_odds", "under_odds", "temp", "wind", "home_qb_id", "away_qb_id", "home_qb_name",
           "away_qb_name", "home_coach", "away_coach", "referee", "roof"]


def lock_files() -> None:
    """After this call the process can't open the repo's data, the PFF data or the raw downloads."""
    banned = [str((HERE.parent / d).resolve()) for d in ("data", "docs", "review")] + [str(Path(p).resolve()) for p in
              filter(None, [os.environ.get("PFF_DATA_DIR"), HERE.parent / ".pff-data", HERE.parent.parent / "pff-data"])]

    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.abspath(os.fsdecode(args[0]))
            if any(p.startswith(b + os.sep) or p == b for b in banned):
                raise PermissionError(f"blind replay: picker tried to open {p}")
    sys.addaudithook(hook)
