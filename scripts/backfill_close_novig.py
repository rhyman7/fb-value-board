#!/usr/bin/env python3
"""One-time correction (fix B2, Dec 4, 2026, from the Dec 3 model review): on the football
results files graded before the fix,

1. fill close_book and close_novig (the closing book's raw no-vig chance for the bet's side at
   its own closing line, no key-number curve: ledger.raw_close) on every game-line row whose
   close was stored (clv not empty), from the same closing quotes ledger.grade read
   (market.closing_quotes: Pinnacle's last quote before kickoff, else the fallback book);
2. clear close_line on Moneyline rows graded before Dec 3, 2026: it held the game's closing
   total (ledger._clv has written it blank since Dec 3).

Nothing else changes: result, units, close_prob and clv are not touched, and no row is added or
removed. A row whose game has no stored closing quote any more keeps close_novig empty. Files:
ledger, Best Bets and Recommended results, NFL and college.

    python scripts/backfill_close_novig.py          # dry run: prints what would change
    python scripts/backfill_close_novig.py --write
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflmodel import archive, ledger, market                       # noqa: E402

FIX_DAY = "2026-12-03"            # ledger._clv stopped writing a moneyline close_line on this day
MARKETS = ("Spread", "Total", "Moneyline")


def nfl_close() -> tuple[dict, Path]:
    from nflmodel import config as C, data
    games = data.load_games(refresh=False)
    season = int(games[games.played].season.max())
    cur = games[games.season == season]
    kick = {g.game_id: archive.kickoff(g.gameday, g.gametime) for g in cur.itertuples()}
    done = cur[cur.played]
    return market.closing_quotes(done, "nfl", {g: kick[g] for g in done.game_id}), C.DATA


def cfb_close() -> tuple[dict, Path]:
    from cfbmodel import config as C, data, teams as T
    from cfbmodel.pipeline import close_by_id
    games, _, _ = data.load_all(refresh=False, verbose=False)
    season = int(games[games.played].season.max())
    names = T.load_teams(season, refresh=False)["name"].to_dict()
    done = games[(games.season == season) & games.played]
    close = market.closing_quotes(done, "cfb", {g.game_id: pd.Timestamp(g.kickoff) for g in done.itertuples()},
                                  names={v: k for k, v in names.items()})
    return close_by_id(close), C.DATA


def source_rows(log: Path) -> pd.DataFrame:
    """row_id -> data_id, market, side for the graded rows of one results file."""
    df = pd.read_csv(log, dtype={"row_id": str, "game_id": str, "data_id": str})
    if log.name == "bestbets.csv":                 # several entries per bet: the graded one is the card at kickoff
        from nflmodel import bestbets
        df = bestbets.final(log, now=pd.Timestamp.now(tz="UTC").to_pydatetime())
    return df.drop_duplicates("row_id", keep="last").set_index("row_id")[["data_id", "market", "side"]]


def fix_file(log: Path, res: Path, close: dict, write: bool) -> None:
    if not log.exists() or not res.exists():
        return
    rows = source_rows(log)
    out = pd.read_csv(res, dtype={"row_id": str})
    for c in ("close_book", "close_novig"):
        if c not in out:
            out[c] = np.nan
    out["close_book"] = out["close_book"].astype(object)
    out = out[ledger.RES_COLS + [c for c in out.columns if c not in ledger.RES_COLS]]
    filled = cleared = no_quote = line_diff = 0
    for i, r in out.iterrows():
        if r["row_id"] not in rows.index:
            continue
        b = rows.loc[r["row_id"]]
        if b["market"] not in MARKETS:
            continue
        if b["market"] == "Moneyline" and pd.notna(r["close_line"]) and str(r["graded_at"]) < FIX_DAY:
            out.at[i, "close_line"] = np.nan
            cleared += 1
        if pd.isna(r["clv"]) or pd.notna(r["close_novig"]):
            continue
        q = close.get(str(b["data_id"]))
        raw = ledger.raw_close(q, b["market"], b["side"])
        if raw["close_novig"] is None:
            no_quote += 1
            continue
        key = {"Spread": "spread_line", "Total": "total_line"}.get(b["market"])
        if key and pd.notna(r["close_line"]) and q.get(key) is not None and float(q[key]) != float(r["close_line"]):
            line_diff += 1                         # the stored close and today's read disagree: leave it empty
            continue
        out.at[i, "close_book"], out.at[i, "close_novig"] = raw["close_book"], raw["close_novig"]
        filled += 1
    print(f"{res.parent.name}/{res.name}: {len(out)} rows; close_novig filled {filled}, "
          f"no quote {no_quote}, closing line differs {line_diff}; moneyline close_line cleared {cleared}")
    if write:
        out.to_csv(res, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--league", choices=("nfl", "cfb", "both"), default="both")
    args = ap.parse_args()
    for lg, get in (("nfl", nfl_close), ("cfb", cfb_close)):
        if args.league not in (lg, "both"):
            continue
        close, root = get()
        for log, res in (("ledger.csv", "ledger_results.csv"), ("bestbets.csv", "bestbets_results.csv")):
            fix_file(root / log, root / res, close, args.write)
        rec = root.parent / "recommended" if lg == "cfb" else root / "recommended"
        fix_file(rec / f"{lg}_picks.csv", rec / f"{lg}_results.csv", close, args.write)


if __name__ == "__main__":
    main()
