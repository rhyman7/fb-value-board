"""One-time probe for Prop Ladder (rhyman7/prop-ladder): what would it cost, and would the ladders be
as deep, if the page pulled player props from The Odds API instead of SportsGameOdds?

    python experiments/oddsapi_ladder_probe.py [--hours 30] [--max-credits 1000]

For every NFL and NBA game kicking off in the next --hours, asks for all the player-prop markets
Prop Ladder shows (standard and alternate) from ten books named in one request (ten named books
count as one region). Costs (markets returned) per game. Writes the raw responses, gzipped, to
experiments/out/oddsapi_ladder_probe/<UTC time>.json.gz, with each call's credit cost. Every call
is also logged in data/props/api_usage.csv by nflmodel/oddsapi.py. Stops before --max-credits.

Read-only research (asked for by Ryan, Nov 29, 2026): nothing here feeds the boards or Prop Ladder.
The comparison with Prop Ladder's own SportsGameOdds ladders is done offline from the saved file.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import oddsapi  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "oddsapi_ladder_probe"

BOOKS = ["draftkings", "fanduel", "williamhill_us", "betmgm", "bovada", "espnbet",
         "betrivers", "fanatics", "betonlineag", "lowvig"]   # ten named books = one region

_NFL = ["pass_yds", "pass_tds", "pass_completions", "pass_attempts", "pass_interceptions",
        "pass_longest_completion", "rush_yds", "rush_attempts", "rush_longest", "receptions",
        "reception_yds", "reception_longest", "rush_reception_yds", "pass_rush_yds", "sacks",
        "solo_tackles", "tackles_assists", "assists", "kicking_points", "field_goals", "pats"]
_NBA = ["points", "rebounds", "assists", "threes", "blocks", "steals", "points_rebounds_assists",
        "points_rebounds", "points_assists", "rebounds_assists"]
MARKETS = {
    "americanfootball_nfl": [f"player_{m}" for m in _NFL] + ["player_anytime_td", "player_defensive_interceptions"]
                            + [f"player_{m}_alternate" for m in _NFL],
    "basketball_nba": [f"player_{m}" for m in _NBA] + [f"player_{m}_alternate" for m in _NBA],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=30)
    ap.add_argument("--max-credits", type=int, default=1000)
    a = ap.parse_args()
    c = oddsapi.Client()
    if not c.ready:
        sys.exit("ODDS_API_KEY is not set")
    now = datetime.now(timezone.utc)
    out = {"pulledAt": now.isoformat(timespec="seconds"), "books": BOOKS, "games": []}
    spent = 0
    for sport, markets in MARKETS.items():
        evs = [e for e in c.events(sport)
               if now < datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) < now + timedelta(hours=a.hours)]
        print(f"{sport}: {len(evs)} games in the next {a.hours} hours, {len(markets)} markets asked")
        for e in evs:
            if spent + len(markets) > a.max_credits:
                print(f"stopping: the next game could take the run past {a.max_credits} credits")
                break
            try:
                body = c.event_odds(e["id"], markets, books=BOOKS, sport=sport)
            except (oddsapi.BudgetError, oddsapi.ApiError) as err:
                print(f"skipped {e['id']}: {err}")
                continue
            spent += c.last_cost
            out["games"].append({"sport": sport, "cost": c.last_cost, "event": body})
            print(f"  {e['away_team']} at {e['home_team']}: {c.last_cost} credits")
    out["credits"] = spent
    out["remaining"] = c.remaining
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (now.strftime("%Y%m%dT%H%MZ") + ".json.gz")
    with gzip.open(path, "wt") as f:
        json.dump(out, f)
    print(f"{spent} credits, {c.remaining} left; wrote {path.relative_to(OUT.parent.parent.parent)}")


if __name__ == "__main__":
    main()
