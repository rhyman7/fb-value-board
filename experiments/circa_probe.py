"""One-time probe (Ryan, Nov 30, 2026): what does The Odds API carry from Circa Sports, in all
four leagues (NFL, college football, NBA, college basketball)?

    python experiments/circa_probe.py [--max-credits 300]

Context: Project doc claude/discovery-clv-look-2026-11-30.md. Circa is a second sharp book to
compare with Pinnacle, whose Odds API odds come from Pinnacle's public website and may be
delayed. Ryan wants it logged wherever it is available, football and basketball alike.

1. Game lines now: GET /sports/{sport}/odds, markets h2h, spreads, totals, books circasports and
   pinnacle (one region: at most 3 credits a league). Counts the games each book prices.
2. Player props now: for the next two events Circa prices, GET /sports/{sport}/events/{id}/odds
   with a few prop markets and Circa only (credits = markets returned; nothing if it posts none).
3. History: GET /historical/sports/{sport}/odds, spreads, Circa and Pinnacle, at mid-season dates
   in three past seasons (10 credits a call when data comes back): how far back Circa goes.

Stops before --max-credits. Writes experiments/out/circa_probe/summary.json. Every call is logged
in data/props/api_usage.csv by nflmodel/oddsapi.py. Nothing here feeds the boards or the model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import oddsapi  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "circa_probe"
BOOKS = ["circasports", "pinnacle"]
SPORTS = {"nfl": "americanfootball_nfl", "cfb": "americanfootball_ncaaf",
          "nba": "basketball_nba", "cbb": "basketball_ncaab"}
PROPS = {"nfl": ["player_pass_yds", "player_rush_yds", "player_reception_yds", "player_receptions", "player_anytime_td"],
         "cfb": ["player_pass_yds", "player_rush_yds", "player_reception_yds"],
         "nba": ["player_points", "player_rebounds", "player_assists", "player_threes"],
         "cbb": ["player_points", "player_rebounds", "player_assists"]}
HISTORY = {"nfl": ["2021-11-14T17:00:00Z", "2023-11-12T17:00:00Z", "2025-11-16T17:00:00Z"],
           "cfb": ["2021-11-13T16:00:00Z", "2023-11-11T16:00:00Z", "2025-11-15T16:00:00Z"],
           "nba": ["2022-01-15T22:00:00Z", "2024-01-13T22:00:00Z", "2026-01-17T22:00:00Z"],
           "cbb": ["2022-01-15T16:00:00Z", "2024-01-13T16:00:00Z", "2026-01-17T16:00:00Z"]}


def coverage(events: list[dict]) -> dict:
    """{book: {market: games priced}} and the games each book prices first-listed."""
    out: dict = {}
    for ev in events:
        for bk in ev.get("bookmakers", []):
            for m in bk.get("markets", []):
                d = out.setdefault(bk["key"], {})
                d[m["key"]] = d.get(m["key"], 0) + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-credits", type=int, default=300)
    a = ap.parse_args()
    cl = oddsapi.Client()
    if not cl.ready:
        sys.exit("ODDS_API_KEY is not set")
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {"leagues": {}}

    def room(n: int) -> bool:
        if cl.used_this_run + n > a.max_credits:
            summary["stopped"] = f"credit cap {a.max_credits} reached"
            return False
        return True

    for lg, sport in SPORTS.items():
        res: dict = {"sport": sport}
        summary["leagues"][lg] = res
        # 1. game lines now
        if room(3):
            try:
                evs = cl.sport_odds(sport, {"markets": "h2h,spreads,totals", "bookmakers": ",".join(BOOKS),
                                            "oddsFormat": "american", "dateFormat": "iso"})
                res["now"] = {"events_listed": len(evs), "priced": coverage(evs), "cost": cl.last_cost}
                circa_events = [e for e in evs if any(b["key"] == "circasports" for b in e.get("bookmakers", []))]
                res["now"]["circa_first_kickoffs"] = sorted(e["commence_time"] for e in circa_events)[:3]
                res["now"]["circa_last_kickoff"] = max((e["commence_time"] for e in circa_events), default=None)
                res["now"]["pinnacle_last_kickoff"] = max((e["commence_time"] for e in evs
                                                           if any(b["key"] == "pinnacle" for b in e.get("bookmakers", []))), default=None)
            except (oddsapi.ApiError, oddsapi.BudgetError) as e:
                res["now"] = {"error": str(e)}
                circa_events = []
            print(f"{lg} now: {res['now']}")
        else:
            circa_events = []
        # 2. props, the next two events Circa prices (or the next two listed)
        props = []
        pick = sorted(circa_events, key=lambda e: e["commence_time"])[:2]
        for ev in pick:
            if not room(len(PROPS[lg])):
                break
            try:
                body = cl.event_odds(ev["id"], PROPS[lg], books=["circasports"], sport=sport)
                mk = sorted({m["key"] for b in body.get("bookmakers", []) for m in b.get("markets", [])})
                n = sum(len(m.get("outcomes", [])) for b in body.get("bookmakers", []) for m in b.get("markets", []))
                props.append({"event": f"{ev.get('away_team')} @ {ev.get('home_team')}", "markets": mk, "outcomes": n,
                              "cost": cl.last_cost})
            except (oddsapi.ApiError, oddsapi.BudgetError) as e:
                props.append({"event": ev.get("id"), "error": str(e)})
        res["props"] = props
        print(f"{lg} props: {props}")
        # 3. history
        hist = []
        for date in HISTORY[lg]:
            if not room(10):
                break
            try:
                body = cl.historical_sport_odds(sport, ["spreads"], date, books=BOOKS)
                data = body.get("data") or []
                hist.append({"date": date, "snapshot": body.get("timestamp"), "events": len(data),
                             "priced": coverage(data), "cost": cl.last_cost})
            except (oddsapi.ApiError, oddsapi.BudgetError) as e:
                hist.append({"date": date, "error": str(e)})
        res["history"] = hist
        print(f"{lg} history: {hist}")

    summary["credits_used"] = cl.used_this_run
    summary["remaining"] = cl.remaining
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"credits used {cl.used_this_run}, remaining {cl.remaining}")


if __name__ == "__main__":
    main()
