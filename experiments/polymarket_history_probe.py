"""Probe: since when does The Odds API's history carry Polymarket US for NFL and college games and
props? Step 1 of the Polymarket look-back (asked for by Ryan, Nov 30, 2026).

    python experiments/polymarket_history_probe.py [--max-credits 400] [--dates nfl:2026-10-04,...]

Game lines: one historical moneyline snapshot (10 credits) per probe date and league, asking for
polymarket_us, kalshi and polymarket together (named books, one region). Counts the games each
book priced. Props: for the most recent NFL and college probe date, one game's player props and
alternate rungs from the same books (10 credits per market returned).

Writes experiments/out/polymarket_history_probe/summary.json (counts) and the raw responses,
gzipped. Every call is logged in data/props/api_usage.csv by nflmodel/oddsapi.py.
Read-only research: nothing here feeds the boards.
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

OUT = Path(__file__).resolve().parent / "out" / "polymarket_history_probe"
BOOKS = ["polymarket_us", "kalshi", "polymarket"]
SPORT = {"nfl": "americanfootball_nfl", "cfb": "americanfootball_ncaaf"}

# Sunday noon ET (NFL) and Saturday 11 am ET (college) across the year Polymarket US has been open.
DEFAULT_DATES = {
    "nfl": ["2025-12-07T17:00:00Z", "2025-12-21T17:00:00Z", "2026-01-11T17:00:00Z", "2026-02-08T17:00:00Z",
            "2026-09-13T17:00:00Z", "2026-10-04T17:00:00Z", "2026-10-25T17:00:00Z", "2026-11-15T17:00:00Z",
            "2026-11-29T17:00:00Z"],
    "cfb": ["2025-12-06T16:00:00Z", "2026-01-01T15:00:00Z", "2026-01-19T20:00:00Z", "2026-08-29T16:00:00Z",
            "2026-09-19T16:00:00Z", "2026-10-10T16:00:00Z", "2026-10-31T16:00:00Z", "2026-11-14T16:00:00Z",
            "2026-11-28T16:00:00Z"],
}
PROP_MARKETS = ["player_pass_yds", "player_rush_yds", "player_reception_yds", "player_receptions",
                "player_pass_yds_alternate", "player_rush_yds_alternate", "player_reception_yds_alternate",
                "player_anytime_td"]


def same_day(e, date):
    t = datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
    d = datetime.fromisoformat(date.replace("Z", "+00:00"))
    return d <= t < d + timedelta(hours=14)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-credits", type=int, default=400)
    ap.add_argument("--dates", default="", help="league:ISO,... (blank = the defaults above)")
    ap.add_argument("--no-props", action="store_true")
    a = ap.parse_args()
    dates = {k: list(v) for k, v in DEFAULT_DATES.items()}
    if a.dates:
        dates = {"nfl": [], "cfb": []}
        for item in a.dates.split(","):
            lg, d = item.split(":", 1)
            dates[lg].append(d if "T" in d else d + "T17:00:00Z")
    c = oddsapi.Client()
    if not c.ready:
        sys.exit("ODDS_API_KEY is not set")
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw, summary, spent = {"lines": [], "props": []}, {"books": BOOKS, "lines": [], "props": []}, 0
    for lg, ds in dates.items():
        for d in ds:
            if spent + 10 > a.max_credits:
                print("stopping at the credit cap"); break
            try:
                body = c.historical_sport_odds(SPORT[lg], ["h2h"], d, BOOKS)
            except (oddsapi.BudgetError, oddsapi.ApiError) as err:
                print(f"{lg} {d}: {err}"); continue
            spent += 10
            evs = [e for e in (body.get("data") or []) if same_day(e, d)]
            row = {"league": lg, "date": d, "snapshot": body.get("timestamp"), "games": len(evs)}
            for b in BOOKS:
                row[b] = sum(1 for e in evs if any(bk["key"] == b for bk in e.get("bookmakers", [])))
            summary["lines"].append(row)
            raw["lines"].append({"league": lg, "date": d, "body": body})
            print(json.dumps(row))
    if not a.no_props:
        for lg in ("nfl", "cfb"):
            hit = [r for r in summary["lines"] if r["league"] == lg and r["polymarket_us"]]
            if not hit:
                print(f"{lg}: no Polymarket US game lines found, skipping props"); continue
            last = hit[-1]
            body = next(x["body"] for x in raw["lines"] if x["league"] == lg and x["date"] == last["date"])
            ev = next(e for e in body["data"] if same_day(e, last["date"])
                      and any(bk["key"] == "polymarket_us" for bk in e.get("bookmakers", [])))
            if spent + 10 * len(PROP_MARKETS) > a.max_credits:
                print("props skipped: credit cap"); continue
            try:
                pe = c.historical_event_odds(ev["id"], PROP_MARKETS, last["date"], books=BOOKS, sport=SPORT[lg])
            except (oddsapi.BudgetError, oddsapi.ApiError) as err:
                print(f"{lg} props: {err}"); continue
            rows = oddsapi.flatten(pe)
            got = {}
            for r in rows:
                got.setdefault(r["book"], {}).setdefault(r["market"], 0)
                got[r["book"]][r["market"]] += 1
            spent += 10 * len({r["market"] for r in rows})
            prow = {"league": lg, "date": last["date"], "game": f'{ev["away_team"]} @ {ev["home_team"]}',
                    "outcomes_by_book_market": got}
            summary["props"].append(prow)
            raw["props"].append({"league": lg, "event": pe})
            print(json.dumps(prow))
    summary["credits_estimated"] = spent
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    with gzip.open(OUT / f"{stamp}.json.gz", "wt") as f:
        json.dump(raw, f)
    print(f"about {spent} credits")


if __name__ == "__main__":
    main()
