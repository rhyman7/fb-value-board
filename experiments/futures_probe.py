"""One-time probe (Ryan, Nov 30, 2026): does The Odds API keep a history of college football
futures that could stand in for season win totals as a preseason market rating?

    python experiments/futures_probe.py [--max-credits 150]

Context: the college win-total prior test (Project doc claude/plan-cfb-win-total-prior-test-2026-11-30.md)
stopped at its first check because SportsBettingDime's terms forbid copying its tables. This asks
whether data Ryan already licenses could replace that source.

1. The current sports list (GET /v4/sports?all=true, free): every key with futures (has_outrights)
   that looks like football, so the right college key is used rather than guessed.
2. For each college-football futures key found (and americanfootball_ncaaf_championship_winner if
   none is listed), the historical futures snapshot at Aug 15, 12:00 UTC of 2020-2026, region us,
   market outrights. 10 credits a call when data comes back, nothing when it is empty.
   Stops before --max-credits.

Writes experiments/out/futures_probe/summary.json (per call: snapshot time, events, books, teams
priced per book) and the raw responses gzipped beside it. Every call is logged in
data/props/api_usage.csv by nflmodel/oddsapi.py. Nothing here feeds the boards or the model.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import oddsapi  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "futures_probe"
FALLBACK = "americanfootball_ncaaf_championship_winner"
SEASONS = range(2020, 2027)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-credits", type=int, default=150)
    a = ap.parse_args()
    cl = oddsapi.Client()
    if not cl.ready:
        sys.exit("ODDS_API_KEY is not set")
    OUT.mkdir(parents=True, exist_ok=True)
    sports = cl._get("/sports", {"all": "true"}, "sports list (free)")
    football = [s for s in sports if "football" in s.get("key", "") and s.get("has_outrights")]
    keys = [s["key"] for s in football if "ncaaf" in s["key"]] or [FALLBACK]
    summary = {"football_futures_keys": football, "probed_keys": keys, "calls": []}
    raw = {}
    for key in keys:
        for yr in SEASONS:
            if cl.used_this_run + 10 > a.max_credits:
                summary["stopped"] = f"credit cap {a.max_credits} reached"
                break
            date = f"{yr}-08-15T12:00:00Z"
            row = {"key": key, "season": yr, "date": date}
            try:
                body = cl.historical_sport_odds(key, ["outrights"], date, books=None, regions="us")
            except (oddsapi.ApiError, oddsapi.BudgetError) as e:
                row["error"] = str(e)
                summary["calls"].append(row)
                continue
            data = body.get("data") or []
            row["snapshot"] = body.get("timestamp")
            row["cost"] = cl.last_cost
            row["events"] = len(data)
            books = {}
            for ev in data:
                for bk in ev.get("bookmakers", []):
                    n = sum(len(m.get("outcomes", [])) for m in bk.get("markets", []))
                    books[bk["key"]] = max(books.get(bk["key"], 0), n)
            row["teams_priced_by_book"] = books
            row["event_titles"] = [ev.get("sport_title") or ev.get("home_team") for ev in data][:5]
            summary["calls"].append(row)
            raw[f"{key}|{yr}"] = body
            print(f"{key} {yr}: {len(data)} events, books {books}, cost {cl.last_cost}")
    summary["credits_used"] = cl.used_this_run
    summary["remaining"] = cl.remaining
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    with gzip.open(OUT / "raw.json.gz", "wt") as f:
        json.dump(raw, f)
    print(f"credits used {cl.used_this_run}, remaining {cl.remaining}")


if __name__ == "__main__":
    main()
