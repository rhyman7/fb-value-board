"""One-time probe: how often do The Odds API's DraftKings and FanDuel player-prop prices actually refresh?

    python experiments/odds_refresh_probe.py [--sports nfl,nba] [--seconds 5] [--minutes 6] [--max-credits 350]

Asked for by Ryan (Dec 1, 2026) before a trial that would log prop prices around NFL inactives to see
how long the books take to move teammates' props after news. That trial is only worth polling every 15
seconds if the API's own prices change that often. This measures it.

For the soonest upcoming game of each sport, asks for a few player-prop markets from DraftKings and
FanDuel every --seconds for --minutes, then makes --burst back-to-back calls to see whether the API
rate-limits (HTTP 429). Each call costs (markets returned): two markets, one game per sport, every 5
seconds for 6 minutes is about 145 credits a game (about 310 for both sports with the burst). Stops before --max-credits.

For each book and market it reports: how many distinct `last_update` stamps were seen and the gaps
between them, how many times the prices or lines changed, how old the data was when first seen (our
clock minus `last_update`), and whether prices ever changed without the stamp changing.

Writes experiments/out/odds_refresh_probe/<UTC time>.json (summary) and <UTC time>_polls.csv.gz (one
row per poll, book and market). Every call is also logged in data/props/api_usage.csv by
nflmodel/oddsapi.py. Read-only research: nothing here feeds the boards.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import oddsapi  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "odds_refresh_probe"
BOOKS = ["draftkings", "fanduel"]
SPORTS = {"nfl": "americanfootball_nfl", "nba": "basketball_nba"}
MARKETS = {"americanfootball_nfl": ["player_reception_yds", "player_rush_yds"],
           "basketball_nba": ["player_points", "player_assists"]}
CODES: list[int] = []        # every HTTP error code the API returned (429 = rate-limited)


def _open(req, timeout=30):
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        CODES.append(e.code)
        raise


def _ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _digest(market: dict) -> str:
    rows = sorted((o.get("description") or "", str(o.get("name")), o.get("point"), o.get("price")) for o in market.get("outcomes", []))
    return hashlib.md5(json.dumps(rows).encode()).hexdigest()[:12]


def summarize(polls: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(p["sport"], p["book"], p["market"]) for p in polls})
    for sport, book, market in keys:
        s = [p for p in polls if (p["sport"], p["book"], p["market"]) == (sport, book, market)]
        s.sort(key=lambda p: p["t"])
        stamps, first_seen, changes, silent = [], [], 0, 0
        for a, b in zip(s, s[1:]):
            if b["digest"] != a["digest"]:
                changes += 1
                if b["last_update"] == a["last_update"]:
                    silent += 1
        for p in s:
            if p["last_update"] not in stamps:
                stamps.append(p["last_update"])
                first_seen.append(p["t"] - _ts(p["last_update"]))
        gaps = [round(_ts(b) - _ts(a), 1) for a, b in zip(stamps, stamps[1:])]
        age = [p["t"] - _ts(p["last_update"]) for p in s]
        out.append({
            "sport": sport, "book": book, "market": market, "polls": len(s),
            "minutes_watched": round((s[-1]["t"] - s[0]["t"]) / 60, 1) if len(s) > 1 else 0,
            "outcomes": s[-1]["outcomes"], "distinct_stamps": len(stamps),
            "stamp_gap_median_s": statistics.median(gaps) if gaps else None,
            "stamp_gap_min_s": min(gaps) if gaps else None, "stamp_gap_max_s": max(gaps) if gaps else None,
            "price_changes": changes, "price_changes_without_new_stamp": silent,
            "age_when_first_seen_median_s": round(statistics.median(first_seen[1:]), 1) if len(first_seen) > 1 else None,
            "age_median_s": round(statistics.median(age), 1), "age_max_s": round(max(age), 1),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sports", default="nfl,nba")
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--minutes", type=float, default=6)
    ap.add_argument("--max-credits", type=int, default=350)
    ap.add_argument("--burst", type=int, default=10, help="back-to-back calls at the end, to look for a rate limit")
    ap.add_argument("--markets", default="", help="comma-separated markets for every sport (default: two per sport)")
    a = ap.parse_args()
    c = oddsapi.Client(opener=_open)
    if not c.ready:
        sys.exit("ODDS_API_KEY is not set")
    start = datetime.now(timezone.utc)
    games = []
    for key in [x for x in a.sports.split(",") if x in SPORTS]:
        sport = SPORTS[key]
        evs = sorted((e for e in c.events(sport) if _ts(e["commence_time"]) > start.timestamp() + 600), key=lambda e: e["commence_time"])
        if not evs:
            print(f"{sport}: no upcoming game")
            continue
        e = evs[0]
        games.append({"sport": sport, "id": e["id"], "name": f"{e['away_team']} at {e['home_team']}", "commence": e["commence_time"],
                      "markets": [m for m in a.markets.split(",") if m] or MARKETS[sport]})
        print(f"{sport}: {games[-1]['name']}, starts {e['commence_time']}")
    if not games:
        sys.exit("no games to watch")
    polls, calls, spent = [], [], 0
    t0 = time.monotonic()
    n = 0
    stop = ""
    while time.monotonic() - t0 < a.minutes * 60 and not stop:
        for g in games:
            if spent + len(g["markets"]) > a.max_credits - a.burst * len(g["markets"]):
                stop = f"stopping the polling: the next call could take the run past {a.max_credits} credits"
                break
            t_req = time.time()
            try:
                body = c.event_odds(g["id"], g["markets"], books=BOOKS, sport=g["sport"])
            except (oddsapi.BudgetError, oddsapi.ApiError) as err:
                calls.append({"t": t_req, "sport": g["sport"], "ok": False, "error": str(err)})
                print(f"  failed: {err}")
                continue
            t = time.time()
            spent += c.last_cost
            calls.append({"t": t_req, "sport": g["sport"], "ok": True, "seconds": round(t - t_req, 3), "cost": c.last_cost})
            for bk in body.get("bookmakers", []):
                for mk in bk.get("markets", []):
                    polls.append({"t": t, "sport": g["sport"], "book": bk["key"], "market": mk["key"], "last_update": mk.get("last_update"),
                                  "digest": _digest(mk), "outcomes": len(mk.get("outcomes", []))})
        n += 1
        time.sleep(max(0.0, t0 + n * a.seconds - time.monotonic()))
    if stop:
        print(stop)
    errors_polling = list(CODES)
    # burst: back-to-back calls on the first game, to look for a rate limit
    g, burst = games[0], []
    for _ in range(a.burst):
        if spent + len(g["markets"]) > a.max_credits:
            break
        t_req = time.time()
        before = len(CODES)
        try:
            c.event_odds(g["id"], g["markets"], books=BOOKS, sport=g["sport"])
            spent += c.last_cost
            burst.append({"seconds": round(time.time() - t_req, 3), "http_errors": CODES[before:]})
        except (oddsapi.BudgetError, oddsapi.ApiError) as err:
            burst.append({"error": str(err), "http_errors": CODES[before:]})
    ok = [x for x in calls if x["ok"]]
    res = {"pulledAt": start.isoformat(timespec="seconds"), "asked_every_s": a.seconds, "minutes": a.minutes, "books": BOOKS, "games": games,
           "calls": len(calls), "calls_failed": len(calls) - len(ok),
           "call_seconds_median": round(statistics.median(x["seconds"] for x in ok), 3) if ok else None,
           "call_seconds_max": max((x["seconds"] for x in ok), default=None),
           "http_errors_while_polling": errors_polling, "burst": burst, "http_429_total": CODES.count(429),
           "credits": spent, "remaining": c.remaining, "by_book_market": summarize(polls)}
    OUT.mkdir(parents=True, exist_ok=True)
    tag = start.strftime("%Y%m%dT%H%MZ")
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1))
    with gzip.open(OUT / f"{tag}_polls.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", "sport", "book", "market", "last_update", "digest", "outcomes"])
        w.writeheader()
        w.writerows(polls)
    for r in res["by_book_market"]:
        print(f"{r['sport']:22s} {r['book']:10s} {r['market']:22s} polls {r['polls']:3d}  stamps {r['distinct_stamps']:3d}  "
              f"gap median {r['stamp_gap_median_s']} s (min {r['stamp_gap_min_s']}, max {r['stamp_gap_max_s']})  price changes {r['price_changes']}  "
              f"age median {r['age_median_s']} s")
    print(f"calls {len(calls)} ({len(calls) - len(ok)} failed), median {res['call_seconds_median']} s; HTTP errors while polling {errors_polling}; "
          f"burst of {len(burst)}: 429s {sum(e == 429 for b in burst for e in b['http_errors'])}")
    print(f"{spent} credits, {c.remaining} left; wrote experiments/out/odds_refresh_probe/{tag}.json")


if __name__ == "__main__":
    main()
