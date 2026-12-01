"""Trial: log DraftKings and FanDuel NFL player-prop prices around the inactives deadline.

    python experiments/inactives_price_log.py [--seconds 30] [--before 105] [--until 30] [--max-hours 5.5]
                                              [--max-credits 30000]

Asked for by Ryan (Dec 1, 2026), after a search found no published measurement of how long the books
take to move teammates' props when a player is ruled out. NFL inactives are due 90 minutes before
kickoff. For every NFL game, from --before minutes before kickoff (105 = 15 minutes before the
deadline) until --until minutes before kickoff (30 = an hour after it), this asks The Odds API for
the board's 13 prop markets from DraftKings and FanDuel every --seconds.

Why 30 seconds: the refresh probe (experiments/odds_refresh_probe.py, Dec 1, 2026) found the API
refreshes each book's props every 45 to 90 seconds, so faster polling returns the same prices.

Cost: (markets returned) per call, at most 13. A game's window is 150 polls, about 1,950 credits;
a 14-game Sunday about 27,300. Stops before --max-credits. One summary row goes to
data/props/api_usage.csv per run (not one per call).

Writes, under experiments/out/inactives_price_log/<UTC date>/:
  polls_<start>.csv.gz    one row per poll, game, book and market: our clock, the book's last_update
                          stamp, a digest of the prices and lines, the number of outcomes
  changes_<start>.csv.gz  every outcome of a market each time its digest changes (and the first time
                          it is seen): player, side, line, price, the stamp and when we first saw it
  run_<start>.json        games watched, calls, credits, errors
Rows are written as they arrive, so a run that is cut short keeps what it has.

Record-only research: nothing here feeds the boards. Who was a surprise inactive, and how long each
teammate's prop took to move, is worked out afterwards from these files and the inactive lists.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import oddsapi, propmarket  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "inactives_price_log"
BOOKS = ["draftkings", "fanduel"]
SPORT = "americanfootball_nfl"
CODES: list[int] = []


def _open(req, timeout=30):
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        CODES.append(e.code)
        raise


def _ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _rows(market: dict) -> list[tuple]:
    return sorted((o.get("description") or "", str(o.get("name", "")).lower(), o.get("point"), o.get("price")) for o in market.get("outcomes", []))


def _digest(rows: list[tuple]) -> str:
    return hashlib.md5(json.dumps(rows).encode()).hexdigest()[:12]


def _gz(path: Path):
    if path.exists():
        with path.open("rb") as a, gzip.open(str(path) + ".gz", "wb") as b:
            shutil.copyfileobj(a, b)
        path.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--before", type=float, default=105, help="start this many minutes before kickoff")
    ap.add_argument("--until", type=float, default=30, help="stop this many minutes before kickoff")
    ap.add_argument("--max-hours", type=float, default=5.5)
    ap.add_argument("--max-credits", type=int, default=30000)
    ap.add_argument("--markets", default="", help="comma-separated markets (default: the board's 13)")
    a = ap.parse_args()
    markets = [m for m in a.markets.split(",") if m] or list(propmarket.DEFAULT_MARKETS)
    c = oddsapi.Client(opener=_open)
    if not c.ready:
        sys.exit("ODDS_API_KEY is not set")
    start = datetime.now(timezone.utc)
    t_end = time.time() + a.max_hours * 3600
    evs = c.events(SPORT)
    games = []
    for e in evs:
        k = _ts(e["commence_time"])
        opens, closes = k - a.before * 60, k - a.until * 60
        if closes > time.time() and opens < t_end:
            games.append({"id": e["id"], "name": f"{e['away_team']} at {e['home_team']}", "commence": e["commence_time"],
                          "opens": opens, "closes": closes, "polls": 0})
    games.sort(key=lambda g: g["opens"])
    print(f"{len(games)} games with a window in the next {a.max_hours} hours; {len(markets)} markets; every {a.seconds:g} s")
    for g in games:
        print(f"  {g['name']}: {datetime.fromtimestamp(g['opens'], timezone.utc):%H:%M} to {datetime.fromtimestamp(g['closes'], timezone.utc):%H:%M} UTC")
    tag = start.strftime("%Y%m%dT%H%MZ")
    folder = OUT / start.strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    p_polls, p_changes = folder / f"polls_{tag}.csv", folder / f"changes_{tag}.csv"
    # one summary row in the usage log, not one per call
    log_usage, oddsapi._log_usage = oddsapi._log_usage, lambda *x, **k: None
    spent = calls = failed = 0
    last: dict[tuple, str] = {}
    stop = ""
    try:
        with p_polls.open("w", newline="") as fp, p_changes.open("w", newline="") as fc:
            wp, wc = csv.writer(fp), csv.writer(fc)
            wp.writerow(["t", "event_id", "book", "market", "last_update", "digest", "outcomes"])
            wc.writerow(["t_seen", "event_id", "book", "market", "last_update", "player", "side", "line", "price"])
            while games and not stop:
                now = time.time()
                games = [g for g in games if g["closes"] > now]
                if not games or now >= t_end:
                    break
                active = [g for g in games if g["opens"] <= now]
                if not active:
                    time.sleep(min(30.0, max(1.0, games[0]["opens"] - now)))
                    continue
                tick = time.monotonic()
                for g in active:
                    if spent + len(markets) > a.max_credits:
                        stop = f"stopped: the next call could take the run past {a.max_credits} credits"
                        break
                    calls += 1
                    try:
                        body = c.event_odds(g["id"], markets, books=BOOKS, sport=SPORT)
                    except oddsapi.BudgetError as err:
                        stop = f"stopped: {err}"
                        break
                    except oddsapi.ApiError as err:
                        failed += 1
                        print(f"  failed {g['name']}: {err}", flush=True)
                        continue
                    t = round(time.time(), 2)
                    spent += c.last_cost
                    g["polls"] += 1
                    for bk in body.get("bookmakers", []):
                        for mk in bk.get("markets", []):
                            rows = _rows(mk)
                            d = _digest(rows)
                            wp.writerow([t, g["id"], bk["key"], mk["key"], mk.get("last_update"), d, len(rows)])
                            key = (g["id"], bk["key"], mk["key"])
                            if last.get(key) != d:
                                last[key] = d
                                for player, side, line, price in rows:
                                    wc.writerow([t, g["id"], bk["key"], mk["key"], mk.get("last_update"), player, side, line, price])
                fp.flush()
                fc.flush()
                time.sleep(max(0.0, a.seconds - (time.monotonic() - tick)))
    finally:
        oddsapi._log_usage = log_usage
        if calls:
            oddsapi._log_usage(f"inactives price log ({calls} calls)", spent, c.remaining)
        _gz(p_polls)
        _gz(p_changes)
        (folder / f"run_{tag}.json").write_text(json.dumps({
            "startedAt": start.isoformat(timespec="seconds"), "endedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seconds": a.seconds, "before_min": a.before, "until_min": a.until, "markets": markets, "books": BOOKS,
            "calls": calls, "calls_failed": failed, "http_errors": CODES, "credits": spent, "remaining": c.remaining, "stopped": stop,
        }, indent=1))
    if stop:
        print(stop)
    print(f"{calls} calls ({failed} failed), {spent} credits, {c.remaining} left; wrote {folder.relative_to(OUT.parent.parent.parent)}")


if __name__ == "__main__":
    main()
