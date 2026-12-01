"""Probe: what order-book depth Kalshi and Polymarket US give from their public APIs (Ryan, Dec 1, 2026).

Step 0 of the Project doc `claude/plan-exchange-fillability-check-2026-12-01.md`. The boards' Kalshi
prices (from The Odds API) and the Polymarket US log (`nflmodel/polymarketus.py`) store a price
with no size behind it, so nothing can say whether $10 would have filled at that price. Before
building depth logging, find out what each exchange's public API returns.

    python experiments/exchange_depth_probe.py

Polymarket US (gateway.polymarket.us, no key):
  1. For each league, one upcoming game's /v1/events/{id}: the raw quote objects of its first few
     markets (does bestAskQuote / bestBidQuote carry a size?) and every key seen on a market.
  2. A handful of guessed order-book paths for one market, with the HTTP status and the start of
     each response, so the real endpoint (if any) shows up.
Kalshi (api.elections.kalshi.com/trade-api/v2, no key for market data):
  3. Open markets for the NFL, college football, NBA and college basketball game series
     (series tickers guessed below; /series is listed too so the right ones can be found), and
     /markets/{ticker}/orderbook for a few of them.

Writes experiments/out/exchange_depth_probe/ (raw.json.gz, summary.json). Research only: no Odds API
credits, nothing here feeds the boards, the ledger, the alerts or the grades.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PM = "https://gateway.polymarket.us"
KX = "https://api.elections.kalshi.com/trade-api/v2"
OUT = Path(__file__).resolve().parent / "out" / "exchange_depth_probe"
PM_LEAGUES = ["nfl", "cfb", "nba", "cbb"]
PM_BOOK_PATHS = ["/v1/markets/{slug}/book", "/v1/books/{slug}", "/v1/book/{slug}", "/v1/orderbook/{slug}",
                 "/v1/markets/book?slug={slug}", "/v1/markets/{slug}", "/v1/markets/{id}/book", "/v1/markets/{id}/orderbook", "/v1/orderbook/{id}",
                 "/v1/book?marketId={id}", "/v1/orderbook?marketId={id}", "/v1/markets/{slug}/book",
                 "/v1/markets/{slug}/orderbook", "/v2/markets/{id}/book", "/v1/markets/{id}"]
KX_SERIES = ["KXNFLGAME", "KXNCAAFGAME", "KXNBAGAME", "KXNCAAMBGAME", "KXNFLSPREAD", "KXNFLTOTAL"]


def fetch(url: str) -> tuple[int, object]:
    """(HTTP status, parsed JSON or the first 2,000 characters of text). Never raises."""
    time.sleep(0.15)                                 # well under both public rate limits
    req = urllib.request.Request(url, headers={"User-Agent": "fb-value-board", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode("utf-8", "replace")
            status = r.status
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:2000]
    except Exception as e:                           # network, timeout
        return -1, repr(e)
    try:
        return status, json.loads(body)
    except ValueError:
        return status, body[:2000]


def short(obj, n=1500):
    s = json.dumps(obj, default=str) if not isinstance(obj, str) else obj
    return s[:n]


def polymarket(raw: dict, summ: dict) -> None:
    now = dt.datetime.now(dt.timezone.utc)
    for lg in PM_LEAGUES:
        st, body = fetch(f"{PM}/v2/leagues/{lg}/events?limit=100")
        events = body.get("events", []) if isinstance(body, dict) else []
        future = [e for e in events if not e.get("ended") and not e.get("closed") and not e.get("live")
                  and (e.get("startTime") or e.get("startDate") or "") > now.isoformat()[:19]]
        s = summ.setdefault("polymarket_us", {}).setdefault(lg, {"events_status": st, "upcoming": len(future)})
        if not future:
            continue
        ev = future[0]
        st, det = fetch(f"{PM}/v1/events/{ev.get('id')}")
        raw[f"pm_event_{lg}"] = det
        if isinstance(det, dict) and isinstance(det.get("event"), dict):   # the game sits under "event"
            det = det["event"]
        markets = det.get("markets", []) if isinstance(det, dict) else []
        keys = sorted({k for m in markets for k in m})
        s.update(event=ev.get("slug"), event_status=st, markets=len(markets), market_keys=keys,
                 quote_samples=[{"type": m.get("sportsMarketType"), "bestAskQuote": m.get("bestAskQuote"),
                                 "bestBidQuote": m.get("bestBidQuote"),
                                 **{k: m.get(k) for k in keys if any(w in k.lower() for w in
                                    ("size", "qty", "quantity", "depth", "liquid", "volume", "interest", "book"))}}
                                for m in markets[:4]])
        if markets:
            m = markets[0]
            tries = []
            for p in PM_BOOK_PATHS:
                path = p.format(id=m.get("id"), slug=m.get("slug"))
                st, body = fetch(PM + path)
                tries.append({"path": path, "status": st, "start": short(body, 600)})
                if st == 200:
                    raw[f"pm_book_{lg}_{p}"] = body
            s["book_paths_tried"] = tries


def kalshi(raw: dict, summ: dict) -> None:
    k = summ.setdefault("kalshi", {})
    st, body = fetch(f"{KX}/series?category=Sports")
    raw["kx_series"] = body
    if isinstance(body, dict):
        ser = body.get("series") or []
        k["series_status"] = st
        k["sports_series_matching"] = sorted(s.get("ticker") for s in ser
                                             if any(w in (s.get("ticker") or "") for w in ("NFL", "NCAAF", "NBA", "NCAAMB", "NCAAB")))[:80]
    else:
        k["series_status"], k["series_body"] = st, short(body, 600)
    for series in KX_SERIES:
        st, body = fetch(f"{KX}/markets?series_ticker={series}&status=open&limit=5")
        mk = body.get("markets", []) if isinstance(body, dict) else []
        rec = {"status": st, "open_markets_returned": len(mk),
               "market_keys": sorted({kk for m in mk for kk in m}),
               "samples": [{kk: m.get(kk) for kk in ("ticker", "title", "yes_ask", "yes_bid", "no_ask", "no_bid",
                                                      "yes_ask_dollars", "yes_bid_dollars", "liquidity", "volume",
                                                      "open_interest", "close_time")} for m in mk[:3]]}
        books = []
        for m in mk[:3]:
            st2, ob = fetch(f"{KX}/markets/{urllib.parse.quote(m.get('ticker', ''))}/orderbook?depth=10")
            raw[f"kx_book_{m.get('ticker')}"] = ob
            books.append({"ticker": m.get("ticker"), "status": st2, "start": short(ob, 800)})
        rec["orderbooks"] = books
        if not mk:
            rec["body_start"] = short(body, 600)
        k[series] = rec


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    raw, summ = {}, {"run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    for name, fn in (("polymarket_us", polymarket), ("kalshi", kalshi)):
        try:
            fn(raw, summ)
        except Exception as e:                       # keep whatever the other exchange gave
            summ[f"{name}_error"] = repr(e)
    with gzip.open(OUT / "raw.json.gz", "wt") as f:
        json.dump(raw, f, default=str)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
