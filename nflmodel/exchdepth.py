"""Dec 15, 2026 (D13): Kalshi depth is run from the private repo rhyman7/kalshi-data (depth.yml) and stored
there. This repo's Polymarket US log ran the other half until Ryan retired it on Dec 30, 2026; keep this file and
polymarketus.py, which kalshi-data's run imports. Never commit Kalshi rows here.
Order-book depth on Kalshi and Polymarket US, record only (Ryan, Dec 1, 2026).

Why. The boards' Kalshi prices (from The Odds API) and the Polymarket US log (`polymarketus.py`) record
a best price with no size behind it, so nothing can say whether a $10 bet would have filled at that
price. Thin books are common (the Dec 1 probe found NFL Kalshi moneylines with 1-2 contracts at the
best ask). This log records, for each market in scope, the size at the best price and the average
price actually paid for $10 and $20, walking the book. Project docs:
`claude/plan-exchange-fillability-check-2026-12-01.md`, `claude/exchange-depth-probe-results-2026-12-01.md`.

Scope (Ryan's choice, Dec 1, 2026: "comparison set only"), games starting within WINDOW_HOURS (12 hours
for college basketball from Dec 10, 2026, Ryan: a full Saturday slate took the step to 17 of its 20
minutes; the comparison needs prices near tip, not a day out):
- Polymarket US: full-game moneylines, spreads, totals and team totals, and player prop rungs whose
  Yes or No ask is 0.50-0.95 (where the Prop Ladder sweet-spot rungs sit). One /v1/markets/{slug}/book
  call per market.
- Kalshi: the game series for each league (moneyline, spread, total; a series that doesn't exist just
  returns nothing). The market list carries the size at the best price; the order book is fetched only
  when the best price doesn't hold $20.

Files: data/exchange_depth/<exchange>/<league>/<UTC date>.csv.gz, one row per market per snapshot (not
deduplicated: depth changes when the price doesn't). Prices are before fees. Record only: nothing on
the boards, ledger, alerts or grades reads these files.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from . import config as C
from . import polymarketus as PM

DIR = C.DATA / "exchange_depth"
WINDOW_HOURS = 24
WINDOW_BY_LEAGUE = {"cbb": 12}   # Dec 10, 2026: headroom under the step's 20-minute limit


def window_hours(league: str) -> int:
    return WINDOW_BY_LEAGUE.get(league, WINDOW_HOURS)
PM_WORKERS = 5          # parallel book requests: about 15-20 a second, under the public 20-25 limit
BAND = (0.50, 0.95)
AMOUNTS = (10, 20)
GAME_LINE_TYPES = {
    "football_team_full_game_winner", "football_team_full_game_spread", "football_team_full_game_total",
    "football_team_points_full_game_total",
    "basketball_team_full_game_winner", "basketball_team_full_game_spread", "basketball_team_full_game_total",
    "basketball_team_total_points",
}
KX = "https://api.elections.kalshi.com/trade-api/v2"
KX_SERIES = {
    "nfl": ["KXNFLGAME", "KXNFLSPREAD", "KXNFLTOTAL"],
    "cfb": ["KXNCAAFGAME", "KXNCAAFSPREAD", "KXNCAAFTOTAL"],
    "nba": ["KXNBAGAME", "KXNBASPREAD", "KXNBATOTAL"],
    "cbb": ["KXNCAAMBGAME", "KXNCAAMBSPREAD", "KXNCAAMBTOTAL"],
}
COLS = ["snapshot", "exchange", "league", "event", "market", "type", "title", "line",
        "yes_ask", "yes_ask_qty", "yes_cost_10", "yes_cost_20",
        "no_ask", "no_ask_qty", "no_cost_10", "no_cost_20"]


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def cost(levels, dollars: float):
    """Average price per contract paid to spend `dollars` buying up `levels` [(price, contracts), ...]
    in any order (cheapest first is taken). None if the book doesn't hold that much."""
    lv = sorted((p, q) for p, q in levels if p is not None and q and 0 < p < 1 and q > 0)
    spent, got = 0.0, 0.0
    for p, q in lv:
        take = min(q, (dollars - spent) / p)
        spent += take * p
        got += take
        if spent >= dollars - 1e-9:
            return round(spent / got, 4)
    return None


def _row(snapshot, exchange, league, event, market, typ, title, line, yes_lv, no_lv):
    ya = min((p for p, q in yes_lv if q and q > 0), default=None)
    na = min((p for p, q in no_lv if q and q > 0), default=None)
    return {"snapshot": snapshot, "exchange": exchange, "league": league, "event": event, "market": market,
            "type": typ, "title": title, "line": line,
            "yes_ask": ya, "yes_ask_qty": sum(q for p, q in yes_lv if p == ya) if ya is not None else None,
            **{f"yes_cost_{d}": cost(yes_lv, d) for d in AMOUNTS},
            "no_ask": na, "no_ask_qty": sum(q for p, q in no_lv if p == na) if na is not None else None,
            **{f"no_cost_{d}": cost(no_lv, d) for d in AMOUNTS}}


# ---- Polymarket US ---------------------------------------------------------------------------------

def pm_in_scope(m: dict) -> bool:
    t = m.get("sportsMarketType")
    if t not in PM.KEEP_TYPES or m.get("closed"):
        return False
    if t in GAME_LINE_TYPES:
        return True
    ask, bid = PM._num(m.get("bestAskQuote")), PM._num(m.get("bestBidQuote"))
    no_ask = None if bid is None else 1 - bid
    return any(x is not None and BAND[0] <= x <= BAND[1] for x in (ask, no_ask))


def pm_book_levels(book: dict):
    """Yes-buy and No-buy levels from a /v1/markets/{slug}/book answer. Buying No = selling Yes into
    the bids, at 1 - bid."""
    md = (book or {}).get("marketData") or {}
    yes = [(PM._num(o.get("px")), _f(o.get("qty"))) for o in md.get("offers") or []]
    no = [(None if PM._num(b.get("px")) is None else round(1 - PM._num(b.get("px")), 4), _f(b.get("qty")))
          for b in md.get("bids") or []]
    return yes, no


def polymarket(league: str, now: dt.datetime, getter=PM.get, workers: int = PM_WORKERS) -> list[dict]:
    stamp = now.strftime("%Y-%m-%d %H:%M")
    end = now + dt.timedelta(hours=window_hours(league))
    todo = []
    for e in PM.upcoming(league, now, getter):
        s = e.get("startTime") or e.get("startDate")
        if not s or dt.datetime.fromisoformat(s.replace("Z", "+00:00")) > end:
            continue
        try:
            ev = getter(f"/v1/events/{e['id']}").get("event") or {}
        except Exception as exc:
            print(f"  depth polymarket {league} event {e.get('id')}: {exc}", flush=True)
            continue
        todo += [(ev, m) for m in ev.get("markets") or [] if pm_in_scope(m)]

    def one(item):
        ev, m = item
        try:
            yes, no = pm_book_levels(getter(f"/v1/markets/{m.get('slug')}/book"))
        except Exception as exc:
            print(f"  depth polymarket {m.get('slug')}: {exc}", flush=True)
            return None
        return _row(stamp, "polymarket_us", league, ev.get("slug"), m.get("slug"),
                    m.get("sportsMarketType"), m.get("title"), m.get("line"), yes, no)

    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = [r for r in pool.map(one, todo) if r is not None]
    print(f"  depth polymarket {league}: {len(todo)} markets in scope, {len(rows)} books", flush=True)
    return rows


# ---- Kalshi ----------------------------------------------------------------------------------------

def kx_get(path: str, params: dict | None = None, opener=urllib.request.urlopen):
    url = KX + path + ("?" + urllib.parse.urlencode(params) if params else "")
    last = None
    for wait in (0, 2, 6, 15):
        time.sleep(wait + 0.12)                     # well under the public rate limit
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fb-value-board", "Accept": "application/json"})
            with opener(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {}
            last = exc
        except Exception as exc:                    # 429, 5xx, network: retry
            last = exc
    raise RuntimeError(f"{url}: {last}")


def kx_book_levels(book: dict):
    """Yes-buy and No-buy levels from /markets/{ticker}/orderbook. Kalshi lists bids on each side: buying
    Yes takes a No bid at 1 - its price, and the other way round."""
    ob = (book or {}).get("orderbook_fp") or {}
    yes = [(round(1 - _f(p), 4), _f(q)) for p, q in ob.get("no_dollars") or [] if _f(p) is not None]
    no = [(round(1 - _f(p), 4), _f(q)) for p, q in ob.get("yes_dollars") or [] if _f(p) is not None]
    return yes, no


def _kx_time(m: dict):
    for k in ("occurrence_datetime", "expected_expiration_time"):
        if m.get(k):
            return dt.datetime.fromisoformat(str(m[k]).replace("Z", "+00:00"))
    return None


def kalshi(league: str, now: dt.datetime, getter=kx_get) -> list[dict]:
    stamp = now.strftime("%Y-%m-%d %H:%M")
    end = now + dt.timedelta(hours=window_hours(league) + 4)   # the listed time can be the expected finish
    rows = []
    for series in KX_SERIES[league]:
        cursor, markets = None, []
        for _ in range(20):
            got = getter("/markets", {"series_ticker": series, "status": "open", "limit": 200,
                                      **({"cursor": cursor} if cursor else {})})
            markets += got.get("markets") or []
            cursor = got.get("cursor")
            if not cursor:
                break
        kept = 0
        for m in markets:
            t = _kx_time(m)
            if t is None or not now < t <= end:
                continue
            ya, ys = _f(m.get("yes_ask_dollars")), _f(m.get("yes_ask_size_fp"))
            yb, bs = _f(m.get("yes_bid_dollars")), _f(m.get("yes_bid_size_fp"))
            na = None if yb is None else round(1 - yb, 4)
            yes, no = [(ya, ys)], [(na, bs)]
            deep = max(AMOUNTS)
            if not all(p and q and p * q >= deep for p, q in (yes[0], no[0])):
                try:
                    yes, no = kx_book_levels(getter(f"/markets/{urllib.parse.quote(m['ticker'])}/orderbook", {"depth": 30}))
                except Exception as exc:
                    print(f"  depth kalshi {m.get('ticker')}: {exc}")
            rows.append(_row(stamp, "kalshi", league, m.get("event_ticker"), m.get("ticker"), series,
                             m.get("title"), _f(m.get("floor_strike")), yes, no))
            kept += 1
        print(f"  depth kalshi {league} {series}: {len(markets)} open, {kept} in the window", flush=True)
    return rows


# ---- storage ---------------------------------------------------------------------------------------

def store(rows: list[dict], root: Path = DIR) -> int:
    if not rows:
        return 0
    df = pd.DataFrame(rows, columns=COLS)
    n = 0
    for (ex, lg), g in df.groupby(["exchange", "league"]):
        path = root / ex / lg / f"{str(g['snapshot'].iloc[0])[:10]}.csv.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLS)
        pd.concat([old, g], ignore_index=True).to_csv(path, index=False, compression="gzip")
        n += len(g)
    return n


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Kalshi and Polymarket US order-book depth, record only")
    ap.add_argument("--leagues", default="nfl,cfb,nba,cbb")
    ap.add_argument("--exchanges", default="kalshi,polymarket_us")
    a = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    ok = False
    for lg in [x for x in a.leagues.split(",") if x in KX_SERIES]:
        for ex, fn in (("kalshi", kalshi), ("polymarket_us", polymarket)):
            if ex not in a.exchanges.split(","):
                continue
            try:
                n = store(fn(lg, now))
                ok = True
                print(f"  depth {ex} {lg}: {n} rows", flush=True)
            except Exception as exc:
                print(f"  depth {ex} {lg}: failed ({exc})", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
