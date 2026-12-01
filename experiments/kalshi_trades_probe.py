"""Probe: does Kalshi's public API give trade prints for game markets, and how far back? (Ryan, Dec 1, 2026)

Step M0 of the maker-fill addendum in the Project doc `claude/plan-exchange-fillability-check-2026-12-01.md`.
The boards show a price to post on Kalshi ("Post on Kalshi at Xc", odds.kalshi_post_at). Nothing has
measured how often such a resting order would fill, or how the filled ones turn out. A cautious fill
test needs only trade prints: a resting buy at P certainly filled if a later trade printed below P.
Before building that, find out what the public API returns.

    python experiments/kalshi_trades_probe.py

Kalshi (api.elections.kalshi.com/trade-api/v2, no key):
  1. For the NFL and college football game series (and the NBA, for the basketball boards): a few open
     markets and a few settled ones from different weeks (close times about 1, 3 and 6 weeks back), to
     see how far back settled markets and their trades can be read.
  2. For each market: /markets/trades?ticker=...  (first page and, if a cursor comes back, how many
     pages up to a small cap), the keys on a trade, the first and last trade times, and a few samples.
  3. The candlestick endpoint for the same markets, as a fallback if trades are not served.

Writes experiments/out/kalshi_trades_probe/ (raw.json.gz, summary.json). Research only: no key, no Odds
API credits, nothing here feeds the boards, the ledger, the alerts or the grades.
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

KX = "https://api.elections.kalshi.com/trade-api/v2"
OUT = Path(__file__).resolve().parent / "out" / "kalshi_trades_probe"
SERIES = ["KXNFLGAME", "KXNCAAFGAME", "KXNBAGAME"]
WEEKS_BACK = [1, 3, 6]
MAX_PAGES = 5


def fetch(url: str) -> tuple[int, object]:
    """(HTTP status, parsed JSON or the first 2,000 characters of text). Never raises."""
    time.sleep(0.2)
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


def short(obj, n=800):
    s = json.dumps(obj, default=str) if not isinstance(obj, str) else obj
    return s[:n]


def trades(ticker: str, raw: dict) -> dict:
    """Every page up to MAX_PAGES of /markets/trades for one market."""
    rec = {"pages": 0, "trades": 0}
    cursor, first, last, keys, samples = "", None, None, set(), []
    for _ in range(MAX_PAGES):
        url = f"{KX}/markets/trades?ticker={urllib.parse.quote(ticker)}&limit=1000" + (f"&cursor={urllib.parse.quote(cursor)}" if cursor else "")
        st, body = fetch(url)
        rec["status"] = st
        if not isinstance(body, dict):
            rec["body_start"] = short(body)
            break
        tr = body.get("trades") or []
        rec["pages"] += 1
        rec["trades"] += len(tr)
        if rec["pages"] == 1:
            raw[f"trades_{ticker}"] = body
            samples = tr[:3]
        for t in tr:
            keys |= set(t)
            ts = t.get("created_time") or t.get("ts")
            if ts:
                first = ts if first is None or str(ts) < str(first) else first
                last = ts if last is None or str(ts) > str(last) else last
        cursor = body.get("cursor") or ""
        if not cursor or not tr:
            break
    rec.update(more_pages=bool(cursor), first_trade=first, last_trade=last, trade_keys=sorted(keys), samples=samples)
    return rec


def candles(series: str, m: dict, raw: dict) -> dict:
    close = m.get("close_time") or m.get("expiration_time") or ""
    try:
        end = int(dt.datetime.fromisoformat(close.replace("Z", "+00:00")).timestamp())
    except ValueError:
        end = int(time.time())
    end = min(end, int(time.time()))
    start = end - 3 * 86400
    t = urllib.parse.quote(m.get("ticker", ""))
    st, body = fetch(f"{KX}/series/{series}/markets/{t}/candlesticks?start_ts={start}&end_ts={end}&period_interval=60")
    cs = body.get("candlesticks") if isinstance(body, dict) else None
    if st == 200:
        raw[f"candles_{m.get('ticker')}"] = body
    return {"status": st, "candles": len(cs) if cs else 0, "first": short(cs[0], 500) if cs else short(body, 300)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    raw, summ = {}, {"run_utc": now.isoformat(timespec="seconds")}
    for series in SERIES:
        s = summ.setdefault(series, {})
        picks = []
        st, body = fetch(f"{KX}/markets?series_ticker={series}&status=open&limit=4")
        mk = body.get("markets", []) if isinstance(body, dict) else []
        s["open"] = {"status": st, "returned": len(mk)}
        picks += [("open", m) for m in mk[:2]]
        for w in WEEKS_BACK:
            hi = int((now - dt.timedelta(weeks=w)).timestamp())
            lo = hi - 7 * 86400
            st, body = fetch(f"{KX}/markets?series_ticker={series}&status=settled&min_close_ts={lo}&max_close_ts={hi}&limit=4")
            mk = body.get("markets", []) if isinstance(body, dict) else []
            s[f"settled_{w}w_back"] = {"status": st, "returned": len(mk), "body_start": "" if mk else short(body, 300)}
            picks += [(f"settled_{w}w", m) for m in mk[:2]]
        out = []
        for kind, m in picks:
            rec = {"kind": kind, **{k: m.get(k) for k in ("ticker", "title", "status", "open_time", "close_time", "volume", "result",
                                                           "yes_bid_dollars", "yes_ask_dollars", "last_price_dollars")}}
            rec["trades"] = trades(m.get("ticker", ""), raw)
            rec["candlesticks"] = candles(series, m, raw)
            out.append(rec)
        s["markets"] = out
    with gzip.open(OUT / "raw.json.gz", "wt") as f:
        json.dump(raw, f, default=str)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
