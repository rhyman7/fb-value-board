"""Would a resting (maker) order on Kalshi have filled, and how did the filled ones do? (Ryan, Dec 1, 2026)

Dec 15, 2026 (open item D13): run from the private repo rhyman7/kalshi-data (workflow maker-fill.yml), which
keeps the raw rows, markets and candles. Never commit those files here: this repo is public and Kalshi's
Developer Agreement 3.1 bars sharing its API data. Only a scored summary may be copied here.

Step M1 of the maker-fill check. The rule was fixed before any fill data was read, in the Project doc
`claude/plan-kalshi-maker-fill-measurement-2026-12-01.md` (Ryan chose option A). A measurement, not a
model test: nothing here feeds the boards, the ledger, the alerts or the grades. No key, no Odds API credits.

    python experiments/kalshi_maker_fill.py             # fetch from Kalshi, then analyse (GitHub Action)
    python experiments/kalshi_maker_fill.py --analyze   # re-analyse the saved fetch, no network

Forward test (Dec 2, 2026; rule in claude/plan-kalshi-resting-order-forward-test-2026-12-02.md): games kicking off
in a window, fetched now and analysed later by experiments/kalshi_habits_forward.py. --fetch-only saves the rows,
the market list and the candles and computes no fill or result, so nothing is read before the analysis run.

    python experiments/kalshi_maker_fill.py --start 2026-12-01 --end 2026-12-20 --out forward_1 --fetch-only
    python experiments/kalshi_maker_fill.py --start 2026-12-21 --end 2027-01-10 --out forward_2 --fetch-only

Rows: the stored Market lines snapshots (data/market/<league>_<month>.csv), NFL and college football, Oct 30,
2026 on, before kickoff, for finished games. The files hold a row only when a quote changed, so each book's
quote stands until its next row; a row here is a time at which Kalshi's or Pinnacle's quote changed. One row
per game, market, side, line and such time; a later row for the same bet is kept only if its posted price changed.

Posted price (option A): the highest whole cent that is +EV after the maker fee against Pinnacle's no-vig
chance at that snapshot (odds.kalshi_post_at), de-vigged as the board does (power on moneylines, proportional
on spreads and totals). Spreads and totals only when Pinnacle is on the same line. The board's own post-at
price is not stored, so this can sit a cent or two from what the board showed.

The order: moneyline = Yes on the team's market; spread at a negative line = Yes on "team wins by over X",
at a positive line = No on the other team's market at X; over = Yes on the total, under = No. Rows whose
posted price is at or above Kalshi's quote in the same snapshot are not resting orders: counted, left out.

Fill, from Kalshi's hourly candlesticks, over whole hours that start after the snapshot and end by kickoff:
  certain   a trade strictly through the posted price (Yes at P: lowest Yes trade < P; No at Q: highest Yes
            trade > 100 - Q)
  possible  a trade at exactly the posted price, none through it
  none      neither

Reported by league, market and gap below the quote (1c, 2-3c, 4c+): the three shares; hours to the first
certain fill; and per $1 risked, for the maker order and for taking the quote at the same snapshot, the EV at
posting (Pinnacle no-vig then), at Kalshi's last pregame price (bid/ask midpoint at the close of the last
whole hour before kickoff), at Pinnacle's no-vig close (last pregame snapshot on the same line) and the
realized return (Kalshi's settlement), with standard errors clustered by game.

Writes experiments/out/kalshi_maker_fill/: rows.csv.gz, markets.json.gz, candles.json.gz, summary.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nflmodel import odds as O  # noqa: E402

KX = "https://api.elections.kalshi.com/trade-api/v2"
OUT = Path(__file__).resolve().parent / "out" / "kalshi_maker_fill"
MARKET_DIR = ROOT / "data" / "market"
START = "2026-10-30"           # Dec 1 measurement: snapshots from this date (defaults unchanged)
KICK_LO = KICK_HI = None       # forward test: kickoff window in seconds, set by --start / --end
SERIES = {"nfl": {"h2h": "KXNFLGAME", "spreads": "KXNFLSPREAD", "totals": "KXNFLTOTAL"},
          "cfb": {"h2h": "KXNCAAFGAME", "spreads": "KXNCAAFSPREAD", "totals": "KXNCAAFTOTAL"}}
FINISHED_HOURS = 8            # a game counts as finished this long after kickoff
WORKERS = 4
ET = ZoneInfo("America/New_York")
MONTHS = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
OTHER = {"home": "away", "away": "home"}


# ---- rows from the stored snapshots (no network) ------------------------------------------------------

EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def secs(col) -> pd.Series:
    return (pd.to_datetime(col, utc=True) - EPOCH) // pd.Timedelta("1s")


def load_snapshots(league: str) -> pd.DataFrame:
    files = sorted(MARKET_DIR.glob(f"{league}_2026-*.csv")) + sorted(MARKET_DIR.glob(f"{league}_2027-*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d["book"].isin(["kalshi", "pinnacle"]) & (d["snapshot"] >= START)].copy()
    d["t0"] = secs(d["snapshot"])
    d["tk"] = secs(d["commence"])
    if KICK_LO is not None:                      # forward test: only games kicking off in the window
        d = d[(d["tk"] >= KICK_LO) & (d["tk"] < KICK_HI)].copy()
    d["line"] = d["line"].astype(float)
    return d


def timeline(d: pd.DataFrame) -> pd.DataFrame:
    """The snapshots store a row only when it changed (market.py), so a quote stands until its next row.
    One row per game, market and time at which Kalshi or Pinnacle changed, holding each book's standing
    price and line for both sides, with Pinnacle's no-vig chance (the board's de-vig methods)."""
    d = d.sort_values("t0")
    d["key"] = d["book"] + "|" + np.where(d["side"].isin(["home", "over"]), "a", "b")
    idx = ["event_id", "market", "t0"]
    w = pd.concat({v: d.pivot_table(index=idx, columns="key", values=v, aggfunc="last") for v in ("price", "line")}, axis=1)
    w.columns = [f"{v}_{k}" for v, k in w.columns]
    for c in [f"{v}_{b}|{x}" for v in ("price", "line") for b in ("kalshi", "pinnacle") for x in "ab"]:
        if c not in w:
            w[c] = np.nan
    w = w.sort_index().groupby(level=["event_id", "market"]).ffill().reset_index()
    ml = (w["market"] == "h2h").to_numpy()
    pa, pb = w["price_pinnacle|a"].to_numpy(float), w["price_pinnacle|b"].to_numpy(float)
    ok = ~np.isnan(pa) & ~np.isnan(pb)
    sp = (w["market"] == "spreads").to_numpy()
    lb = np.where(sp, -w["line_pinnacle|b"].to_numpy(float), w["line_pinnacle|b"].to_numpy(float))
    ok &= ml | np.isclose(w["line_pinnacle|a"].to_numpy(float), lb)           # both sides on one line
    sa, sb = np.where(ok, pa, -110.0), np.where(ok, pb, -110.0)
    fa_p, fb_p = O.no_vig_power(sa, sb)
    fa_n, fb_n = O.no_vig(sa, sb)
    w["fair_a"] = np.where(ok, np.where(ml, fa_p, fa_n), np.nan)
    w["fair_b"] = np.where(ok, np.where(ml, fb_p, fb_n), np.nan)
    return w


def sides(w: pd.DataFrame, book: str) -> pd.DataFrame:
    """Long form: one row per side, with that book's standing price and line and Pinnacle's fair chance."""
    out = []
    for x in "ab":
        side = np.where(w["market"] == "totals", "over" if x == "a" else "under", "home" if x == "a" else "away")
        out.append(pd.DataFrame({"event_id": w["event_id"], "market": w["market"], "t0": w["t0"], "side": side,
                                 "line": w[f"line_{book}|{x}"], "price": w[f"price_{book}|{x}"],
                                 "pin_line": w[f"line_pinnacle|{x}"], "fair": w[f"fair_{x}"]}))
    return pd.concat(out, ignore_index=True)


def build_rows(league: str, now: int) -> tuple[pd.DataFrame, dict]:
    d = load_snapshots(league)
    meta = d.drop_duplicates("event_id")[["event_id", "tk", "commence", "home_name", "away_name"]]
    w = timeline(d)
    k = sides(w, "kalshi").merge(meta, on="event_id")
    k = k[k["price"].notna()]
    acc = {"kalshi_states": k.groupby("market").size().to_dict()}
    k = k[(k["t0"] < k["tk"]) & (k["tk"] + FINISHED_HOURS * 3600 < now)]
    acc["pregame_and_finished"] = k.groupby("market").size().to_dict()
    same = k["fair"].notna() & ((k["market"] == "h2h") | np.isclose(k["line"].astype(float), k["pin_line"].astype(float)))
    k = k[same].copy()
    acc["pinnacle_same_line"] = k.groupby("market").size().to_dict()
    k["lkey"] = k["line"].fillna(0.0).round(2)
    k["post"] = [O.kalshi_post_at(f)["post_at"] for f in k["fair"]]
    k["ask"] = np.round(O.implied_prob(k["price"].to_numpy(float)) * 100, 1)
    k = k[k["post"].notna()].copy()
    k["post"] = k["post"].astype(int)
    k["gap"] = k["ask"] - k["post"]
    acc["at_or_above_quote"] = k[k["gap"] < 0.5].groupby("market").size().to_dict()
    k = k[k["gap"] >= 0.5].sort_values(["event_id", "market", "side", "lkey", "t0"])
    grp = k.groupby(["event_id", "market", "side", "lkey"])["post"]
    k = k[grp.shift() != k["post"]].copy()          # first row of a bet, and later ones whose posted price changed
    acc["after_dedup"] = k.groupby("market").size().to_dict()
    # Pinnacle's no-vig close on the same line: the last pregame time Pinnacle stood on it
    f2 = sides(w, "pinnacle").merge(meta[["event_id", "tk"]], on="event_id")
    f2 = f2[f2["fair"].notna() & (f2["t0"] < f2["tk"])].copy()
    f2["lkey"] = f2["pin_line"].fillna(0.0).round(2)
    f2 = f2.sort_values("t0").groupby(["event_id", "market", "side", "lkey"]).tail(1)
    k = k.merge(f2[["event_id", "market", "side", "lkey", "fair", "t0"]].rename(columns={"fair": "fair_close", "t0": "t_close"}),
                on=["event_id", "market", "side", "lkey"], how="left")
    k["league"] = league
    k["snapshot"] = pd.to_datetime(k["t0"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M")
    cols = ["league", "snapshot", "t0", "tk", "event_id", "commence", "home_name", "away_name", "market", "side", "line", "price", "ask", "fair", "post", "gap", "fair_close", "t_close"]
    return k[cols].reset_index(drop=True), acc


# ---- Kalshi ------------------------------------------------------------------------------------------

def fetch(path: str, params: dict | None = None, tries: int = 5):
    """(status, parsed JSON or text). Backs off on 429 and network errors; never raises."""
    url = KX + path + ("?" + urllib.parse.urlencode(params) if params else "")
    st, body = -1, ""
    for i in range(tries):
        time.sleep(0.1)
        req = urllib.request.Request(url, headers={"User-Agent": "fb-value-board", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.status, json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            st, body = e.code, e.read().decode("utf-8", "replace")[:500]
            if e.code not in (429, 500, 502, 503, 504):
                return st, body
        except Exception as e:                       # network, timeout, bad JSON
            st, body = -1, repr(e)
        time.sleep(1.5 * (i + 1))
    return st, body


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def list_markets(series: str, lo: int, hi: int, log: dict) -> list[dict]:
    out, cursor, pages = [], "", 0
    while pages < 200:
        p = {"series_ticker": series, "status": "settled", "min_close_ts": lo, "max_close_ts": hi, "limit": 1000}
        if cursor:
            p["cursor"] = cursor
        st, body = fetch("/markets", p)
        if not isinstance(body, dict):
            log[f"list_{series}_error"] = {"status": st, "body": str(body)[:300], "page": pages}
            break
        pages += 1
        for m in body.get("markets") or []:
            out.append({"ticker": m.get("ticker"), "event": m.get("event_ticker"), "title": m.get("title"),
                        "yes_sub_title": m.get("yes_sub_title"), "strike": _f(m.get("floor_strike")),
                        "result": m.get("result"), "close_time": m.get("close_time")})
        cursor = body.get("cursor") or ""
        if not cursor or not body.get("markets"):
            break
    log[f"list_{series}"] = {"pages": pages, "markets": len(out)}
    return out


def candles(series: str, ticker: str, start: int, end: int):
    """Compact hourly candles [end_ts, low, high, close, bid_close, ask_close, volume] (Yes prices, dollars)."""
    st, body = fetch(f"/series/{series}/markets/{urllib.parse.quote(ticker)}/candlesticks",
                     {"start_ts": start, "end_ts": end, "period_interval": 60})
    if not isinstance(body, dict):
        return {"status": st, "error": str(body)[:200], "c": []}
    out = []
    for c in body.get("candlesticks") or []:
        pr, bid, ask = c.get("price") or {}, c.get("yes_bid") or {}, c.get("yes_ask") or {}
        out.append([c.get("end_period_ts"), _f(pr.get("low_dollars")), _f(pr.get("high_dollars")), _f(pr.get("close_dollars")),
                    _f(bid.get("close_dollars")), _f(ask.get("close_dollars")), _f(c.get("volume_fp"))])
    return {"status": st, "c": out}


# ---- matching board games to Kalshi events -----------------------------------------------------------

def norm(name: str) -> list[str]:
    s = re.sub(r"[.()']", " ", str(name).lower()).replace("&", " & ")
    return ["state" if t == "st" else t for t in s.split()]


def name_score(kalshi: str, board: str) -> float:
    """Tokens of the Kalshi name that lead the board's name (the last may be cut short: 'Los Angeles C'); 0 = no match."""
    a, b = norm(kalshi), norm(board)
    if not a or len(a) > len(b):
        return 0
    if a[:-1] != b[:len(a) - 1] or not b[len(a) - 1].startswith(a[-1]):
        return 0
    return len(a) + (0.5 if b[len(a) - 1] == a[-1] else 0.0)


def event_date(event_ticker: str):
    m = re.match(r"^[A-Z0-9]+-(\d{2})([A-Z]{3})(\d{2})", str(event_ticker))
    if not m or m.group(2) not in MONTHS:
        return None
    return dt.date(2000 + int(m.group(1)), MONTHS[m.group(2)], int(m.group(3)))


def suffix(event_ticker: str) -> str:
    return str(event_ticker).split("-", 1)[1] if "-" in str(event_ticker) else str(event_ticker)


def team_of(title: str) -> str | None:
    m = re.match(r"^(.*?) wins\b", str(title))
    return m.group(1).strip() if m else None


def match_events(games: pd.DataFrame, game_markets: list[dict]) -> tuple[dict, dict]:
    """event_id -> {"suffix", "names": {kalshi name: side}, "how"}; plus a log."""
    ev = {}
    for m in game_markets:
        t = team_of(m["title"]) or m.get("yes_sub_title")
        if t:
            ev.setdefault(suffix(m["event"]), {"date": event_date(m["event"]), "names": set()})["names"].add(t)
    ev = {s: e for s, e in ev.items() if e["date"] and len(e["names"]) == 2}
    games = games.copy()
    games["date"] = [pd.Timestamp(t, unit="s", tz="UTC").tz_convert(ET).date() for t in games["tk"]]
    out, used = {}, set()

    def cands(e, exact):
        return games[[d == e["date"] if exact else abs((d - e["date"]).days) <= 1 for d in games["date"]]]

    for exact in (True, False):                       # both names, same day first, then a day either side
        for s, e in ev.items():
            if s in used:
                continue
            a, b = sorted(e["names"])
            best = []
            for g in cands(e, exact).itertuples():
                if g.event_id in out:
                    continue
                for (na, nb) in ((a, b), (b, a)):
                    sc = (name_score(na, g.home_name), name_score(nb, g.away_name))
                    if all(sc):
                        best.append((sum(sc), g.event_id, {na: "home", nb: "away"}))
            best.sort(key=lambda x: -x[0])
            if best and (len(best) == 1 or best[0][0] > best[1][0]):
                out[best[0][1]] = {"suffix": s, "names": best[0][2], "how": "both names" + ("" if exact else ", date off by one")}
                used.add(s)
    one = {}                                          # one name only, same day, unique both ways
    for s, e in ev.items():
        if s in used:
            continue
        for g in cands(e, True).itertuples():
            if g.event_id in out:
                continue
            for n in e["names"]:
                for side, board in (("home", g.home_name), ("away", g.away_name)):
                    if name_score(n, board):
                        other = next(x for x in e["names"] if x != n)
                        one.setdefault(s, []).append((g.event_id, {n: side, other: OTHER[side]}))
    claimed = {}
    for s, c in one.items():
        if len({x[0] for x in c}) == 1:
            claimed.setdefault(c[0][0], []).append((s, c[0][1]))
    for gid, c in claimed.items():
        if len(c) == 1:
            out[gid] = {"suffix": c[0][0], "names": c[0][1], "how": "one name"}
            used.add(c[0][0])
    log = {"kalshi_events": len(ev), "board_games": len(games), "matched": len(out),
           "how": pd.Series([v["how"] for v in out.values()]).value_counts().to_dict() if out else {},
           "unmatched_games": sorted(f"{g.date} {g.away_name} at {g.home_name}" for g in games.itertuples() if g.event_id not in out)[:400],
           "unmatched_kalshi": sorted(f"{e['date']} {' / '.join(sorted(e['names']))}" for s, e in ev.items() if s not in used)[:400]}
    return out, log


def assign_tickers(rows: pd.DataFrame, matched: dict, markets: dict) -> pd.DataFrame:
    """Add ticker, series, order side (yes/no) and Kalshi's result to each row; blank where not found."""
    idx = {}
    for kind, ms in markets.items():
        for m in ms:
            s = suffix(m["event"])
            if kind == "totals":
                if m["strike"] is not None:
                    idx[(kind, s, None, round(m["strike"], 1))] = m
            else:
                t = team_of(m["title"]) or m.get("yes_sub_title")
                if t:
                    idx[(kind, s, t, None if kind == "h2h" else (round(m["strike"], 1) if m["strike"] is not None else None))] = m
    tick, order, res, why = [], [], [], []
    for r in rows.itertuples():
        e = matched.get(r.event_id)
        if not e:
            tick.append(None); order.append(None); res.append(None); why.append("game not matched"); continue
        by_side = {v: k for k, v in e["names"].items()}
        if r.market == "h2h":
            key, o = ("h2h", e["suffix"], by_side.get(r.side), None), "yes"
        elif r.market == "totals":
            key, o = ("totals", e["suffix"], None, round(r.line, 1)), ("yes" if r.side == "over" else "no")
        elif r.line < 0:
            key, o = ("spreads", e["suffix"], by_side.get(r.side), round(-r.line, 1)), "yes"
        else:
            key, o = ("spreads", e["suffix"], by_side.get(OTHER[r.side]), round(r.line, 1)), "no"
        m = idx.get(key)
        tick.append(m["ticker"] if m else None); order.append(o); res.append(m["result"] if m else None)
        why.append("" if m else "no Kalshi market for that team and line")
    return rows.assign(ticker=tick, order=order, result=res, unmatched=why,
                       how=[(matched.get(e) or {}).get("how") for e in rows["event_id"]])


# ---- fills and the report ----------------------------------------------------------------------------

def fills(rows: pd.DataFrame, cand: dict) -> pd.DataFrame:
    fill, hours, kclose, n_hours, quote_gap = [], [], [], [], []
    for r in rows.itertuples():
        cs = (cand.get(r.ticker) or {}).get("c") or []
        win = [c for c in cs if c[0] is not None and c[0] - 3600 >= r.t0 and c[0] <= r.tk]
        n_hours.append(len(win))
        # the board's quote against Kalshi's own book in the hour of the snapshot (a matching check)
        at = [c for c in cs if c[0] is not None and c[0] - 3600 <= r.t0 < c[0]]
        q = None
        if at:
            side_ask = at[0][5] if r.order == "yes" else (None if at[0][4] is None else 1 - at[0][4])
            q = None if side_ask is None else round(r.ask - side_ask * 100, 1)
        quote_gap.append(q)
        pre = [c for c in cs if c[0] is not None and c[0] <= r.tk]
        kc = None
        for c in reversed(pre):
            if c[4] is not None and c[5] is not None and 0 < c[4] < c[5] < 1:
                kc = (c[4] + c[5]) / 2
                break
            if c[3] is not None:
                kc = c[3]
                break
        kclose.append(None if kc is None else (kc if r.order == "yes" else 1 - kc))
        if not win:
            fill.append(None); hours.append(None); continue
        p = r.post / 100.0
        state, first = "none", None
        for c in win:
            lo, hi = c[1], c[2]
            if lo is None or hi is None:
                continue
            through = lo < p - 1e-9 if r.order == "yes" else hi > 1 - p + 1e-9
            touch = lo <= p + 1e-9 if r.order == "yes" else hi >= 1 - p - 1e-9
            if through:
                state, first = "certain", (c[0] - r.t0) / 3600.0
                break
            if touch:
                state = "possible"
        fill.append(state); hours.append(first)
    out = rows.assign(fill=fill, hours_to_fill=hours, kalshi_close=kclose, window_hours=n_hours, quote_vs_book=quote_gap)
    won = np.where(out["result"].isin(["yes", "no"]), (out["result"] == out["order"]).astype(float), np.nan)
    p, a = out["post"] / 100.0, out["ask"] / 100.0
    for tag, cost in (("mk", p + O.kalshi_fee(p, True)), ("tk", a + O.kalshi_fee(a, False))):
        out[f"{tag}_ev_post"] = out["fair"] / cost - 1
        out[f"{tag}_ev_kclose"] = out["kalshi_close"].astype(float) / cost - 1
        out[f"{tag}_ev_pclose"] = out["fair_close"] / cost - 1
        out[f"{tag}_ret"] = won / cost - 1
    return out


def mean_se(x: pd.Series, g: pd.Series) -> dict | None:
    ok = x.notna()
    x, g = x[ok].astype(float), g[ok]
    if len(x) == 0:
        return None
    m = float(x.mean())
    G = g.nunique()
    if G < 2:
        return {"mean": round(m, 4), "se": None, "n": int(len(x)), "games": int(G)}
    s = (x - m).groupby(g).sum()
    se = float(np.sqrt(G / (G - 1) * (s ** 2).sum()) / len(x))
    return {"mean": round(m, 4), "se": round(se, 4), "n": int(len(x)), "games": int(G)}


def block(d: pd.DataFrame) -> dict:
    n = len(d)
    out = {"rows": n, "games": int(d["event_id"].nunique())}
    if not n:
        return out
    for s in ("certain", "possible", "none"):
        out[f"share_{s}"] = round(float((d["fill"] == s).mean()), 4)
    c = d[d["fill"] == "certain"]
    if len(c):
        h = c["hours_to_fill"].astype(float)
        out["hours_to_certain_fill"] = {"q25": round(float(h.quantile(.25)), 1), "median": round(float(h.median()), 1), "q75": round(float(h.quantile(.75)), 1)}
    for name, sub in (("certain", c), ("possible", d[d["fill"] == "possible"]), ("none", d[d["fill"] == "none"])):
        b = {}
        for tag in ("mk", "tk"):
            for k in ("ev_post", "ev_kclose", "ev_pclose", "ret"):
                b[f"{tag}_{k}"] = mean_se(sub[f"{tag}_{k}"], sub["event_id"])
        b["mk_drop_post_to_kclose"] = mean_se(sub["mk_ev_post"] - sub["mk_ev_kclose"], sub["event_id"])
        b["mk_drop_post_to_pclose"] = mean_se(sub["mk_ev_post"] - sub["mk_ev_pclose"], sub["event_id"])
        b["mk_minus_tk_ret"] = mean_se(sub["mk_ret"] - sub["tk_ret"], sub["event_id"])
        out[name] = b
    return out


def gap_bucket(g: float) -> str:
    return "1c" if g < 1.5 else ("2-3c" if g < 3.5 else "4c+")


def analyse(rows: pd.DataFrame) -> dict:
    d = rows[rows["fill"].notna()].copy()
    d["bucket"] = [gap_bucket(g) for g in d["gap"]]
    rep = {"all": block(d)}
    for lg, a in d.groupby("league"):
        rep[lg] = {"all": block(a)}
        for mk, b in a.groupby("market"):
            rep[lg][mk] = {"all": block(b), **{bk: block(c) for bk, c in b.groupby("bucket")}}
        rep[lg]["by_gap"] = {bk: block(c) for bk, c in a.groupby("bucket")}
    q = d["quote_vs_book"].dropna().astype(float)
    rep["matching_check"] = {"rows_with_book_in_snapshot_hour": int(len(q)),
                             "share_within_2c": round(float((q.abs() <= 2).mean()), 4) if len(q) else None,
                             "median_abs_gap_c": round(float(q.abs().median()), 2) if len(q) else None,
                             "by_how": {h: round(float((g["quote_vs_book"].dropna().astype(float).abs() <= 2).mean()), 4)
                                        for h, g in d.groupby("how") if g["quote_vs_book"].notna().any()}}
    return rep


def accounting(rows: pd.DataFrame) -> dict:
    out = {}
    for (lg, mk), g in rows.groupby(["league", "market"]):
        out[f"{lg} {mk}"] = {"rows_after_dedup": int(len(g)), "game_matched": int((g["unmatched"] != "game not matched").sum()),
                             "market_found": int(g["ticker"].notna().sum()), "with_candle_window": int(g["fill"].notna().sum()),
                             "settled_yes_or_no": int(g["result"].isin(["yes", "no"]).sum()),
                             "with_pinnacle_close": int(g["fair_close"].notna().sum()), "with_kalshi_close": int(g["kalshi_close"].notna().sum())}
    return out


def trades_window_test(rows: pd.DataFrame) -> list:
    """Does /markets/trades accept min_ts / max_ts? Two markets, the two hours before kickoff."""
    out = []
    for r in rows[rows["ticker"].notna()].drop_duplicates("ticker").head(2).itertuples():
        st, body = fetch("/markets/trades", {"ticker": r.ticker, "min_ts": int(r.tk) - 7200, "max_ts": int(r.tk), "limit": 1000})
        tr = body.get("trades") if isinstance(body, dict) else None
        times = sorted(t.get("created_time") for t in tr) if tr else []
        out.append({"ticker": r.ticker, "kickoff_utc": r.commence, "status": st, "trades": len(tr) if tr is not None else None,
                    "first": times[0] if times else None, "last": times[-1] if times else None,
                    "more": bool(body.get("cursor")) if isinstance(body, dict) else None, "body": "" if tr is not None else str(body)[:200]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true", help="re-analyse the saved fetch, no network")
    ap.add_argument("--start", help="forward test: first kickoff date (ET calendar day, YYYY-MM-DD)")
    ap.add_argument("--end", help="forward test: last kickoff date, inclusive (YYYY-MM-DD)")
    ap.add_argument("--out", help="forward test: subfolder of experiments/out/kalshi_maker_fill/ to write")
    ap.add_argument("--fetch-only", action="store_true", help="save rows, markets and candles; compute no fills or results")
    args = ap.parse_args(argv)
    global OUT, START, KICK_LO, KICK_HI
    if args.start or args.end or args.out or args.fetch_only:
        if not (args.start and args.end and args.out):
            ap.error("--start, --end and --out go together")
        lo = dt.datetime.fromisoformat(args.start).replace(tzinfo=ET)
        hi = dt.datetime.fromisoformat(args.end).replace(tzinfo=ET) + dt.timedelta(days=1)
        KICK_LO, KICK_HI = int(lo.timestamp()), int(hi.timestamp())
        START = (lo - dt.timedelta(days=14)).strftime("%Y-%m-%d")   # posting times up to two weeks before the first kickoff
        OUT = OUT / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    if args.analyze:
        saved = json.loads((OUT / "summary.json").read_text())
        now = int(dt.datetime.fromisoformat(saved["run_utc"]).timestamp())
        markets = json.loads(gzip.open(OUT / "markets.json.gz", "rt").read())
        cand = json.loads(gzip.open(OUT / "candles.json.gz", "rt").read())
        summ = {"run_utc": saved["run_utc"], "fetch": saved.get("fetch", {}), "trades_window_test": saved.get("trades_window_test")}
    else:
        nowdt = dt.datetime.now(dt.timezone.utc)
        now, markets, cand = int(nowdt.timestamp()), {}, {}
        summ = {"run_utc": nowdt.isoformat(timespec="seconds"), "fetch": {}}
    parts, summ["rows_accounting"], summ["matching"] = [], {}, {}
    for lg in SERIES:
        rows, acc = build_rows(lg, now)
        summ["rows_accounting"][lg] = acc
        if not args.analyze:
            lo, hi = int(rows["tk"].min()) - 86400, now
            markets[lg] = {kind: list_markets(s, lo, hi, summ["fetch"]) for kind, s in SERIES[lg].items()}
        games = rows.drop_duplicates("event_id")[["event_id", "tk", "home_name", "away_name"]]
        matched, summ["matching"][lg] = match_events(games, markets[lg]["h2h"])
        rows = assign_tickers(rows, matched, markets[lg])
        parts.append(rows)
        print(lg, "rows", len(rows), "with ticker", int(rows["ticker"].notna().sum()), flush=True)
    rows = pd.concat(parts, ignore_index=True)
    if not args.analyze:
        need = rows[rows["ticker"].notna()].groupby(["league", "market", "ticker"]).agg(t0=("t0", "min"), tk=("tk", "max")).reset_index()
        print("candle requests:", len(need), flush=True)

        def one(r):
            return r.ticker, candles(SERIES[r.league][r.market], r.ticker, int(r.t0) - 3600, int(r.tk))
        with cf.ThreadPoolExecutor(WORKERS) as ex:
            for i, (t, c) in enumerate(ex.map(one, list(need.itertuples()))):
                cand[t] = c
                if i % 250 == 0:
                    print("  candles", i, flush=True)
        bad = [t for t, c in cand.items() if c.get("status") != 200]
        summ["fetch"]["candles"] = {"asked": len(need), "ok": len(need) - len(bad), "empty": sum(1 for c in cand.values() if not c["c"]),
                                    "errors": [{t: cand[t]} for t in bad[:5]]}
        summ["trades_window_test"] = trades_window_test(rows)
        with gzip.open(OUT / "markets.json.gz", "wt") as f:
            json.dump(markets, f)
        with gzip.open(OUT / "candles.json.gz", "wt") as f:
            json.dump(cand, f)
    if args.fetch_only:
        # nothing about fills, prices at the close or results is computed or printed: those wait for the analysis
        rows.to_csv(OUT / "rows_unscored.csv.gz", index=False)
        summ["window"] = {"start": args.start, "end": args.end, "snapshots_from": START}
        (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        print(json.dumps({k: summ[k] for k in ("window", "rows_accounting", "fetch")}, indent=1, default=str)[:4000])
        return 0
    rows = fills(rows, cand)
    summ["accounting"] = accounting(rows)
    summ["report"] = analyse(rows)
    rows.to_csv(OUT / "rows.csv.gz", index=False)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps({k: summ[k] for k in ("rows_accounting", "accounting", "fetch")}, indent=1, default=str)[:6000])
    print(json.dumps(summ["report"].get("all", {}), indent=1, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
