"""Polymarket US prices, record only (Ryan, Nov 30, 2026): NFL, college football, NBA and college
basketball, from Polymarket US's own public API (gateway.polymarket.us; no key, no Odds API credits).

Why. The Odds API carries only Polymarket US's NFL moneylines. Its own API carries NFL and NBA player
prop ladders (one market per rung: "Bucky Irving 15+ receiving yards"), alternate spreads, totals and
team totals, and college spreads, totals and team totals. Whether those beat DraftKings, FanDuel and
Kalshi after Polymarket US's fee (feeCoefficient, 0.11 on Nov 30, 2026: fee = coef x p x (1 - p) per
contract) is the question; this log is what answers it (experiments/polymarket_us_compare.py later).

What. For each league, the upcoming games in the window (football 8 days, basketball 36 hours) from
/v2/leagues/{slug}/events, then each game's markets from /v1/events/{id} (the league listing carries
only the moneyline). Kept: full-game moneylines, spreads, totals and team totals, and player props
(KEEP_TYPES). Each market is a Yes/No contract: yes_ask = best ask, no_ask = 1 - best bid (what each
side costs a taker, before the fee). A row is stored only when a market's prices change, in
data/polymarket_us/<league>/<UTC date>.csv.gz.

Record only: nothing on the boards, ledger, alerts or grades reads these files.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from . import config as C

BASE = "https://gateway.polymarket.us"
DIR = C.DATA / "polymarket_us"
LEAGUES = {"nfl": "nfl", "cfb": "cfb", "nba": "nba", "cbb": "cbb"}
WINDOW_HOURS = {"nfl": 8 * 24, "cfb": 8 * 24, "nba": 36, "cbb": 36}
KEEP_TYPES = {
    # game lines
    "football_team_full_game_winner", "football_team_full_game_spread", "football_team_full_game_total",
    "football_team_points_full_game_total",
    "basketball_team_full_game_winner", "basketball_team_full_game_spread", "basketball_team_full_game_total",
    "basketball_team_total_points",
    # college football team stats
    "football_team_total_pass_yards", "football_team_total_pass_touchdowns", "football_team_total_touchdowns",
    # player props (rungs)
    "football_player_passing_yards", "football_player_rushing_yards", "football_player_receiving_yards",
    "football_player_receptions", "football_player_passing_attempts", "football_player_passing_completions",
    "football_player_passing_touchdowns", "football_player_rushing_attempts", "football_player_scrimmage_yards",
    "football_player_touchdowns", "football_player_interceptions_thrown",
    "basketball_player_points", "basketball_player_rebounds", "basketball_player_assists",
    "basketball_player_threes", "basketball_player_points_rebounds_assists", "basketball_player_steals",
    "basketball_player_blocks",
}
COLS = ["snapshot", "league", "event_id", "event_slug", "event_title", "start", "market_id", "market_slug",
        "type", "title", "player", "team", "line", "yes_ask", "no_ask", "fee_coef"]
_RUNG = re.compile(r"^(.*?)\s+\d+(?:\.\d+)?\+\s")


def get(path: str, params: dict | None = None, opener=urllib.request.urlopen):
    url = BASE + path + ("?" + urllib.parse.urlencode(params, doseq=True) if params else "")
    last = None
    for wait in (0, 2, 6, 15):
        time.sleep(wait + 0.08)                     # under the public 20-25 requests/s limit
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fb-value-board", "Accept": "application/json"})
            with opener(req, timeout=30) as r:
                return json.load(r)
        except Exception as exc:                    # 429, 5xx, network: retry
            last = exc
    raise RuntimeError(f"{url}: {last}")


def _num(q):
    try:
        return float((q or {}).get("value"))
    except (TypeError, ValueError):
        return None


def player_of(title: str) -> str:
    """'Bucky Irving 15+ receiving yards' -> 'Bucky Irving'."""
    m = _RUNG.match(str(title or ""))
    return m.group(1).strip() if m else ""


def flatten(event: dict, league: str, snapshot: str) -> list[dict]:
    """One row per kept market of a /v1/events/{id} event."""
    rows = []
    for m in event.get("markets") or []:
        t = m.get("sportsMarketType")
        if t not in KEEP_TYPES or m.get("closed"):
            continue
        bid, ask = _num(m.get("bestBidQuote")), _num(m.get("bestAskQuote"))
        long_side = next((s for s in m.get("marketSides") or [] if s.get("long")), {}) or {}
        team = ((long_side.get("team") or {}).get("abbreviation") or "").upper()
        rows.append({
            "snapshot": snapshot, "league": league, "event_id": str(event.get("id")), "event_slug": event.get("slug"),
            "event_title": event.get("title"), "start": event.get("startTime") or event.get("startDate"),
            "market_id": str(m.get("id")), "market_slug": m.get("slug"), "type": t, "title": m.get("title"),
            "player": player_of(m.get("title")) if "_player_" in t else "", "team": team,
            "line": m.get("line"), "yes_ask": ask, "no_ask": None if bid is None else round(1 - bid, 4),
            "fee_coef": m.get("feeCoefficient"),
        })
    return rows


def upcoming(league: str, now: dt.datetime, getter=get) -> list[dict]:
    """The league's games starting within its window, from the league listing."""
    out, off = [], 0
    while True:
        got = getter(f"/v2/leagues/{LEAGUES[league]}/events", {"limit": 100, "offset": off}).get("events") or []
        out += got
        if len(got) < 100 or off > 3000:
            break
        off += 100
    end = now + dt.timedelta(hours=WINDOW_HOURS[league])
    keep = []
    for e in out:
        s = e.get("startTime") or e.get("startDate")
        if not s or e.get("ended") or e.get("closed") or e.get("live"):
            continue
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if now < t <= end:
            keep.append(e)
    return keep


def _day_path(league: str, day: str, root: Path) -> Path:
    return root / league / f"{day}.csv.gz"


def last_prices(league: str, root: Path = DIR, days: int = 9) -> pd.DataFrame:
    files = sorted((root / league).glob("????-??-??.csv.gz"))[-days:]
    if not files:
        return pd.DataFrame(columns=COLS)
    df = pd.concat([pd.read_csv(f, dtype={"event_id": str, "market_id": str}) for f in files], ignore_index=True)
    return df.sort_values("snapshot").groupby("market_id").tail(1)


def store(rows: list[dict], league: str, root: Path = DIR) -> int:
    """Append the rows whose yes/no prices differ from the market's last stored row."""
    if not rows:
        return 0
    new = pd.DataFrame(rows, columns=COLS)
    new["event_id"] = new["event_id"].astype(str)
    new["market_id"] = new["market_id"].astype(str)
    last = last_prices(league, root)[["market_id", "yes_ask", "no_ask"]].rename(columns={"yes_ask": "y0", "no_ask": "n0"})
    m = new.merge(last, on="market_id", how="left")
    def eq(x, y):
        return (x == y) | (x.isna() & y.isna())
    same = m["market_id"].isin(last["market_id"]) & eq(m["yes_ask"], m["y0"]) & eq(m["no_ask"], m["n0"])
    out = m.loc[~same, COLS]
    if out.empty:
        return 0
    path = _day_path(league, str(out["snapshot"].iloc[0])[:10], root)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(path, dtype={"event_id": str, "market_id": str}) if path.exists() else pd.DataFrame(columns=COLS)
    pd.concat([old, out], ignore_index=True).to_csv(path, index=False, compression="gzip")
    return int(len(out))


def snapshot(league: str, now: dt.datetime | None = None, root: Path = DIR, getter=get) -> int:
    """Fetch and store one snapshot of a league. Returns rows stored; -1 if nothing could be fetched."""
    now = now or dt.datetime.now(dt.timezone.utc)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    try:
        games = upcoming(league, now, getter)
    except Exception as exc:
        print(f"  polymarket us {league}: listing failed ({exc})")
        return -1
    rows, bad = [], 0
    for e in games:
        try:
            ev = getter(f"/v1/events/{e['id']}").get("event") or {}
        except Exception as exc:
            bad += 1
            print(f"  polymarket us {league} event {e.get('id')}: {exc}")
            continue
        rows += flatten(ev, league, stamp)
    n = store(rows, league, root)
    print(f"  polymarket us {league}: {len(games)} games ({bad} failed), {len(rows)} markets, {n} new rows")
    return n


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Polymarket US record-only snapshot")
    ap.add_argument("--leagues", default="nfl,cfb,nba,cbb")
    a = ap.parse_args(argv)
    res = [snapshot(lg) for lg in a.leagues.split(",") if lg in LEAGUES]
    return 0 if any(n >= 0 for n in res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
