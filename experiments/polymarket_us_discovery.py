"""Discovery: what Polymarket US posts for NFL, college football, NBA and college basketball, from its
own public API (gateway.polymarket.us, no key, no Odds API credits). Ryan, Nov 30, 2026: the app
shows NFL/NBA player props, spreads and moneylines, and college spreads, moneylines and some game
and team props; The Odds API carries only its NFL moneylines.

    python experiments/polymarket_us_discovery.py [--history-samples 3]

1. GET /v2/leagues: every league and its slug.
2. For each of the four leagues: GET /v2/leagues/{slug}/events (games, paged), raw.
3. Counts by league x sportsMarketType, prop kinds seen (from the market titles), how many
   markets have two-sided quotes, and how far back /v1/price-history (INTERVAL_ALL) reaches for a
   few sample markets of each type.

Writes experiments/out/polymarket_us_discovery/ (raw.json.gz, summary.json). Read-only research
for designing the record-only feed (step 3 opens the next --detail-events games one at a time,
since the league listing carries only each game's main market); nothing here feeds the boards.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

BASE = "https://gateway.polymarket.us"
OUT = Path(__file__).resolve().parent / "out" / "polymarket_us_discovery"
WANT = {"nfl": ["nfl"], "cfb": ["cfb", "ncaaf", "college football", "ncaa football"],
        "nba": ["nba"], "cbb": ["cbb", "ncaab", "college basketball", "ncaa basketball", "ncaam"]}


def get(path: str, params: dict | None = None):
    url = BASE + path + ("?" + urllib.parse.urlencode(params, doseq=True) if params else "")
    for wait in (0, 2, 6, 15):
        time.sleep(wait + 0.1)                     # well under the 20-25 requests/s public limit
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fb-value-board research", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception as exc:                   # 429/5xx/network: retry
            last = exc
    raise RuntimeError(f"{url}: {last}")


def pick_league(leagues: list[dict], keys: list[str]):
    for k in keys:
        for lg in leagues:
            if str(lg.get("slug", "")).lower() == k or str(lg.get("name", "")).lower() == k or str(lg.get("abbreviation", "")).lower() == k:
                return lg
    return None


def prop_kind(m: dict) -> str:
    t = " ".join(str(m.get(k) or "") for k in ("title", "question", "titleShort"))
    t = re.sub(r"\d+(\.\d+)?", "#", t)
    subj = (m.get("subject") or {}).get("name") or (m.get("subject") or {}).get("displayName") or ""
    if subj:
        t = t.replace(subj, "<who>")
    return re.sub(r"\s+", " ", t).strip()[:90]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history-samples", type=int, default=3)
    ap.add_argument("--detail-events", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    leagues = []
    off = 0
    while True:
        b = get("/v2/leagues", {"limit": 50, "offset": off})
        got = b.get("leagues") or []
        leagues += got
        if len(got) < 50:
            break
        off += 50
    raw = {"leagues": leagues, "events": {}}
    summary = {"pulled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "all_leagues": [{"name": x.get("name"), "slug": x.get("slug"), "abbreviation": x.get("abbreviation")} for x in leagues],
               "leagues": {}}
    for key, names in WANT.items():
        lg = pick_league(leagues, names)
        if not lg:
            summary["leagues"][key] = {"found": False}
            continue
        evs, off = [], 0
        while True:
            b = get(f"/v2/leagues/{lg['slug']}/events", {"limit": 100, "offset": off})
            got = b.get("events") or []
            evs += got
            if len(got) < 100 or off > 3000:
                break
            off += 100
        raw["events"][key] = evs
        # the league listing carries only each game's main market: open the next few upcoming
        # games one at a time for every market (GET /v1/events/{id})
        up = sorted((e for e in evs if not e.get("ended") and not e.get("closed")),
                    key=lambda e: str(e.get("startTime") or e.get("startDate") or ""))[:a.detail_events]
        detailed = []
        for e in up:
            try:
                d = get(f"/v1/events/{e['id']}", {"groups": "true", "includePopularPlayerProps": "true"}).get("event") or {}
            except Exception as exc:
                print(f"  event {e.get('id')}: {exc}")
                continue
            detailed.append(d)
        raw.setdefault("detail", {})[key] = detailed
        evs = detailed or evs
        types, kinds, two_sided, subj_types = Counter(), Counter(), Counter(), Counter()
        samples: dict = {}
        for e in evs:
            for m in e.get("markets") or []:
                t = str(m.get("sportsMarketType", "?")).replace("SPORTS_MARKET_TYPE_", "")
                types[t] += 1
                if m.get("bestBidQuote") and m.get("bestAskQuote"):
                    two_sided[t] += 1
                if t == "PROP":
                    kinds[prop_kind(m)] += 1
                    subj_types[(m.get("subject") or {}).get("subjectType") or "none"] += 1
                samples.setdefault(t, [])
                if len(samples[t]) < a.history_samples and (t != "PROP" or m.get("subject")):
                    samples[t].append({"event": e.get("title"), "start": e.get("startTime") or e.get("startDate"),
                                       "slug": m.get("slug"), "title": m.get("title") or m.get("question"),
                                       "line": m.get("line"), "sides": [{k: s.get(k) for k in ("description", "price", "long", "teamId")} for s in m.get("marketSides") or []],
                                       "bid": m.get("bestBidQuote"), "ask": m.get("bestAskQuote"),
                                       "subject": m.get("subject")})
        for t, xs in samples.items():
            for x in xs:
                if not x["slug"]:
                    continue
                try:
                    h = get("/v1/price-history", {"symbol": x["slug"], "fixedInterval": "INTERVAL_ALL", "fidelity": 180}).get("history") or []
                except Exception as exc:
                    x["history"] = f"error: {exc}"
                    continue
                x["history_points"] = len(h)
                if h:
                    x["history_first"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime(h[0]["timestamp"]))
                    x["history_last"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime(h[-1]["timestamp"]))
                    x["history_example"] = h[-1]
        summary["leagues"][key] = {
            "found": True, "slug": lg.get("slug"), "name": lg.get("name"), "listed_events": len(raw["events"][key]),
            "detailed_events": len(raw.get("detail", {}).get(key) or []), "events": len(evs),
            "markets_per_detailed_event": [len(e.get("markets") or []) for e in raw.get("detail", {}).get(key) or []],
            "fee_coefficients": dict(Counter(str(m.get("feeCoefficient")) for e in evs for m in e.get("markets") or [])),
            "events_with_markets": sum(1 for e in evs if e.get("markets")),
            "market_types": dict(types), "two_sided_quotes": dict(two_sided),
            "prop_subject_types": dict(subj_types), "prop_kinds_top": kinds.most_common(40),
            "samples": samples,
        }
        print(key, lg.get("slug"), len(evs), "events", dict(types))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    with gzip.open(OUT / "raw.json.gz", "wt") as f:
        json.dump(raw, f)


if __name__ == "__main__":
    main()
