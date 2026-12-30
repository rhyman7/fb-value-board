"""The Today page's feed (review item N3, Dec 22, 2026): docs/feed/today_nfl.json and today_cfb.json.

https://rhyman7.github.io/today/ lists what to bet today across the four boards. It must agree with
each board's Best bets card, so the card is worked out here, once, with the board's own functions,
and the page only draws it:
  staked   `bestbets.on_card` (Master tracker M45), at the book, line and price of `ledger._taken`,
           with `sheet.taken_stake`, the Kalshi ceiling (`post_at`) and `bet_to` (review item I3);
  tracked  sides held at no stake by a release rule: `hold` is price (H-D3), opener (I1) or deriv
           (#674). Model leans and sides that beat Pinnacle only at another book are left out (H-D1).
A game that has kicked off keeps its bets as the card stood at kickoff (`bestbets.final`, what the
Best Bets record grades) and the tracked sides of the last file written before kickoff, for a day.
Display only: nothing here sets a stake, a tier or a record.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from . import bestbets, ledger, sheet
from . import odds as O

OUT = Path(__file__).resolve().parent.parent / "docs" / "feed"
KEEP_H = 24     # hours a game stays in the file after it kicks off


def _hold(b: dict) -> str | None:
    """Which release rule holds the side at no stake (derivatives also carry price_hold)."""
    return next((k for k in ("deriv", "opener", "price") if b.get(f"{k}_hold")), None)


def _num(x):
    return None if x is None or pd.isna(x) else round(float(x), 4)


def _row(gid, ko, away, home, market, side, pick, tier, stake, hold, t, q=None, bet_to=None) -> dict:
    r = {"id": gid, "ko": ko, "away": away, "home": home, "market": market, "side": side, "pick": pick, "tier": tier,
         "stake": round(float(stake), 4), "hold": hold, "book": t["book"], "line": _num(t["line"]),
         "odds": _num(t["odds"]), "odds_net": _num(t["odds_net"])}
    if (q or {}).get("post_at") is not None:
        r["post_at"] = q["post_at"]
        if "take_at" in q:                       # F15: the ceiling for an order that fills at once (7% fee)
            r["take_at"] = q["take_at"]
    if bet_to:
        r["bet_to"] = bet_to
    return r


def _books(b: dict) -> list[dict]:
    """F25: each of Ryan's books on a card bet, at its own line. `odds` is None where the book has no
    price on file. `to` is the worst price that still qualifies (`bet_to`; Kalshi has its two ceilings
    instead) and `ok` whether the price on file is at or better than it, worked out here so the page
    never judges a price. Kalshi's `ok` is for an order that fills at once, `rest_ok` for a resting one."""
    lim, out = (b.get("bet_to") or {}).get("books") or {}, []
    for k in ("draftkings", "fanduel", "kalshi"):
        if k not in ledger.my_books():
            continue
        q = next((x for x in b.get("books") or [] if x["book"] == k and x.get("odds") is not None), None)
        if q is None:
            out.append({"book": k, "odds": None})
            continue
        r = {"book": k, "line": _num(q.get("line")), "odds": _num(q["odds"])}
        if k == "kalshi":
            r.update(odds_net=_num(q.get("odds_net", q["odds"])), cents=int(round(float(O.implied_prob(q["odds"])) * 100)),
                     post_at=q.get("post_at"), take_at=q.get("take_at"))
            r["ok"] = r["take_at"] is not None and r["cents"] <= r["take_at"]
            r["rest_ok"] = r["post_at"] is not None and r["cents"] <= r["post_at"]
        else:
            r["to"] = _num((lim.get(k) or {}).get("odds"))
            r["ok"] = r["to"] is not None and O.american_to_decimal(q["odds"]) >= O.american_to_decimal(r["to"])
            r["ok"] = bool(r["ok"])
        out.append(r)
    return out


def _live(g: dict, league: str) -> list[dict]:
    """A game still to play: its card bets and its held sides, at Ryan's books only."""
    out = []
    for b in ledger.sheet_bets(g):
        on, hold = bestbets.on_card(b, league), _hold(b)
        if not on and not (hold and b.get("tier")):
            continue
        t = ledger._taken(b, g)
        if t["book"] not in ledger.my_books():
            continue
        q = next((x for x in b.get("books") or [] if x["book"] == t["book"]), None)
        out.append(_row(g["id"], g["kickoff"], g["away"], g["home"], b["market"], b["side"], b["pick"], b["tier"],
                        sheet.taken_stake(b) if on else 0.0, None if on else hold, t, q, b.get("bet_to") if on else None))
        if on:
            out[-1]["books"] = _books(b)
    return out


def build(league: str, data: dict, prev: dict | None = None, card: pd.DataFrame | None = None,
          now: dt.datetime | None = None) -> dict:
    """prev: the file being replaced; card: `bestbets.final`, the bets on the card at kickoff."""
    now = now or dt.datetime.now(dt.timezone.utc)
    meta, prev = data["meta"], prev or {}
    at = lambda s: dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    recent = lambda s: dt.timedelta(0) <= now - at(s) < dt.timedelta(hours=KEEP_H)
    slate = [g for g in data["slate"]["games"] if g.get("kickoff")]
    games = {i: ko for i, ko in prev.get("games") or [] if recent(ko)}
    games.update({g["id"]: g["kickoff"] for g in slate if at(g["kickoff"]) > now or recent(g["kickoff"])})
    bets = [r for g in slate if at(g["kickoff"]) > now for r in _live(g, league)]
    bets += [r for r in prev.get("bets") or [] if r.get("hold") and recent(r["ko"])]
    for r in (card if card is not None else pd.DataFrame()).to_dict("records"):
        if recent(r["kickoff"]) and float(r["stake"] or 0) > 0 and r["book"] in ledger.my_books(r.get("at")):   # the card as he could bet it when it was logged (F19)
            away, home = str(r["game_id"]).split("_")[2:4]
            bets.append(_row(r["game_id"], r["kickoff"], away, home, r["market"], r["side"], r["pick"], r["tier"], r["stake"], None, r))
    bets.sort(key=lambda r: (r["ko"], r["id"], r["market"], r["side"]))
    teams = {t for r in bets for t in (r["away"], r["home"])}
    colors = {**(prev.get("colors") or {}), **(meta.get("colors") or {})}
    return {"league": league, "generated": meta.get("generated"), "prices": (meta.get("inputs") or {}).get("market"),
            "games": sorted(([i, ko] for i, ko in games.items()), key=lambda x: (x[1], x[0])),
            "colors": {t: colors[t] for t in sorted(teams) if t in colors}, "bets": bets}


def write(league: str, data: dict, card_path: Path, out: Path | None = None, now: dt.datetime | None = None) -> Path:
    path = (out or OUT) / f"today_{league}.json"
    try:
        prev = json.loads(path.read_text())
    except (OSError, ValueError):
        prev = None
    feed = build(league, data, prev, bestbets.final(card_path, now), now)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(feed, separators=(",", ":")))
    return path
