"""Phone push when the Best bets card changes under a bet that could already have been placed
(review item N7, Dec 23, 2026). Information only: no stake, tier, card, record or page reads it.

Each board build compares the board it replaced with the one it just published and, for games still
to kick off, reports:
  left    a card bet (`bestbets.on_card`: tiered, with a stake) is not on the card any more;
  passed  a card bet still on the card, but DraftKings or FanDuel quoted a price that qualified and
          now quotes one past its "still a bet to" number (`kickoff.qualifies`, the stake's own rule);
  ceiling the Kalshi ceiling (the resting-order price, `post_at`; the line also gives `take_at`,
          the price for an order that fills at once, F15) of a bet still on the card moved by
          CEILING_MOVE cents or more, or is quoted at another line, so a resting order may be wrong.
A bet that joins the card, a changed stake and a changed book are not reported. The comparison keeps no
state: a build that never published is never compared, and each change is reported once.

    python -m nflmodel.cardpush --league nfl --before OLD.json [--after docs/data.json] --push FILE
        writes the message (first line is its title); writes nothing when nothing changed
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from . import bestbets as BB, kickoff as K, ledger as L

CEILING_MOVE = 2                         # cents; a one-cent move is noise
RETAIL = ("draftkings", "fanduel")       # the books with a "still a bet to" price (sheet.BET_TO_BOOKS)


def _bets(data: dict) -> dict:
    """(game id, market, side) -> (game, bet) for every side on the board."""
    return {(g["id"], b["market"], b["side"]): (g, b) for g in (data.get("slate") or {}).get("games") or [] for b in L.sheet_bets(g)}


def _q(b: dict | None, book: str) -> dict:
    return next((q for q in (b or {}).get("books") or [] if q.get("book") == book and q.get("odds") is not None), {})


def _name(g: dict, b: dict, line=None, now: dt.datetime | None = None) -> str:
    """The bet at the given line, with its kickoff (a date too when the weekday alone could mislead)."""
    ko = K._parse(g["kickoff"])
    far = ko - (now or dt.datetime.now(dt.timezone.utc)) > dt.timedelta(days=6)
    return f"{g['away']}@{g['home']} {K._pick(b['market'], b['pick'], line)} ({ko.astimezone(K.ET).strftime('%a %b %-d' if far else '%a %-I:%M %p')})"


def _why(o: dict, n: dict | None) -> str:
    """Why the bet is off the card, from the new board's own fields."""
    if n is None:
        return "The game is no longer on the board."
    if any(n.get(f"{k}_hold") for k in ("price", "opener", "deriv")):
        return "Now tracked only, at no stake."
    if o.get("tier") == "price":
        return "No price at your books beats Pinnacle by enough now."
    if n.get("tier") == o.get("tier"):
        return "No price at your books is good enough now."
    return {"wind": "It no longer meets the wind rule.", "opener": "It no longer meets the opener rule."}.get(o.get("tier"), "It no longer qualifies.")


def changes(before: dict, after: dict, league: str, now: dt.datetime | None = None) -> dict[str, list[str]]:
    """{"left": [...], "passed": [...], "ceiling": [...]}, one line per change."""
    now = now or dt.datetime.now(dt.timezone.utc)
    out = {"left": [], "passed": [], "ceiling": []}
    new = _bets(after)
    if not new:                                   # an empty board says nothing about any bet
        return out
    for key, (g, o) in _bets(before).items():
        if not g.get("kickoff") or K._parse(g["kickoff"]) <= now or not BB.on_card(o, league):
            continue
        t = L._taken(o, g)
        if t["book"] not in L.my_books():
            continue
        g2, n = new.get(key, (g, None))
        was, ceil = f"{K._price(t)} {K.BOOKS[t['book']]}", _q(o, "kalshi").get("post_at")
        if n is None or not BB.on_card(n, league):
            order = f" Check any Kalshi order (ceiling was {ceil}¢)." if ceil is not None else ""
            out["left"].append(f"{_name(g, o, t['line'], now)}: was {was}. {_why(o, n)}{order}")
            continue
        for book in RETAIL:
            a, b = _q(o, book), _q(n, book)
            if a and b and K.qualifies(o, a) and not K.qualifies(n, b):
                need = ((n.get("bet_to") or {}).get("books") or {}).get(book)
                past = f", past {need['odds']:+d}" if need else ", past its number"
                t2 = L._taken(n, g2)
                out["passed"].append(f"{_name(g, o, b.get('line'), now)}: {K.BOOKS[book]} is now {K._price(b)}{past}. "
                                     f"Still a bet at {K.BOOKS.get(t2['book'], t2['book'])}, {K._pick(n['market'], n['pick'], t2['line'])} {K._price(t2)}.")
        a, b = _q(o, "kalshi"), _q(n, "kalshi")
        if ceil is not None and b:
            c, same = b.get("post_at"), a.get("line") == b.get("line")
            if c is None:
                out["ceiling"].append(f"{_name(g, o, a.get('line'), now)}: no Kalshi price is worth paying now (was up to {ceil}¢).")
            elif not same:
                out["ceiling"].append(f"{_name(g, o, a.get('line'), now)}: Kalshi now quotes {K._pick(n['market'], n['pick'], b.get('line'))}, {_ceil(b)}. Check any order at the old line (was up to {ceil}¢).")
            elif abs(c - ceil) >= CEILING_MOVE:
                out["ceiling"].append(f"{_name(g, o, a.get('line'), now)}: {'Kalshi ' if 'take_at' in b else ''}{_ceil(b)} (was {_was(a)}).")
    return out


def _ceil(q: dict) -> str:
    """The Kalshi ceiling in words (second review F15, Dec 29, 2026): the resting-order price
    (`post_at`, 1.75% fee) and the price for an order that fills at once (`take_at`, 7% fee).
    A quote from before `take_at` existed keeps the old wording."""
    c = q.get("post_at")
    if "take_at" not in q:
        return f"pay no more than {c}¢"
    t = q["take_at"]
    if t is None:
        return f"resting order only, up to {c}¢"
    if t == c:
        return f"up to {c}¢, resting or filling now"
    return f"resting order up to {c}¢, or {t}¢ if it fills now"


def _was(q: dict) -> str:
    c, t = q.get("post_at"), q.get("take_at")
    return f"{c}¢ and {t}¢" if t is not None and t != c else f"{c}¢"


HEADS = {"left": "Left the card", "passed": "Past its number", "ceiling": "Kalshi ceiling moved"}


def message(ch: dict[str, list[str]], league: str) -> str:
    """The push: its title on the first line, or "" when nothing changed."""
    n = {k: len(v) for k, v in ch.items() if v}
    if not n:
        return ""
    words = {"left": "left", "passed": "past its number", "ceiling": "Kalshi ceiling"}
    lines = [f"{K.NAMES[league]} card changed: " + ", ".join(f"{c} {words[k]}" for k, c in n.items())]
    for k in HEADS:
        if ch[k]:
            lines += ["", HEADS[k].upper()] + [f"- {x}" for x in ch[k]]
    return "\n".join(lines + ["", "Information only. The board doesn't know which bets you've placed."]) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=("nfl", "cfb"), required=True)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path)
    ap.add_argument("--push", type=Path, required=True)
    a = ap.parse_args(argv)
    if not a.before.exists():
        print("no earlier board to compare with")
        return 0
    ch = changes(json.loads(a.before.read_text()), json.loads((a.after or K.PATHS[a.league]).read_text()), a.league)
    text = message(ch, a.league)
    if text:
        a.push.write_text(text)
    print(text or "no change to the card's bets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
