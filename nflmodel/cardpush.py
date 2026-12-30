"""Phone push when the Best bets card changes under a bet that could already have been placed
(review item N7, Dec 23, 2026). Information only: no stake, tier, card, record or page reads it.

Each board build compares the board it replaced with the one it just published and, for games still
to kick off, reports:
  left    a card bet (`bestbets.on_card`: tiered, with a stake) is not on the card any more;
  passed  a card bet still on the card, but DraftKings or FanDuel quoted a price that qualified and
          now quotes one past its "still a bet to" number (`kickoff.qualifies`, the stake's own rule);
  back    a bet on the card again after leaving it (second review F26, Dec 30, 2026): it was off the
          board just replaced, but the Best Bets log (`bestbets.csv`) had it on the card before that;
  ceiling the Kalshi ceiling (the resting-order price, `post_at`; the line also gives `take_at`,
          the price for an order that fills at once, F15) of a bet still on the card moved by
          CEILING_MOVE cents or more, or is quoted at another line, so a resting order may be wrong.
A bet that joins the card for the first time, a changed stake and a changed book are not reported. The
comparison keeps no state of its own (the log is the record's): a build that never published is never compared, and each change is reported once.

    python -m nflmodel.cardpush --league nfl --before OLD.json [--after docs/data.json] --push FILE
        writes the message (first line is its title); writes nothing when nothing changed
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd

from . import bestbets as BB, kickoff as K, ledger as L

CEILING_MOVE = 2                         # cents; a one-cent move is noise
_DATA = Path(__file__).resolve().parent.parent / "data"
LOGS = {"nfl": _DATA / "bestbets.csv", "cfb": _DATA / "cfb" / "bestbets.csv"}   # the Best Bets log, card entries and exits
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


def earlier(path: Path, before: dict) -> dict[str, str]:
    """row_id (game|market|side) -> when it last left the card (UTC; "" when the log has no exit), for every
    bet the Best Bets log had on the card by the time of the board just replaced. A game that dropped off the
    board for a build has no exit row, so being on the card once is the test, not the exit."""
    try:
        at = dt.datetime.strptime(before["meta"]["generated"], "%Y-%m-%d %H:%M UTC") + dt.timedelta(minutes=1)
    except (KeyError, TypeError, ValueError):
        return {}
    df = BB._read(path)
    df = df[df["at"].astype(str) <= at.strftime("%Y-%m-%d %H:%M")]
    on = df["on_card"].astype(float) == 1
    last_on, last_off = df[on].groupby("row_id")["at"].max().to_dict(), df[~on].groupby("row_id")["at"].max().to_dict()
    return {r: last_off[r] if last_off.get(r, "") > t else "" for r, t in last_on.items()}


def _back(key: tuple, g: dict, n: dict, gone: str, now: dt.datetime) -> str:
    """A returned bet: its line and price now, when it left, and the Kalshi ceiling for an order to place again."""
    t = L._taken(n, g)
    q = _q(n, "kalshi")
    ceil = f" Kalshi: {_ceil(q)}." if q.get("post_at") is not None else ""
    when = f" It left {dt.datetime.strptime(gone, '%Y-%m-%d %H:%M').replace(tzinfo=dt.timezone.utc).astimezone(K.ET).strftime('%a %b %-d, %-I:%M %p')}." if gone else ""
    return f"{_name(g, n, t['line'], now)}: {K._price(t)} {K.BOOKS[t['book']]}.{when}{ceil}"


def changes(before: dict, after: dict, league: str, now: dt.datetime | None = None, seen: dict[str, str] | None = None) -> dict[str, list[str]]:
    """{"left": [...], "back": [...], "passed": [...], "ceiling": [...]}, one line per change. seen: `earlier`."""
    now = now or dt.datetime.now(dt.timezone.utc)
    out = {"left": [], "back": [], "passed": [], "ceiling": []}
    new = _bets(after)
    if not new:                                   # an empty board says nothing about any bet
        return out
    old = _bets(before)
    for key, (g, n) in new.items():
        gone = (seen or {}).get("|".join(map(str, key)))
        if not old or gone is None or not g.get("kickoff") or K._parse(g["kickoff"]) <= now or not BB.on_card(n, league):
            continue
        if key in old and BB.on_card(old[key][1], league) or L._taken(n, g)["book"] not in L.my_books():
            continue
        out["back"].append(_back(key, g, n, gone, now))
    for key, (g, o) in old.items():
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


HEADS = {"left": "Left the card", "back": "Back on the card", "passed": "Past its number", "ceiling": "Kalshi ceiling moved"}


def message(ch: dict[str, list[str]], league: str) -> str:
    """The push: its title on the first line, or "" when nothing changed."""
    n = {k: len(v) for k, v in ch.items() if v}
    if not n:
        return ""
    words = {"left": "left", "back": "back on", "passed": "past its number", "ceiling": "Kalshi ceiling"}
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
    ap.add_argument("--log", type=Path, help="the Best Bets log (default: the league's own)")
    ap.add_argument("--push", type=Path, required=True)
    a = ap.parse_args(argv)
    if not a.before.exists():
        print("no earlier board to compare with")
        return 0
    before = json.loads(a.before.read_text())
    ch = changes(before, json.loads((a.after or K.PATHS[a.league]).read_text()), a.league,
                 seen=earlier(a.log or LOGS[a.league], before))
    text = message(ch, a.league)
    if text:
        a.push.write_text(text)
    print(text or "no change to the card's bets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
