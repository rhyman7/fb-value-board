"""The real price of each published Wong teaser (Ryan, Dec 30, 2026; edge-model-archive
`claude/plan-teaser-price-log-2026-12-30.md`).

The Recommended list grades every teaser at -120 (`recommended.TEASER_ODDS`) because no feed
carries teaser prices. Ryan reads the price off a DraftKings and a FanDuel slip and enters it in
the "Log teaser price" Action; each reading is a row in data/teasers/nfl_prices.csv (append-only).
A quoted price only: nothing here asks or records whether a bet was placed, this repo is public.
Since later that day a teaser is published only at a book whose price here is -120 or better
(`recommended.teaser_books`), and the Picks record's teaser card shows the last prices. No stake or
grade reads it. A mistype is fixed by entering the price again: the latest
row for a teaser and book is the one read, and both stay in the file.

Carried forward (Ryan, Dec 30, 2026): a book prices a teaser from its own chart, not from the teams, so
a teaser nobody read a price for takes that book's last reading from before it was published, for up to
CARRY_DAYS. It is worked out here on each build, never written as a row, and counted apart from a real
reading. A push asks for a fresh check REMIND_DAYS after the last one; typing CHECK in the team box
saves a book's price without tying it to a teaser.

Each board build adds the read to data/teasers/nfl_record.json under `prices` (`block`), and the
Update board Action sends one phone push for a teaser it has just published (`message`).

    python -m nflmodel.teaserprices add      # the Action's step; the entry comes in the environment
    python -m nflmodel.teaserprices push --before OLD_picks.csv --out FILE
    python -m nflmodel.teaserprices remind --before OLD_record.json --out FILE
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

from . import config as C

DIR = C.DATA / "teasers"
PICKS = C.DATA / "recommended" / "nfl_picks.csv"
RESULTS = C.DATA / "recommended" / "nfl_results.csv"
TRACK = "nfl_wong_teaser"
BOOKS = {"fanduel": "FanDuel", "draftkings": "DraftKings"}
LOW, HIGH = -200, 120                    # a two-team price outside this is a typing slip
GRADED_AT = -120                         # what the Recommended list grades at, and the track's own limit
START = "2026-12-30T00:00Z"              # teasers that kicked off before the log began can't be priced
FIRST_READ = 10                          # teasers with a price, read or carried, before the first read (set before any price was seen)
CARRY_DAYS = 45                          # how long a reading stands for later teasers
REMIND_DAYS = (28, 42)                   # days after a book's last reading: ask for a check, and once more before it lapses
CHECK = "price_check"                    # the row_id of a reading that isn't tied to a teaser
COLS = ["at", "row_id", "book", "price", "leg1_teased", "leg2_teased", "matches_pick", "source"]


class Refused(ValueError):
    """An entry that isn't saved; the message says what to type instead."""


def _utc(now: dt.datetime | None) -> dt.datetime:
    return now or dt.datetime.now(dt.timezone.utc)


def teasers(picks: Path = PICKS) -> list[dict]:
    """Every published teaser, oldest first, with its legs parsed."""
    if not picks.exists():
        return []
    p = pd.read_csv(picks, dtype=str)
    return [{**r, "legs": json.loads(r["legs"])} for r in p[p["track"] == TRACK].to_dict("records")]


def _kickoff(t: dict) -> pd.Timestamp:
    return min(pd.Timestamp(x["kickoff"]) for x in t["legs"])


def _teams(t: dict) -> list[str]:
    return [str(x["team"]).upper() for x in t["legs"]]


def _names(ts: list[dict]) -> str:
    return "; ".join(" ".join(_teams(t)) for t in ts) or "none"


def find(text: str, ts: list[dict], now: dt.datetime | None = None) -> dict:
    """The teaser the entry means: its team or teams ("NO TEN"), or blank when only one is still to play."""
    live = [t for t in ts if _kickoff(t) > pd.Timestamp(_utc(now))]
    want = set(re.findall(r"[A-Z]+", (text or "").upper())) - {"AND"}
    if not want:
        if len(live) == 1:
            return live[0]
        raise Refused(f"Type the teaser's two teams. Still to play: {_names(live)}.")
    hit = [t for t in live if want <= set(_teams(t))]
    if len(hit) == 1:
        return hit[0]
    if not hit and any(want <= set(_teams(t)) for t in ts):
        raise Refused(f"That teaser has already kicked off. Still to play: {_names(live)}.")
    raise Refused(f"{'More than one' if hit else 'No'} published teaser matches {' '.join(sorted(want))}. Still to play: {_names(live)}.")


def parse_price(text: str) -> int | None:
    """American odds with their sign. Blank is no reading."""
    s = (text or "").strip().replace("\u2212", "-").replace("\u2013", "-").replace(" ", "")
    if not s:
        return None
    if not re.fullmatch(r"[+-]\d{3}", s):
        raise Refused(f"Price {text!r}: type it with its sign, like -120.")
    v = int(s)
    if not LOW <= v <= HIGH or abs(v) < 100:
        raise Refused(f"Price {v:+d} is outside {LOW} to {HIGH:+d}. Check it and enter it again.")
    return v


def parse_numbers(text: str, legs: list[dict]) -> list[float]:
    """The slip's two teased numbers in the pick's order. Blank means the pick's own."""
    own = [float(x["teased"]) for x in legs]
    s = (text or "").strip()
    if not s:
        return own
    parts = [x for x in re.split(r"[\s,]+", s.replace("\u2212", "-").replace("\u2013", "-")) if x.lower() != "and" and x]
    good = len(parts) == 2 and all(re.fullmatch(r"[+-]?\d+(\.\d+)?", x) for x in parts)
    got = [float(x) for x in parts] if good else []                 # a number with no sign is a plus
    if not good or any(abs(a - b) > 12 or (2 * a) % 1 for a, b in zip(got, own)):
        raise Refused(f"Teased numbers {text!r}: type both, with a space between, in this order: {' and '.join(str(x['team']) for x in legs)}, "
                      f"like {own[0]:g} {own[1]:g}. Put a minus on a team still giving points, like -1.5.")
    return got


def add(entry: dict, root: Path = DIR, picks: Path = PICKS, now: dt.datetime | None = None, source: str = "form") -> list[dict]:
    """Check one entry and append a row per book. Nothing is written unless all of it is good.

    entry: teaser, and per book `<book>_price` and `<book>_numbers`, as typed."""
    now = _utc(now)
    check = (entry.get("teaser") or "").strip().upper() == "CHECK"
    t = {"row_id": CHECK, "pick": "Price check", "legs": []} if check else find(entry.get("teaser", ""), teasers(picks), now)
    rows = []
    for bk in BOOKS:
        price = parse_price(entry.get(f"{bk}_price", ""))
        typed = (entry.get(f"{bk}_numbers") or "").strip()
        if price is None:
            if typed:
                raise Refused(f"{BOOKS[bk]} has teased numbers but no price.")
            continue
        if check and typed:
            raise Refused("A price check needs no teased numbers. Leave those boxes blank.")
        nums = [None, None] if check else parse_numbers(typed, t["legs"])
        same = not check and nums == [float(x["teased"]) for x in t["legs"]]
        rows.append({"at": now.strftime("%Y-%m-%d %H:%M"), "row_id": t["row_id"], "book": bk, "price": price,
                     "leg1_teased": nums[0], "leg2_teased": nums[1], "matches_pick": int(same), "source": source})
    if not rows:
        raise Refused("No price was entered.")
    path = root / "nfl_prices.csv"
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows)[COLS].to_csv(path, mode="a", header=not path.exists(), index=False)
    return [{**r, "pick": t["pick"], "legs": t["legs"]} for r in rows]


def said(rows: list[dict]) -> str:
    """The saved entry in a line."""
    out = []
    for r in rows:
        nums = "" if r["matches_pick"] or r["row_id"] == CHECK else " at " + " and ".join(f"{x['team']} {r[k]:+g}" for x, k in zip(r["legs"], ("leg1_teased", "leg2_teased")))
        out.append(f"{BOOKS[r['book']]} {r['price']:+d}{nums}")
    return f"{rows[0]['pick']}: {', '.join(out)}"


# ---------------------------------------------------------------- the read

def _dec(a: float) -> float:
    return 1 + 100 / -a if a < 0 else 1 + a / 100


def _american(d: float) -> int:
    return round(-100 / (d - 1)) if d < 2 else round((d - 1) * 100)


def _return(x: pd.DataFrame, dec) -> dict:
    """Units, return and closing line value of the graded teasers in x at decimal prices `dec`."""
    g = x[x["result"].isin(["W", "L", "P"])]
    d = dec.loc[g.index]
    units = float(((d - 1).where(g["result"] == "W", 0.0) - (g["result"] == "L")).sum())
    c = g["close_prob"].notna()
    return {"units": round(units, 2), "roi": round(units / len(g), 4) if len(g) else None,
            "clv": round(float((g.loc[c, "close_prob"].astype(float) * d[c] - 1).mean()), 4) if c.any() else None, "clv_n": int(c.sum())}


def _group(x: pd.DataFrame) -> dict:
    if x.empty:
        return {"n": 0}
    dec = x["price"].astype(float).map(_dec)
    return {"n": len(x), "average_price": _american(float(dec.mean())), "at_-120_or_better": int((x["price"].astype(float) >= GRADED_AT).sum()),
            "graded": int(x["result"].isin(["W", "L", "P"]).sum()), "at_the_real_price": _return(x, dec),
            "at_-120": _return(x, pd.Series(_dec(GRADED_AT), index=x.index))}


def _readings(root: Path) -> pd.DataFrame:
    path = root / "nfl_prices.csv"
    p = pd.read_csv(path, dtype={"row_id": str}) if path.exists() else pd.DataFrame(columns=COLS)
    return p.assign(when=pd.to_datetime(p["at"], utc=True))


def standing(readings: pd.DataFrame, book: str, when) -> dict | None:
    """The book's last reading at or before `when`, or None when there is none or it is over CARRY_DAYS old."""
    when = pd.Timestamp(when)
    x = readings[(readings["book"] == book) & (readings["when"] <= when)]
    if x.empty or when - x["when"].iloc[-1] > pd.Timedelta(days=CARRY_DAYS):
        return None
    return {"price": int(x["price"].iloc[-1]), "at": str(x["at"].iloc[-1])}


def board_price(root: Path | None = None, now: dt.datetime | None = None) -> dict | None:
    """What the NFL board's teaser marks start from (`slate.teaser_price`): the better of the books' prices on
    file, with each one and when it was read. None when there is none, or all are over CARRY_DAYS old: the
    page then starts from -120, as it did before Dec 30, 2026."""
    p, when = _readings(root or DIR), _utc(now)
    books = [{"book": bk, **s} for bk in BOOKS if (s := standing(p, bk, when))]
    if not books:
        return None
    best = max(books, key=lambda b: _dec(b["price"]))
    return {"price": best["price"], "book": best["book"], "books": books}


def block(root: Path = DIR, picks: Path = PICKS, results: Path = RESULTS, now: dt.datetime | None = None) -> dict:
    """The `prices` part of nfl_record.json. The main read is `pick_book`: each teaser at the pick's own book,
    at the price read at the pick's own numbers (latest row), else the price carried forward. `read` and
    `carried` say how many of each. A teaser read only at other numbers, or with neither, is counted in
    `no_price` and never filled in. `prices_read` lists each book's different prices: more than one within
    a short time means the book is not pricing from one chart, and the carrying is wrong."""
    ts = [t for t in teasers(picks) if _kickoff(t) >= pd.Timestamp(START)]
    p = _readings(root)
    last = p.drop_duplicates(["row_id", "book"], keep="last")
    seen = {(r.row_id, r.book): r for r in last.itertuples()}
    res = pd.read_csv(results, dtype={"row_id": str}).drop_duplicates("row_id") if results.exists() else pd.DataFrame(columns=["row_id", "result", "close_prob"])
    rows = []
    for t in ts:
        for bk in BOOKS:
            r = seen.get((t["row_id"], bk))
            s = None if r is not None else standing(p, bk, pd.Timestamp(t["at"], tz="UTC"))
            if (r is not None and r.matches_pick == 1) or s:
                rows.append({"row_id": t["row_id"], "book": bk, "own": bk == t["book"], "price": r.price if r is not None else s["price"], "how": "read" if r is not None else "carried"})
    x = pd.DataFrame(rows, columns=["row_id", "book", "own", "price", "how"]).merge(res[["row_id", "result", "close_prob"]], on="row_id", how="left")

    def group(g):
        return {**_group(g.reset_index(drop=True)), "read": int((g["how"] == "read").sum()), "carried": int((g["how"] == "carried").sum())}
    own = x[x["own"].astype(bool)]
    ids = {t["row_id"] for t in ts}
    return {"since": START[:10], "published": len(ts), "no_price": len(ts) - len(own), "readings": len(p),
            "other_numbers": int(((last["matches_pick"] != 1) & last["row_id"].isin(ids)).sum()), "first_read_at": FIRST_READ,
            "pick_book": group(own), "books": {bk: group(x[x["book"] == bk]) for bk in BOOKS},
            "standing": {bk: standing(p, bk, _utc(now)) for bk in BOOKS},
            "prices_read": {bk: sorted({int(v) for v in p.loc[p["book"] == bk, "price"]}) for bk in BOOKS}}


# ---------------------------------------------------------------- the push

def message(before: Path, after: Path = PICKS, now: dt.datetime | None = None, root: Path = DIR) -> str:
    """The push for teasers in `after` and not in `before`, title first; "" when there are none.
    With no earlier file to compare with it says nothing, so an old teaser is never announced."""
    if not before.exists():
        return ""
    old = {t["row_id"] for t in teasers(before)}
    new = [t for t in teasers(after) if t["row_id"] not in old and _kickoff(t) > pd.Timestamp(_utc(now))]
    if not new:
        return ""
    lines = [f"NFL teaser published ({len(new)})"]
    for t in new:
        ko = _kickoff(t).tz_convert("America/New_York")
        lines += [f"- {t['pick']} ({BOOKS.get(t['book'], t['book'])}), first kickoff {ko.strftime('%a %b %-d, %-I:%M %p')} ET. Type: {' '.join(_teams(t))}"]
    p = _readings(root)
    st = {bk: standing(p, bk, _utc(now)) for bk in BOOKS}
    have = [f"{BOOKS[bk]} {s['price']:+d}" for bk, s in st.items() if s]
    need = [BOOKS[bk] for bk, s in st.items() if not s]
    lines += [""]
    if have:
        lines += [f"Price carried forward: {', '.join(have)}. Nothing to enter unless your slip shows another price."]
    if need:
        lines += [f"No price on file for {' or '.join(need)}: build it on a slip, read the price, and tap here to enter it. No bet needed."]
    return "\n".join(lines) + "\n"


def reminder(before: Path, root: Path = DIR, now: dt.datetime | None = None) -> str:
    """The push asking for a fresh price check; "" when none is due. It is due on the first build after a book's
    last reading passes a REMIND_DAYS mark: `before` is the record the last build left, whose `built` says when
    that was, so nothing is stored, each mark is sent once, and a missed build only delays it."""
    try:
        prev = pd.Timestamp(json.loads(before.read_text())["built"].replace(" UTC", ""), tz="UTC")
    except (OSError, ValueError, KeyError, AttributeError):
        return ""
    now_, p, due = pd.Timestamp(_utc(now)), _readings(root), []
    for bk in BOOKS:
        x = p[p["book"] == bk]
        if len(x) and any(prev - x["when"].iloc[-1] < pd.Timedelta(days=d) <= now_ - x["when"].iloc[-1] for d in REMIND_DAYS):
            due.append((bk, x.iloc[-1]))
    if not due:
        return ""
    was = ", ".join(f"{BOOKS[bk]} {int(r['price']):+d} (read {r['when'].tz_convert('America/New_York').strftime('%b %-d')})" for bk, r in due)
    return (f"Check the teaser price: {' and '.join(BOOKS[bk] for bk, _ in due)}\n"
            f"On file: {was}.\n\nPut any two NFL teams in a 6-point teaser on a slip and read the price. Then tap here, type CHECK in the team box and "
            f"enter the price, even if it hasn't changed. After {CARRY_DAYS} days without a check it stops being carried forward. Teaser picks are published only at a book at {GRADED_AT} or better. No bet needed.\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("add")
    q = sub.add_parser("push")
    q.add_argument("--before", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("remind")
    m.add_argument("--before", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd in ("push", "remind"):
        text = message(a.before) if a.cmd == "push" else reminder(a.before)
        if text:
            a.out.write_text(text)
        print(text or ("no new teaser" if a.cmd == "push" else "no price check due"))
        return 0
    keys = ["teaser"] + [f"{bk}_{k}" for bk in BOOKS for k in ("price", "numbers")]
    try:
        print("Saved. " + said(add({k: os.environ.get(k.upper(), "") for k in keys})))
        return 0
    except Refused as exc:
        print(f"Not saved. {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
