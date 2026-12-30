"""The real price of each published Wong teaser (Ryan, Dec 30, 2026; edge-model-archive
`claude/plan-teaser-price-log-2026-12-30.md`).

The Recommended list grades every teaser at -120 (`recommended.TEASER_ODDS`) because no feed
carries teaser prices. Ryan reads the price off a DraftKings and a FanDuel slip and enters it in
the "Log teaser price" Action; each reading is a row in data/teasers/nfl_prices.csv (append-only).
A quoted price only: nothing here asks or records whether a bet was placed, this repo is public.
No stake, rule, grade or page reads it. A mistype is fixed by entering the price again: the latest
row for a teaser and book is the one read, and both stay in the file.

Each board build adds the read to data/teasers/nfl_record.json under `prices` (`block`), and the
Update board Action sends one phone push for a teaser it has just published (`message`).

    python -m nflmodel.teaserprices add      # the Action's step; the entry comes in the environment
    python -m nflmodel.teaserprices push --before OLD_picks.csv --out FILE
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
FIRST_READ = 10                          # teasers with a price before the first read (set before any price was seen)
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
    got = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    if len(got) != 2 or any(abs(a - b) > 6 or (2 * a) % 1 for a, b in zip(got, own)):
        raise Refused(f"Teased numbers {text!r}: type both, in this order: {' and '.join(str(x['team']) for x in legs)}, like {own[0]:g} {own[1]:g}.")
    return got


def add(entry: dict, root: Path = DIR, picks: Path = PICKS, now: dt.datetime | None = None, source: str = "form") -> list[dict]:
    """Check one entry and append a row per book. Nothing is written unless all of it is good.

    entry: teaser, and per book `<book>_price` and `<book>_numbers`, as typed."""
    now = _utc(now)
    t = find(entry.get("teaser", ""), teasers(picks), now)
    rows = []
    for bk in BOOKS:
        price = parse_price(entry.get(f"{bk}_price", ""))
        typed = (entry.get(f"{bk}_numbers") or "").strip()
        if price is None:
            if typed:
                raise Refused(f"{BOOKS[bk]} has teased numbers but no price.")
            continue
        nums = parse_numbers(typed, t["legs"])
        same = nums == [float(x["teased"]) for x in t["legs"]]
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
        nums = "" if r["matches_pick"] else " at " + " and ".join(f"{x['team']} {r[k]:+g}" for x, k in zip(r["legs"], ("leg1_teased", "leg2_teased")))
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


def block(root: Path = DIR, picks: Path = PICKS, results: Path = RESULTS) -> dict:
    """The `prices` part of nfl_record.json. The main read is `pick_book`: the pick's own book, the
    latest reading, at the pick's own teased numbers. A teaser with no reading is counted, never filled in."""
    ts = [t for t in teasers(picks) if _kickoff(t) >= pd.Timestamp(START)]
    path = root / "nfl_prices.csv"
    p = pd.read_csv(path, dtype={"row_id": str}) if path.exists() else pd.DataFrame(columns=COLS)
    last = p.drop_duplicates(["row_id", "book"], keep="last")
    pub = pd.DataFrame([{"row_id": t["row_id"], "pick_at": t["book"]} for t in ts], columns=["row_id", "pick_at"])
    res = pd.read_csv(results, dtype={"row_id": str}).drop_duplicates("row_id") if results.exists() else pd.DataFrame(columns=["row_id", "result", "close_prob"])
    x = last.merge(pub, on="row_id").merge(res[["row_id", "result", "close_prob"]], on="row_id", how="left")
    same = x[x["matches_pick"] == 1]
    own = same[same["pick_at"] == same["book"]].reset_index(drop=True)
    return {"since": START[:10], "published": len(ts), "with_a_price": int(x["row_id"].nunique()),
            "no_price": len(ts) - int(x["row_id"].nunique()), "readings": len(p), "other_numbers": int((x["matches_pick"] != 1).sum()),
            "first_read_at": FIRST_READ, "pick_book": _group(own),
            "books": {bk: _group(same[same["book"] == bk].reset_index(drop=True)) for bk in BOOKS}}


# ---------------------------------------------------------------- the push

def message(before: Path, after: Path = PICKS, now: dt.datetime | None = None) -> str:
    """The push for teasers in `after` and not in `before`, title first; "" when there are none.
    With no earlier file to compare with it says nothing, so an old teaser is never announced."""
    if not before.exists():
        return ""
    old = {t["row_id"] for t in teasers(before)}
    new = [t for t in teasers(after) if t["row_id"] not in old and _kickoff(t) > pd.Timestamp(_utc(now))]
    if not new:
        return ""
    lines = [f"NFL teaser published: log its price ({len(new)})"]
    for t in new:
        ko = _kickoff(t).tz_convert("America/New_York")
        lines += [f"- {t['pick']} ({BOOKS.get(t['book'], t['book'])}), first kickoff {ko.strftime('%a %b %-d, %-I:%M %p')} ET. Type: {' '.join(_teams(t))}"]
    return "\n".join(lines + ["", "Build it on a FanDuel and a DraftKings slip, read each price, and tap here to enter them. No bet needed."]) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("add")
    q = sub.add_parser("push")
    q.add_argument("--before", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "push":
        text = message(a.before)
        if text:
            a.out.write_text(text)
        print(text or "no new teaser")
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
