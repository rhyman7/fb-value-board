"""Prop coverage for the status page and the Watchdog (fix C3, Dec 4, 2026).

    python scripts/props_coverage.py          # write docs/props/coverage.json
    python scripts/props_coverage.py --print  # also print each game's state

For every game on the NFL and college boards: when its opening, pricing and closing prop
snapshots were taken (or that none was), the newest prop price against the board's last build,
and whether the Props section's week matches the board's. Reads files only, no Odds API calls.
Run at the end of Player props, College props, Update board and Update college board; a failure
never stops them.

The rules (`judge`) live here so the Watchdog (scripts/watchdog.py) and this file agree; the status
page (rhyman7.github.io/status/) repeats them in JavaScript. Change both together.

  NFL   pricing: the daily Player props run (12:47 UTC) prices every game kicking off within 3 days;
        a game that was inside 3 days at a daily run that is 3 hours past, with no pricing
        snapshot, is "missing" (red).
        closing: 30 to 8 minutes before kickoff (the Watchdog's closing clock, fix C1). A game that
        has kicked off with none is "missed" (red); one taken more than 30 minutes early is
        "early" (amber).
  College  pricing: the daily College props run (12:13 UTC) takes games within 40 hours; same
        "missing" rule. A game the run asked for with nothing posted is "none posted" (fine:
        books post no props for many small games). closing: a snapshot in the last 5 hours before
        kickoff (the Saturday kickoff-wave runs). A game with props that kicked off without one
        is "no close" (amber: only the Saturday kickoff waves take a college close, so weeknight
        games and most bowls have none; NFL weeknight games do get one from the closing clock,
        fix C1).
  Both  newest price more than 26 hours older than the board's build while a game is due is
        amber; the Props section's week not matching the board's is red (NFL Props one week ahead: only
        from 24 hours after the last kickoff of the board's week, `week_off_due`).
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "props" / "coverage.json"
UTC = timezone.utc

RULES = {
    "nfl": {"daily_utc": [12, 47], "pricing_hours": 72, "close_minutes": 30},
    "cfb": {"daily_utc": [12, 13], "pricing_hours": 40, "close_hours": 5},
    "grace_hours": 3, "stale_hours": 26, "week_ahead_hours": 24,
}


def _t(s) -> datetime | None:
    """'2026-12-04 21:17:54', '2026-12-04T23:00Z', '2026-12-05 00:29 UTC' (all UTC) -> datetime."""
    if not s:
        return None
    s = str(s).strip().replace(" UTC", "").replace("Z", "").replace("T", " ")
    for f in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s[:19] if f.endswith("%S") else s[:16], f).replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def _iso(d: datetime | None) -> str | None:
    return d.strftime("%Y-%m-%dT%H:%M:%SZ") if d else None


def _json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _props_week(index: dict | None):
    weeks = (index or {}).get("weeks") or []
    return weeks[-1].get("week") if weeks else None


# ---------------------------------------------------------------- NFL
def nfl(root: Path = ROOT) -> dict:
    board = _json(root / "docs" / "data.json") or {}
    games = (board.get("slate") or {}).get("games") or []
    snaps: dict[str, dict] = {}          # event_id -> {kind: [times]}
    p = root / "data" / "props" / "snapshots.csv"
    newest = None
    if p.exists():
        with p.open(newline="") as f:
            for r in csv.DictReader(f):
                t = _t(r.get("time"))
                snaps.setdefault(r["event_id"], {}).setdefault(r["kind"], []).append(t)
                if t and (newest is None or t > newest):
                    newest = t
    ev_game: dict[str, str] = {}         # event_id -> game_id, from the prop log (two columns only)
    weekly = sorted((root / "data" / "props" / "prop_log").glob("*.csv"))   # weekly files since Dec 18, 2026 (B1)
    old = root / "data" / "props" / "prop_log.csv"
    for log in weekly or ([old] if old.exists() else []):
        with log.open(newline="") as f:
            rd = csv.reader(f)
            head = next(rd, [])
            ie, ig = head.index("event_id"), head.index("game_id")
            for r in rd:
                if len(r) > max(ie, ig) and r[ie] not in ev_game:
                    ev_game[r[ie]] = r[ig]
    by_game: dict[str, dict] = {}
    for ev, kinds in snaps.items():
        g = ev_game.get(ev)
        if g:
            d = by_game.setdefault(g, {})
            for k, ts in kinds.items():
                d.setdefault(k, []).extend(t for t in ts if t)
    out = []
    for g in games:
        k = by_game.get(g.get("id"), {})
        ko = _t(g.get("kickoff"))
        first = lambda kind: min(k[kind]) if k.get(kind) else None
        last = lambda kind: max(k[kind]) if k.get(kind) else None
        close = [t for t in k.get("close", []) if ko is None or t <= ko + timedelta(minutes=5)]
        out.append({"id": g.get("id"), "week": g.get("week"), "label": f"{g.get('away')} at {g.get('home')}",
                    "kickoff": _iso(ko), "open": _iso(first("open")), "pricing": _iso(first("flag")),
                    "close": _iso(max(close) if close else None)})
    meta = board.get("meta") or {}
    return {"board_week": meta.get("week"), "board_built": _iso(_t(meta.get("generated"))),
            "props_week": _props_week(_json(root / "docs" / "props" / "index.json")),
            "newest_price": _iso(newest), "games": out}


# ---------------------------------------------------------------- College
def cfb(root: Path = ROOT) -> dict:
    board = _json(root / "docs" / "cfb" / "data.json") or {}
    games = (board.get("slate") or {}).get("games") or []
    season = (board.get("meta") or {}).get("season") or datetime.now(UTC).year
    live = root / "data" / "props" / "history_cfb_live" / str(season)
    if not live.exists():                 # a season that runs into January keeps its folder
        cands = sorted(p for p in (root / "data" / "props" / "history_cfb_live").glob("*") if p.is_dir()) if (root / "data" / "props" / "history_cfb_live").exists() else []
        live = cands[-1] if cands else live
    fetched: dict[str, list] = {}
    fp = live / "fetched.csv"
    if fp.exists():
        with fp.open(newline="") as f:
            for r in csv.reader(f):
                if len(r) >= 2 and _t(r[1]):
                    fetched.setdefault(r[0], []).append(_t(r[1]))
    events = {}                           # (home name, kickoff date) -> {event, kickoff, snapshot}
    newest = None
    for p in live.glob("*.csv") if live.exists() else []:
        if p.name == "fetched.csv":
            continue
        try:
            with p.open(newline="") as f:
                r = next(csv.DictReader(f), None)
        except OSError:
            r = None
        if not r:
            continue
        ko, snap = _t(r.get("commence")), _t(r.get("snapshot"))
        if snap and (newest is None or snap > newest):
            newest = snap
        for name in (r.get("home_name"), r.get("away_name")):
            if name and ko:
                events[(name, ko.date())] = {"event": r.get("event_id"), "kickoff": ko}
    out = []
    for g in games:
        ko = _t(g.get("kickoff"))
        e = None
        for name in (g.get("home_name"), g.get("away_name")):
            for dd in (0, -1, 1):
                if ko and e is None:
                    e = events.get((name, (ko + timedelta(days=dd)).date()))
        ts = sorted(t for t in fetched.get(e["event"], []) if ko is None or t <= ko) if e else []
        close = [t for t in ts if ko and ko - t <= timedelta(hours=RULES["cfb"]["close_hours"])]
        out.append({"id": g.get("id"), "week": g.get("week"), "label": f"{g.get('away')} at {g.get('home')}",
                    "kickoff": _iso(ko), "posted": e is not None, "pricing": _iso(ts[0] if ts else None),
                    "close": _iso(close[-1] if close else None)})
    # a game asked for with nothing posted has no file, so it has no match above: it reads as not priced
    meta = board.get("meta") or {}
    return {"board_week": meta.get("week"), "board_built": _iso(_t(meta.get("generated"))),
            "props_week": _props_week(_json(root / "docs" / "cfb" / "props" / "index.json")),
            "newest_price": _iso(newest), "games": out}


# ---------------------------------------------------------------- the rules
def last_daily(now: datetime, hm) -> datetime:
    """The latest daily run whose grace period (3 hours) is over at `now`."""
    d = datetime(now.year, now.month, now.day, hm[0], hm[1], tzinfo=UTC)
    while d + timedelta(hours=RULES["grace_hours"]) > now:
        d -= timedelta(days=1)
    return d


def judge(league: str, game: dict, now: datetime) -> dict:
    """{'pricing': state, 'close': state} for one game; states: ok, pending, missing, missed, early,
    none_posted, no_close."""
    r = RULES[league]
    ko, pr, cl = _t(game.get("kickoff")), _t(game.get("pricing")), _t(game.get("close"))
    slot = last_daily(now, r["daily_utc"])
    due = ko is not None and (ko <= now or ko - slot <= timedelta(hours=r["pricing_hours"]))
    if league == "cfb" and not game.get("posted") and due:
        return {"pricing": "none_posted", "close": "none_posted"}
    pricing = "ok" if pr else ("missing" if due else "pending")
    if ko is None or ko > now:
        close = "ok" if cl else "pending"
    elif league == "nfl":
        close = "missed" if not cl else ("early" if ko - cl > timedelta(minutes=r["close_minutes"]) else "ok")
    else:
        close = "ok" if cl else "no_close"
    return {"pricing": pricing, "close": close}


def week_off_due(league: str, block: dict) -> datetime | None:
    """When the Props section's week not matching the board's becomes a problem; None if they match.
    Normally the grace period (3 hours) after the board build. NFL Props exactly one week ahead is
    normal around a Monday night game (the morning run logs next week's openers while the board waits
    for the game), so that waits until 24 hours after the last kickoff of the board's week (Dec 21, 2026)."""
    built, pw, bw = _t(block.get("board_built")), block.get("props_week"), block.get("board_week")
    if not built or pw == bw:
        return None
    due = built + timedelta(hours=RULES["grace_hours"])
    if league == "nfl" and pw is not None and bw is not None and pw == bw + 1:
        kicks = [_t(g["kickoff"]) for g in block.get("games") or [] if g.get("week") == bw and g.get("kickoff")]
        if kicks:
            due = max(due, max(kicks) + timedelta(hours=RULES["week_ahead_hours"]))
    return due


def stale(block: dict, league: str, now: datetime) -> bool:
    """Newest price more than 26 h older than the build while a game is inside its pricing window."""
    built, newest = _t(block.get("board_built")), _t(block.get("newest_price"))
    if not built:
        return False
    hrs = RULES[league]["pricing_hours"]
    active = any(_t(g.get("kickoff")) and now < _t(g["kickoff"]) <= now + timedelta(hours=hrs) for g in block.get("games", []))
    return active and (newest is None or built - newest > timedelta(hours=RULES["stale_hours"]))


def build(root: Path = ROOT) -> dict:
    return {"written": _iso(datetime.now(UTC)), "rules": RULES, "nfl": nfl(root), "cfb": cfb(root)}


def main() -> int:
    data = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    if "--print" in sys.argv[1:]:
        now = datetime.now(UTC)
        for lg in ("nfl", "cfb"):
            b = data[lg]
            print(f"{lg}: board week {b['board_week']}, props week {b['props_week']}, newest {b['newest_price']}, built {b['board_built']}, stale {stale(b, lg, now)}")
            for g in b["games"]:
                print("  ", g["label"], g["kickoff"], judge(lg, g, now))
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
