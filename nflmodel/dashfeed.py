"""A small feed for the matchup dashboards (rhyman7/nfl, rhyman7/cfb).

docs/feed/nfl.json and docs/feed/cfb.json carry what the dashboards show from the value board:
each game's projected line and total (the board's final projection, `proj`), the bets the board
flags, and each player's projection, Typical (the model's 50/50 yardage, `t`) and anytime-TD chance with this week's main prop line (NFL only; college props are
not priced). The dashboards are on the same site, so they read these files directly; the full
data.json is 0.5-3 MB, these are a few hundred KB at most.

Keys match the dashboards: NFL game ids are the same nflverse ids; college games are keyed by
the ESPN id the dashboard uses. Players are keyed "TEAM|normalized name".
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .sheet import taken_stake

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SRC = {"nfl": DOCS / "data.json", "cfb": DOCS / "cfb" / "data.json"}
OUT = DOCS / "feed"
PROJ_STATS = ("pass_yds", "rush_yds", "rec_yds", "receptions", "targets", "carries", "pass_att")
# the defense factors behind each projection (1.0 = average; shrunk for sample size): yards per
# target allowed to the player's position (NFL), per carry, and per pass attempt
DEF_KEYS = {"def_ypt": "ypt", "def_ypc": "ypc", "def_ypa": "ypa"}
LINE_STATS = ("pass_yds", "rush_yds", "rec_yds", "receptions")
# the yardage ladders the reports show and track for Best Overall Matchups (Nov 14, 2026): each
# book's main line and the next three alternate "over" lines below it, from the live prop logs
LADDER_STATS = ("pass_yds", "rush_yds", "rec_yds")
LADDER_LOG = {"nfl": ("prop_log.csv", "time"), "cfb": ("cfb_prop_log.csv", "logged")}
LADDER_BOOKS = {"draftkings": "dk", "fanduel": "fd"}
LADDER_RUNGS = 3


def norm(name: str) -> str:
    """Lower case, no punctuation, no Jr./Sr./II-V suffix, so 'Kenneth Walker III' == 'kenneth walker'."""
    s = re.sub(r"[^a-z ]", "", str(name).lower().replace("-", " "))
    return " ".join(w for w in s.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def _r(x, d=1):
    return None if x is None else round(float(x), d)


def _game(g: dict) -> dict:
    flagged = [{"m": b["market"], "pick": b["pick"], "odds": b.get("odds"), "ev": _r(b.get("ev"), 3), "tier": b.get("tier"),
                "stake": _r(taken_stake(b), 4), "held": bool(b.get("opener_hold") or b.get("price_hold"))}   # L21: what the board puts on it, and whether a release rule holds it
               for b in g.get("bets") or [] if b.get("tier") and not b.get("missed")]   # the board's Bet sheet
    return {"id": g["id"], "away": g["away"], "home": g["home"],
            "margin": _r(g["proj"]["margin"]), "total": _r(g["proj"]["total"]),   # home minus away
            "mkt_spread": _r((g.get("market") or {}).get("spread")), "mkt_total": _r((g.get("market") or {}).get("total")),
            "bets": flagged, "open": _open(g), "ko": g.get("kickoff")}


def _open(g: dict) -> dict | None:
    """The first line the board saw for the game (its line history): home-favored spread positive,
    total, and the date. NFL games carry it as g["open"]; college as opening_spread/opening_total too."""
    o = g.get("open") if isinstance(g.get("open"), dict) else {}
    sp = o.get("spread", g.get("opening_spread"))
    tot = o.get("total", g.get("opening_total"))
    if sp is None and tot is None:
        return None
    return {"spread": _r(sp), "total": _r(tot), "at": o.get("seen")}


def _lines(week: int | None, season: int | None) -> dict:
    """Main-line NFL props for the week: {(team, norm name, stat): {L, fo}} (fo = books' no-vig over chance).
    From the Props section's page file: each game's latest daily price run (Dec 9, 2026, Ryan's call), the
    same prices the section and the ladders (_ladders, latest pull) show. Where a player has more than one
    main line on file (a flagged bet kept at a line that has since moved), the newest priced one wins."""
    if week is None:
        return {}
    f = DOCS / "props" / f"{season}_w{int(week):02d}.json"
    if not f.exists():
        return {}
    out = {}
    rows = json.loads(f.read_text()).get("props", [])
    for r in sorted(rows, key=lambda r: str(r.get("at") or "")):   # stable: same time keeps file order
        if r.get("alt") or r.get("s") not in LINE_STATS or r.get("L") is None:
            continue
        out[(r["t"], norm(r["n"]), r["s"])] = {"L": r["L"], "fo": _r(r.get("fo"), 3)}
    return out


def _csv_rows(f: Path):
    with f.open(newline="") as fh:
        yield from csv.DictReader(fh)


def _ladders(league: str, week: int | None, season: int | None, log_dir: Path | None = None) -> dict:
    """{(team, norm name): {stat: {"dk": [[line, over price], ...], "fd": [...]}}} from the week's prop log:
    each book's main line first, then up to LADDER_RUNGS alternate lines below it, nearest first. Uses each
    player's latest logged pull for the stat. Empty when the log has nothing for the week."""
    name, tcol = LADDER_LOG[league]
    base = log_dir or ROOT / "data" / "props"
    weekly = base / name[:-4]   # the NFL log is weekly files in prop_log/ since Dec 18, 2026 (B1)
    files = sorted(weekly.glob("*.csv")) if weekly.is_dir() else ([base / name] if (base / name).exists() else [])
    if week is None or not files:
        return {}
    latest, rows = {}, {}
    for r in (r for f in files for r in _csv_rows(f)):
        try:
            if int(float(r["season"])) != season or int(float(r["week"])) != int(week) or r["stat"] not in LADDER_STATS:
                continue
        except (KeyError, ValueError):
            continue
        k = (r["team"], norm(r["player"]), r["stat"])
        t = r[tcol]
        if t > latest.get(k, ""):
            latest[k], rows[k] = t, []
        if t == latest[k]:
            rows[k].append(r)
    out = {}
    for (team, nm, stat), rs in rows.items():
        main, alts = {}, {}
        for r in rs:
            try:
                line, books = float(r["line"]), json.loads(r["books"] or "{}")
            except ValueError:
                continue
            for book, px in books.items():
                b = LADDER_BOOKS.get(book)
                if not b or not px or px[0] is None:
                    continue
                if r["market"].endswith("_alternate"):
                    alts.setdefault(b, {})[line] = int(px[0])
                else:
                    main[b] = (line, int(px[0]))
        lad = {}
        for b, (ml, mp) in main.items():
            below = sorted(((l, p) for l, p in alts.get(b, {}).items() if l < ml - 0.01), reverse=True)[:LADDER_RUNGS]
            lad[b] = [[ml, mp]] + [[l, p] for l, p in below]
        if lad:
            out.setdefault((team, nm), {})[stat] = lad
    return out


def build(league: str, data: dict | None = None) -> dict:
    d = data if data is not None else json.loads(SRC[league].read_text())
    meta = d.get("meta", {})
    games = {}
    for g in (d.get("slate") or {}).get("games", []):
        key = str(g["game_id"]) if league == "cfb" and g.get("game_id") is not None else g["id"]
        games[key] = _game(g)
    pl = (d.get("players") or {}).get("players", [])
    # The board lists next week's players too once that week's lines are up (and college lists later
    # weeks). The feed is for the week the board is on: taking the first row's week, and keying every
    # row by team and name, once labelled the whole feed a week ahead and replaced players' numbers
    # for this week with next week's (Nov 25, 2026).
    weeks = sorted({int(p["week"]) for p in pl if p.get("week") is not None})
    week = meta.get("week") if meta.get("week") in weeks else (weeks[0] if weeks else None)
    pl = [p for p in pl if week is None or p.get("week") is None or int(p["week"]) == week]
    lines = _lines(week, meta.get("season")) if league == "nfl" else {}
    ladders = _ladders(league, week, meta.get("season"))
    players = {}
    for p in pl:
        k = f"{p['team']}|{norm(p['name'])}"
        row = {"n": p["name"], "pos": p["pos"], "g": p["game"], "st": p.get("status"),
               "p": {s: _r(p["proj"].get(s)) for s in PROJ_STATS if p["proj"].get(s)},
               "td": _r(p.get("td_any"), 3)}                    # chance of a rushing or receiving TD
        if p.get("typical"):                                    # the model's 50/50 yardage (typical.py)
            row["t"] = {s: _r(v) for s, v in p["typical"].items() if v is not None}
        why = p.get("why") or {}
        f = {k: _r(why[w], 3) for w, k in DEF_KEYS.items() if why.get(w) is not None and abs(why[w] - 1) > 1e-9}
        if f:
            row["f"] = f
        ln = {s: lines[(p["team"], norm(p["name"]), s)] for s in LINE_STATS if (p["team"], norm(p["name"]), s) in lines}
        if ln:
            row["L"] = ln
        if (p["team"], norm(p["name"])) in ladders:
            row["R"] = ladders[(p["team"], norm(p["name"]))]
        players[k] = row
    # games_through and each game's kickoff (ko) let the status page and the Watchdog see when finished
    # games are still ungraded (Dec 7, 2026: college week 14 was still ungraded two days after its games).
    return {"league": league, "season": meta.get("season"), "week": week, "generated": meta.get("generated"),
            "games_through": meta.get("games_through"), "games": games, "players": players}


def write(league: str, data: dict | None = None) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{league}.json"
    feed = build(league, data)
    try:   # moving on to a new week: keep the last feed of the week just left as <league>_prev.json. Its
        # last game is often still to play (Monday night), and the dashboards' reports read it then.
        old = json.loads(path.read_text())
        if (old.get("season") == feed.get("season") and old.get("players")
                and isinstance(old.get("week"), int) and isinstance(feed.get("week"), int) and old["week"] < feed["week"]):
            (OUT / f"{league}_prev.json").write_text(json.dumps(old, separators=(",", ":")))
    except Exception:
        pass
    path.write_text(json.dumps(feed, separators=(",", ":")))
    return path


if __name__ == "__main__":
    for lg in ("nfl", "cfb"):
        print(write(lg), round(OUT.joinpath(f"{lg}.json").stat().st_size / 1024), "KB")
