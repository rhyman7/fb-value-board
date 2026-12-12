"""College final scores from ESPN's public scoreboard when cfbfastR is late (fix G3, Dec 11, 2026).

cfbfastR usually posts a college game's final 8-16 hours after kickoff, but twice in 2026 it took
much longer (week 10 up to 96 h; week 14, the conference championships, 134-159 h), and nothing on
the college board could be graded meanwhile. This module fills those games' scores from ESPN's
scoreboard, **for grading only**: the ledger, Best Bets, the Recommended list and the archive.
The model's inputs (ratings, player projections) keep waiting for cfbfastR, which keeps its data in
one piece. College props are not graded from here: they need cfbfastR's player box score.

Rules
  - A game is filled only if it is on the current season's frame, has no final from cfbfastR, kicked
    off at least HOURS hours ago (and not more than MAX_DAYS days ago), and ESPN marks it completed.
  - The frame's `game_id` is ESPN's own event id, so the match is by id. ESPN's home and away are
    put on the frame's home team by team id, as espn.orient does for lines (ESPN can list the other
    team home at neutral sites). If the two teams don't match either way round, the game is skipped.
  - Every game filled is logged once in data/cfb/espn_finals.csv (scores already on the frame's home
    team). When cfbfastR later posts a final, cfbfastR's score is used from then on; `check` compares
    the two and returns any game whose scores differ, which the build raises as a warning. Regrading
    such a game's records is a separate, approved step (records are never rewritten silently).
  - Any failure (no network, a changed feed) changes nothing: the games just wait, as before.
"""
from __future__ import annotations

import datetime as dt
import json
import urllib.request
from pathlib import Path

import pandas as pd

from . import config as C

URL = ("https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard"
       "?groups=80&dates={d}&limit=400")
HOURS = 30          # cfbfastR normally posts within 8-16 h; past this a game is treated as late
MAX_DAYS = 21       # don't reach back further than this
LOG = C.DATA / "espn_finals.csv"
COLS = ["game_id", "kickoff", "home_id", "away_id", "home_score", "away_score", "home_h1", "away_h1", "read_at", "source"]
ET = "America/New_York"


def _int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def _half(linescores) -> int | None:
    pts = {}
    for p in linescores or []:
        per = _int(p.get("period")) if isinstance(p, dict) else None
        v = p.get("value") if isinstance(p, dict) else None
        if per is not None and v is not None:
            pts[per] = float(v)
    if 1 not in pts or 2 not in pts:
        return None
    return int(round(pts[1] + pts[2]))


def parse_event(ev: dict) -> dict | None:
    """A finished event's id, ESPN's home and away team ids, scores and half-time scores; None if
    the event isn't final or anything needed is missing."""
    comp = (ev.get("competitions") or [{}])[0]
    st = ((comp.get("status") or ev.get("status") or {}).get("type") or {})
    if not st.get("completed"):
        return None
    teams = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    h, a = teams.get("home"), teams.get("away")
    if not h or not a:
        return None
    hid, aid = _int((h.get("team") or {}).get("id") or h.get("id")), _int((a.get("team") or {}).get("id") or a.get("id"))
    hs, as_ = _int(h.get("score")), _int(a.get("score"))
    if None in (hid, aid, hs, as_) or _int(ev.get("id")) is None:
        return None
    return {"game_id": int(ev["id"]), "espn_home_id": hid, "espn_away_id": aid, "home_score": hs, "away_score": as_,
            "home_h1": _half(h.get("linescores")), "away_h1": _half(a.get("linescores"))}


def fetch(dates: list[str]) -> list[dict]:
    """Finished events on these ESPN scoreboard dates (YYYYMMDD, US Eastern). A date that fails is skipped."""
    out = []
    for d in sorted(set(dates)):
        try:
            req = urllib.request.Request(URL.format(d=d), headers={"User-Agent": "cfb-model"})
            with urllib.request.urlopen(req, timeout=30) as r:
                sb = json.loads(r.read())
        except Exception as exc:
            print(f"  no ESPN scoreboard for {d} ({exc})")
            continue
        for ev in sb.get("events") or []:
            try:
                x = parse_event(ev)
            except Exception:
                x = None
            if x:
                out.append(x)
    return out


def late_games(games: pd.DataFrame, now: dt.datetime) -> pd.DataFrame:
    """Games with no final that kicked off between MAX_DAYS days and HOURS hours ago."""
    ko = pd.to_datetime(games["kickoff"], utc=True, errors="coerce")
    now = pd.Timestamp(now).tz_convert("UTC") if pd.Timestamp(now).tzinfo else pd.Timestamp(now, tz="UTC")
    no_final = games["home_score"].isna() | games["away_score"].isna()
    window = (ko <= now - pd.Timedelta(hours=HOURS)) & (ko >= now - pd.Timedelta(days=MAX_DAYS))
    return games[no_final & window]


def orient(frame_row, ev: dict) -> dict | None:
    """ESPN's result on the frame's home team, or None if the teams don't match."""
    gh, ga = int(frame_row["home_id"]), int(frame_row["away_id"])
    if (ev["espn_home_id"], ev["espn_away_id"]) == (gh, ga):
        return {"home_score": ev["home_score"], "away_score": ev["away_score"], "home_h1": ev["home_h1"], "away_h1": ev["away_h1"]}
    if (ev["espn_home_id"], ev["espn_away_id"]) == (ga, gh):
        return {"home_score": ev["away_score"], "away_score": ev["home_score"], "home_h1": ev["away_h1"], "away_h1": ev["home_h1"]}
    return None


def fill(games: pd.DataFrame, now: dt.datetime | None = None, fetcher=fetch, log: Path | None = LOG) -> tuple[pd.DataFrame, dict]:
    """A copy of `games` with ESPN's final filled in for late games (and `played` set where the frame
    has that column), plus {game_id: (home_h1, away_h1)} for the filled games' half-time scores.
    New fills are appended to `log`. The input frame is not changed."""
    now = now or dt.datetime.now(dt.timezone.utc)
    g = games.copy()
    late = late_games(g, now)
    if late.empty:
        return g, {}
    ko = pd.to_datetime(late["kickoff"], utc=True)
    # ESPN files a game under its US Eastern date; a late-night kickoff is also asked for by its UTC date
    dates = [k.tz_convert(ET).strftime("%Y%m%d") for k in ko] + [k.strftime("%Y%m%d") for k in ko]
    try:
        events = {e["game_id"]: e for e in fetcher(dates)}
    except Exception as exc:
        print(f"  ESPN finals skipped ({exc})")
        return g, {}
    halves, rows = {}, []
    stamp = pd.Timestamp(now).strftime("%Y-%m-%d %H:%M")
    for i, r in late.iterrows():
        ev = events.get(int(r["game_id"]))
        if ev is None:
            continue
        res = orient(r, ev)
        if res is None:
            print(f"  ESPN final for game {int(r['game_id'])}: teams don't match the board's; not used")
            continue
        g.loc[i, ["home_score", "away_score"]] = [res["home_score"], res["away_score"]]
        if "played" in g:
            g.loc[i, "played"] = True
        if res["home_h1"] is not None and res["away_h1"] is not None:
            halves[str(int(r["game_id"]))] = (res["home_h1"], res["away_h1"])
        rows.append({"game_id": int(r["game_id"]), "kickoff": pd.Timestamp(r["kickoff"]).strftime("%Y-%m-%dT%H:%MZ"),
                     "home_id": int(r["home_id"]), "away_id": int(r["away_id"]), **res, "read_at": stamp, "source": "espn"})
    if rows:
        print(f"  ESPN finals: {len(rows)} late game(s) graded from ESPN's scoreboard (cfbfastR has no final yet)")
        if log is not None:
            _append(log, rows)
    return g, halves


def _append(path: Path, rows: list[dict]) -> None:
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLS)
    new = pd.DataFrame(rows)[COLS]
    new = new[~new["game_id"].isin(old["game_id"])]
    if len(new):
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([old, new], ignore_index=True)[COLS].to_csv(path, index=False)


def check(games: pd.DataFrame, path: Path = LOG) -> list[dict]:
    """Games graded from ESPN whose cfbfastR final has since arrived with different scores."""
    if not path.exists():
        return []
    e = pd.read_csv(path)
    if e.empty:
        return []
    f = games.dropna(subset=["home_score", "away_score"]).drop_duplicates("game_id").set_index("game_id")
    out = []
    for r in e.itertuples(index=False):
        if r.game_id not in f.index:
            continue
        c = f.loc[r.game_id]
        if (int(c["home_score"]), int(c["away_score"])) != (int(r.home_score), int(r.away_score)):
            out.append({"game_id": int(r.game_id), "espn": [int(r.home_score), int(r.away_score)],
                        "cfbfastR": [int(c["home_score"]), int(c["away_score"])]})
    return out
