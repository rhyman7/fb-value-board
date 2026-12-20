"""College bowl games are left out of every record, test and backtest (Ryan, Dec 20, 2026;
Project doc claude/plan-bowls-out-of-record-2026-12-20.md).

Too many players opt out or play limited snaps for a bowl to measure the model fairly. Bowl
picks are still logged and graded (the logs are append-only); every record, total, win rate,
return, unit figure, CLV average and release stat leaves them out, and record pages don't list
them. College Football Playoff games count, every round. Conference championships and
Army-Navy are regular season. Scoring only: the college model is still fit on bowl games.
NFL and basketball are not affected.

data/cfb/postseason.csv lists every college postseason game since 2014 (game_id = ESPN id, the
boards' data_id), with its season, kind ("bowl" or "cfp") and the schedule's note. A postseason
game is a Playoff game when its note contains "College Football Playoff", "CFP" or "Semifinal"
(the 4-team era's semifinals carry bowl names, so the dashboard's "starts with" test is not
enough before 2024); every other postseason game is a bowl. The college build adds the current
season's games from the cfbfastR full schedule (`refresh`); a failed download changes nothing.

Use: `is_bowl(ids)` (a Series or one id), `drop_bowls(frame, col)`; `is_bowl_key(key)` for a
college board key ("2026_20_KENN_TLSA", as the Parlays and Props logs store it), read through the
frozen week-20 archives and the live board (`id` -> ESPN `game_id`). An NFL id or key never matches.
"""
from __future__ import annotations

import glob
import io
import json
import urllib.request
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "cfb" / "postseason.csv"
COLS = ["game_id", "season", "kind", "note"]
SCHEDULE = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-cfb-raw/main/cfb/schedules/csv/cfb_schedule_{s}.csv"
PLAYOFF_WORDS = ("college football playoff", "cfp", "semifinal")


def playoff_note(note) -> bool:
    n = str(note or "").lower()
    return any(w in n for w in PLAYOFF_WORDS)


def kinds(sched: pd.DataFrame, season: int) -> pd.DataFrame:
    """The postseason rows of one cfbfastR schedule as COLS."""
    p = sched[sched["season_type"].astype(str) == "3"]
    note = p["notes_headline"].fillna("").astype(str)
    return pd.DataFrame({"game_id": p["id"].astype(int).astype(str), "season": int(season),
                         "kind": ["cfp" if playoff_note(n) else "bowl" for n in note], "note": note})


def read() -> pd.DataFrame:
    if not PATH.exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(PATH, dtype=str, keep_default_na=False)


@lru_cache(maxsize=1)
def bowl_ids() -> frozenset:
    t = read()
    return frozenset(t.loc[t["kind"] == "bowl", "game_id"].astype(str))


def _key(v) -> str:
    s = str(v).strip()
    return s[:-2] if s.endswith(".0") else s


def is_bowl(ids):
    """True for a college bowl game's ESPN id (the boards' data_id). A Series gives a Series."""
    b = bowl_ids()
    if isinstance(ids, pd.Series):
        return ids.map(lambda v: _key(v) in b).astype(bool)
    return _key(ids) in b


def drop_bowls(x: pd.DataFrame, col: str = "data_id") -> pd.DataFrame:
    """The frame without its college bowl rows (a frame without `col` is returned unchanged)."""
    if col not in x.columns or not len(x):
        return x
    return x[~is_bowl(x[col])]


@lru_cache(maxsize=1)
def key_map() -> dict:
    """College board key -> ESPN id for postseason (week-20) games: the frozen archives, then the
    live board for games not yet frozen."""
    out = {}
    files = sorted(glob.glob(str(ROOT / "docs" / "cfb" / "archive" / "*_w20.json")))
    for f in files + [str(ROOT / "docs" / "cfb" / "data.json")]:
        try:
            d = json.load(open(f))
        except Exception:
            continue
        games = d.get("games") if "games" in d else (d.get("slate") or {}).get("games")
        for g in (games.values() if isinstance(games, dict) else games or []):
            if g.get("id") and g.get("game_id") is not None:
                out.setdefault(str(g["id"]), _key(g["game_id"]))
    return out


def is_bowl_key(key) -> bool:
    """True for a college bowl's board key (e.g. "2026_20_KENN_TLSA")."""
    eid = key_map().get(str(key))
    return eid is not None and eid in bowl_ids()


ROUNDS = (("national championship", "National Championship"), ("semifinal", "Semifinal"),
          ("quarterfinal", "Quarterfinal"), ("first round", "First Round"))


@lru_cache(maxsize=1)
def _notes() -> dict:
    t = read()
    return dict(zip(t["game_id"].astype(str), zip(t["kind"], t["note"])))


def round_of(game_id) -> str | None:
    """"Bowl", the Playoff round ("First Round" ... "National Championship", "Playoff" if the note
    names none), or None for a game not in the postseason list."""
    kn = _notes().get(_key(game_id))
    if kn is None:
        return None
    if kn[0] == "bowl":
        return "Bowl"
    low = str(kn[1]).lower()
    return next((name for key, name in ROUNDS if key in low), "Playoff")


def all_bowl_legs(legs) -> bool:
    """True when every leg of a logged parlay (its `legs` JSON, each leg's game in "g") is in a
    college bowl. Ryan, Dec 20, 2026: a parlay with any non-bowl leg counts as is; only an
    all-bowl parlay is left out."""
    try:
        gs = [l.get("g") for l in (json.loads(legs) if isinstance(legs, str) else legs or [])]
    except Exception:
        return False
    return bool(gs) and all(is_bowl_key(g) for g in gs)


def refresh(season: int, fetch=None) -> int:
    """Add this season's postseason games from the cfbfastR full schedule (rows already listed
    keep their kind unless the note changed). Returns the number of rows added or changed."""
    def go():
        req = urllib.request.Request(SCHEDULE.format(s=season), headers={"User-Agent": "cfb-model"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return pd.read_csv(io.BytesIO(r.read()), low_memory=False)
    try:
        sched = (fetch or go)()
    except Exception as exc:
        print(f"  college postseason list: no schedule for {season} ({exc}); kept as is")
        return 0
    new = kinds(sched, season)
    old = read()
    have = old.set_index("game_id")
    changed = [r for r in new.itertuples(index=False)
               if r.game_id not in have.index or have.at[r.game_id, "note"] != r.note]
    if not changed:
        return 0
    keep = old[~old["game_id"].isin({r.game_id for r in changed})]
    out = pd.concat([keep, pd.DataFrame(changed, columns=COLS)], ignore_index=True)
    out["season"] = out["season"].astype(int)
    out.sort_values(["season", "game_id"], kind="stable").to_csv(PATH, index=False)
    bowl_ids.cache_clear()
    key_map.cache_clear()
    _notes.cache_clear()
    return len(changed)
