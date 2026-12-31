"""Keep every week's college predictions: frozen at kickoff, graded once played.
Same files and method as nflmodel/archive.py, under docs/cfb/archive/.

docs/cfb/archive/<season>_w<WW>.json   one file per week:
    games    board id -> the game's entry at the last refresh before kickoff
    players  board id -> that game's player projections at the same moment
    teams    board id -> each team's projected volume and regulars who missed its last game
    results  board id -> final score and each bet's result in units
    actuals  board id -> player id -> box score, every player in it (a player not projected
             before the game also carries name, pos and team); full lists the board ids whose
             actuals are the whole box score (see nflmodel/archive.py)
docs/cfb/archive/index.json            the weeks on file, with each week's record

Grading covers the board's side of each spread and total, the flagged bets, and the
projection itself: winners picked and the average miss on margin and total, next to the
line's. Weeks before the board went live are backfilled from the walk-forward replay
(the same model, fitted only on earlier games) and marked "backfilled".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nflmodel.archive import box_actuals, closing_value, fill_box, no_bowls, player_misses, shown_stake

from . import config as C

ARCH = C.DOCS / "archive"
BOX = ["pass_att", "completions", "pass_yds", "pass_td", "ints", "carries", "rush_yds", "rush_td", "receptions", "rec_yds", "rec_td"]
GAME_KEYS = ["id", "game_id", "week", "date", "time", "away", "home", "away_name", "home_name", "away_record", "home_record",
             "neutral", "early", "weight", "roof", "wind", "away_qb", "home_qb", "market", "model", "proj", "win", "bets",
             "opening_spread", "opening_total", "line_source", "anchor", "sharp_open", "books"]


def _path(season, week, root=ARCH):
    return root / f"{season}_w{int(week):02d}.json"


def _load(path, season, week):
    if path.exists():
        return json.loads(path.read_text())
    return {"season": season, "week": int(week), "games": {}, "players": {}, "teams": {}, "results": {}, "actuals": {}}


def _save(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, separators=(",", ":")))


PARTS = ("games", "players", "teams", "results", "actuals")


def drop_game(d: dict, key: str) -> None:
    """Take one game out of a week's file."""
    for part in PARTS:
        (d.get(part) or {}).pop(key, None)
    if key in (d.get("full") or []):
        d["full"] = [k for k in d["full"] if k != key]


def moved_copies(root=ARCH) -> set:
    """(file name, board id) of every copy of a game that a later copy replaced: a game moved to
    another week gets a new board id, so it is saved in both weeks' files (Outstanding tracker L4,
    Dec 31, 2026). The copy saved last is the game; the others are never graded."""
    seen = {}
    for path in sorted(root.glob("*_w*.json")):
        for key, g in json.loads(path.read_text())["games"].items():
            if not g.get("backfilled"):
                seen.setdefault((str(g.get("id"))[:4], str(g.get("game_id"))), []).append((str(g.get("frozen_at")), path.name, key))
    return {(name, key) for v in seen.values() if len(v) > 1 for _, name, key in sorted(v)[:-1]}


def _drop_moved(saved: dict, now, root=ARCH) -> int:
    """A game just saved under a new week leaves its old week's file (saved: data game id -> (file, board
    id)). A copy whose own kickoff has passed is a record and stays; `grade` leaves it out."""
    n = 0
    for path in sorted(root.glob("*_w*.json")):
        d = json.loads(path.read_text())
        old = [k for k, g in d["games"].items() if saved.get(g.get("game_id")) not in (None, (path.name, k)) and k not in d["results"]
               and not g.get("backfilled") and str(k)[:4] == saved[g["game_id"]][1][:4] and pd.Timestamp(g["kickoff"]) > now]
        for k in old:
            drop_game(d, k)
        if old:
            _save(path, d)
            n += len(old)
    return n


def snapshot(out: dict, games: pd.DataFrame, now=None, root=ARCH, backfilled: bool = False, slate: list | None = None, players=None) -> int:
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    slate = slate if slate is not None else ((out.get("slate") or {}).get("games") or [])
    if not slate:
        return 0
    players = players if players is not None else (out.get("players") or {})
    pl, tm = players.get("players") or [], players.get("teams") or []
    ko = games.set_index("game_id")["kickoff"]
    when = out["meta"].get("generated")
    files, saved, n = {}, {}, 0
    for g in slate:
        gid = g["game_id"]
        if gid not in ko.index:
            continue
        k = pd.Timestamp(ko[gid])
        if not backfilled and k <= now:
            continue
        season = int(str(g["id"])[:4])
        path = _path(season, g["week"], root)
        d = files.setdefault(path, _load(path, season, g["week"]))
        if backfilled and g["id"] in d["games"] and not d["games"][g["id"]].get("backfilled"):
            continue                                   # never overwrite a live snapshot with the replay
        d["games"][g["id"]] = {**{x: g.get(x) for x in GAME_KEYS}, "kickoff": k.strftime("%Y-%m-%dT%H:%MZ"),
                               "frozen_at": "replay" if backfilled else when, "backfilled": backfilled}
        saved[gid] = (path.name, g["id"])
        gp = [p for p in pl if p["game"] == g["id"]]
        if gp or g["id"] not in d["players"]:
            d["players"][g["id"]] = gp
            d["teams"][g["id"]] = [t for t in tm if t["game"] == g["id"]]
        n += 1
    for path, d in files.items():
        _save(path, d)
    if saved and not backfilled:
        _drop_moved(saved, now, root)
    return n


def _bet_result(b, g, margin, total):
    from .bets import half
    mk, side = b["market"], b["side"]
    if mk == "Spread":
        diff = (margin - float(half(g["market"]["spread"]))) * (1 if side == "home" else -1)
    elif mk == "Total":
        diff = (total - float(half(g["market"]["total"]))) * (1 if side == "over" else -1)
    else:
        diff = margin * (1 if side == "home" else -1)
    if diff == 0:
        return "P", 0.0
    if diff < 0:
        return "L", -1.0
    o = float(b["odds"])
    return "W", round(o / 100 if o > 0 else 100 / -o, 4)


def grade(games: pd.DataFrame, pg: pd.DataFrame | None, root=ARCH, close: dict | None = None, curve=None,
          info: pd.DataFrame | None = None) -> int:
    """close / curve: the sharp book's closing quotes and the line curve, for closing line value
    (nflmodel/archive.closing_value). info (player_id -> name, position) names the box-score
    players who were not projected; without it only the projected players' lines are kept."""
    if not root.exists():
        return 0
    close = close or {}
    sched = games.set_index("game_id")
    box = pg.set_index("game_id") if pg is not None and len(pg) else None
    names = info["name"].to_dict() if info is not None and "name" in info else {}
    poss = info["position"].to_dict() if info is not None and "position" in info else {}

    def actuals(d, key):
        g = d["games"][key]
        gid = g.get("game_id")
        if box is None or gid not in box.index or gid not in sched.index:
            return None
        r = sched.loc[gid]
        side = {int(r["home_id"]): g.get("home"), int(r["away_id"]): g.get("away")} if "home_id" in r else {}
        ids = {p["id"] for p in d["players"].get(key, [])}
        b = box.loc[[gid]]
        if info is None:
            b = b[b["player_id"].astype(str).isin(ids)]
        pid = lambda row: str(int(row.player_id))
        meta = lambda row: {"name": names.get(int(row.player_id)), "pos": poss.get(int(row.player_id)),
                            "team": side.get(int(row.team_id)) if hasattr(row, "team_id") and pd.notna(row.team_id) else None}
        return box_actuals(b, BOX, ids, pid, meta)

    n, moved = 0, moved_copies(root)
    for path in sorted(root.glob("*_w*.json")):
        d = json.loads(path.read_text())
        changed = False
        for key, g in d["games"].items():
            gid = g.get("game_id")
            if key in d["results"] or gid not in sched.index or (path.name, key) in moved:
                continue
            r = sched.loc[gid]
            if pd.isna(r["home_score"]) or pd.isna(r["away_score"]):
                continue
            hs, as_ = float(r["home_score"]), float(r["away_score"])
            margin, total = hs - as_, hs + as_
            bets = []
            for b in g.get("bets") or []:
                res, units = _bet_result(b, g, margin, total)
                bets.append({"market": b["market"], "side": b["side"], "result": res, "units": units,
                             **closing_value(b, g, close.get(gid), curve)})
            d["results"][key] = {"home_score": hs, "away_score": as_, "bets": bets}
            a = actuals(d, key)
            if a is not None:
                d["actuals"][key] = a
                if info is not None:
                    d["full"] = sorted(set(d.get("full") or []) | {key})
            changed, n = True, n + 1
        if info is not None and fill_box(d, lambda key: actuals(d, key)):
            changed = True
        if changed:
            _save(path, d)
    return n


def summarize(d: dict) -> dict:
    """A week's record. College bowls are left out (no_bowls; Ryan, Dec 20, 2026, applied here Dec 31)."""
    d = no_bowls(d)
    rec = {"spread": [0, 0, 0], "total": [0, 0, 0], "bets": 0, "bet_wlp": [0, 0, 0], "units": 0.0, "staked": 0.0, "graded": 0,
           "clv_n": 0, "clv_sum": 0.0, "beat_close": 0,
           "winners": [0, 0], "line_winners": [0, 0], "miss": {"margin": 0.0, "line_margin": 0.0, "total": 0.0, "line_total": 0.0},
           "pmiss": player_misses(d, rec_gate="receptions")}
    for key, g in d["games"].items():
        res = d["results"].get(key)
        if not res:
            continue
        rec["graded"] += 1
        byk = {(b["market"], b["side"]): b for b in res["bets"]}
        for mk, k in (("Spread", "spread"), ("Total", "total")):
            sides = [b for b in g.get("bets") or [] if b["market"] == mk]
            if sides:
                pick = max(sides, key=lambda b: b.get("prob") or 0)
                r = byk.get((mk, pick["side"]))
                if r:
                    rec[k]["WLP".index(r["result"])] += 1
        for b in g.get("bets") or []:
            st = shown_stake(b)
            if st > 0:
                r = byk.get((b["market"], b["side"]))
                if r:
                    rec["bets"] += 1
                    rec["bet_wlp"]["WLP".index(r["result"])] += 1
                    rec["staked"] += st
                    rec["units"] += st * r["units"]
                    if r.get("clv") is not None:
                        rec["clv_n"] += 1
                        rec["clv_sum"] += r["clv"]
                        rec["beat_close"] += int(r["clv"] > 0)
        margin, total = res["home_score"] - res["away_score"], res["home_score"] + res["away_score"]
        if margin != 0:
            rec["winners"][0 if np.sign(g["proj"]["margin"]) == np.sign(margin) else 1] += 1
            rec["line_winners"][0 if np.sign(g["market"]["spread"]) == np.sign(margin) else 1] += 1
        rec["miss"]["margin"] += abs(g["proj"]["margin"] - margin)
        rec["miss"]["line_margin"] += abs(g["market"]["spread"] - margin)
        rec["miss"]["total"] += abs(g["proj"]["total"] - total)
        rec["miss"]["line_total"] += abs(g["market"]["total"] - total)
    if rec["graded"]:
        rec["miss"] = {k: round(v / rec["graded"], 2) for k, v in rec["miss"].items()}
    rec["units"], rec["staked"] = round(rec["units"], 4), round(rec["staked"], 4)
    rec["clv"] = round(rec["clv_sum"] / rec["clv_n"], 4) if rec["clv_n"] else None
    del rec["clv_sum"]
    rec["backfilled"] = bool(d["games"]) and all(g.get("backfilled") for g in d["games"].values())
    return rec


def write_index(root=ARCH) -> list:
    rows = []
    for path in sorted(root.glob("*_w*.json")):
        every = json.loads(path.read_text())
        d = no_bowls(every)
        bowls = [k for k in every["games"] if k not in d["games"]]      # Past weeks doesn't list these; the Matchups view does
        rows.append({"file": path.name, "season": d["season"], "week": d["week"], "games": len(d["games"]),
                     "players": sum(len(v) for v in d["players"].values()), **summarize(d), **({"bowls": bowls} if bowls else {})})
    if rows:
        _save(root / "index.json", {"weeks": rows})
    return rows


def update(out, games, pg, now=None, root=ARCH, verbose=True, close=None, curve=None, info=None):
    saved = snapshot(out, games, now, root)
    graded = grade(games, pg, root, close, curve, info)
    write_index(root)
    if verbose:
        print(f"  archive: {saved} games saved before kickoff, {graded} newly graded")
