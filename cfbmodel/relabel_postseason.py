"""One-time relabel of the 2026 bowls from week 1 to week 20 (fix H1, Dec 13, 2026; Ryan chose option A).

Before H1 the college board labelled every bowl and playoff game with ESPN's postseason week (1):
board id `2026_01_AWAY_HOME`, week 1, archive file `2026_w01.json`. H1 labels them
`config.POSTSEASON_WEEK` (20). The records written before the fix still say week 1, and Recommended,
the ledger and Best Bets skip a row they already hold by `row_id` (which contains the board id), so
without this relabel the same picks would be logged a second time under the new id.

What it changes, once: in each record below, the bowl's old id becomes `2026_20_AWAY_HOME`, and a row
whose week is 1 and that names a bowl gets week 20. The bowls' archive entries (games, players, teams;
none had results) move from `2026_w01.json` to `2026_w20.json`. Bets, books, prices, times and results
are untouched. A sanctioned correction like B1's `regrade_no_snap`: it runs at the first college
build after the merge (`college()`, from `pipeline.run`) and at the first market alerts run after
that (`market()`, from `run_market.py alerts`, whose workflow commits `data/market`). Each writes a
done marker and never runs again; the college marker also keeps the id map the market step uses.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
from pathlib import Path

import pandas as pd

from . import config as C

SEASON = 2026
ROOT = C.ROOT
MARKER = C.DATA / "relabel_postseason_done.json"
MARKET_MARKER = ROOT / "data" / "market" / "relabel_postseason_done.json"

COLLEGE_FILES = ["data/recommended/cfb_picks.csv", "data/cfb/ledger.csv", "data/cfb/ledger_status.csv",
                 "data/cfb/bestbets.csv", "data/parlays/cfb_log.csv", "data/parlays/cfb_sgp_log.csv",
                 "data/forecast_log/cfb_2026.csv", "data/forecast_log/cfb_2026_inputs.csv"]
MARKET_FILES = ["data/market/gaps_state.json", "data/market/gaps.csv"]


def id_map(root: Path = ROOT, season: int = SEASON) -> dict[str, str]:
    """Old board id -> new board id for every postseason game in the week-1 archive."""
    arch = root / "docs" / "cfb" / "archive" / f"{season}_w01.json"
    cache = root / "data" / "cfb" / "cache" / f"games_{season}.csv"
    if not arch.exists() or not cache.exists():
        return {}
    g = pd.read_csv(cache, usecols=["game_id", "postseason"])
    post = set(g.loc[g["postseason"] == 1, "game_id"].astype(int))
    games = json.loads(arch.read_text())["games"]
    prefix = f"{season}_01_"
    return {k: f"{season}_{C.POSTSEASON_WEEK:02d}_" + k[len(prefix):]
            for k, v in games.items() if k.startswith(prefix) and int(v.get("game_id") or 0) in post}


def _pattern(m: dict[str, str]):
    keys = sorted(m, key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z0-9&_-])(" + "|".join(map(re.escape, keys)) + r")(?![A-Za-z0-9&_-])")


def relabel_text(text: str, m: dict[str, str]) -> tuple[str, int]:
    if not m:
        return text, 0
    return _pattern(m).subn(lambda x: m[x.group(1)], text)


def relabel_csv(path: Path, m: dict[str, str]) -> int:
    """Rename ids in every field; a row whose week is 1 and that names a bowl gets week 20."""
    if not path.exists() or not m:
        return 0
    raw = path.read_text()
    rows = list(csv.reader(io.StringIO(raw)))
    if not rows:
        return 0
    head, wk = rows[0], (rows[0].index("week") if "week" in rows[0] else None)
    new_ids, pat, n = set(m.values()), _pattern(m), 0
    for r in rows[1:]:
        hit = False
        for i, v in enumerate(r):
            v2, k = pat.subn(lambda x: m[x.group(1)], v)
            if k:
                r[i], n, hit = v2, n + k, True
            elif not hit and any(x in v for x in new_ids):
                hit = True
        if hit and wk is not None and wk < len(r) and r[wk].strip() in ("1", "1.0"):
            r[wk] = str(C.POSTSEASON_WEEK)
    if n:
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(rows)
        path.write_text(buf.getvalue())
    return n


def relabel_json_text(path: Path, m: dict[str, str]) -> int:
    if not path.exists() or not m:
        return 0
    t, n = relabel_text(path.read_text(), m)
    if n:
        path.write_text(t)
    return n


def move_archive(m: dict[str, str], root: Path = ROOT, season: int = SEASON) -> int:
    """Move the bowls' entries from w01 to w20 under their new ids, with week 20."""
    from . import archive
    arch = root / "docs" / "cfb" / "archive"
    src = arch / f"{season}_w01.json"
    if not src.exists() or not m:
        return 0
    a = json.loads(src.read_text())
    dst = arch / f"{season}_w{C.POSTSEASON_WEEK:02d}.json"
    b = archive._load(dst, season, C.POSTSEASON_WEEK)
    moved = 0
    for old, new in m.items():
        for part in ("games", "players", "teams", "results", "actuals", "full"):
            if part in a and isinstance(a[part], dict) and old in a[part]:
                v = json.loads(relabel_text(json.dumps(a[part].pop(old)), m)[0])
                if part == "games":
                    v["week"] = C.POSTSEASON_WEEK
                    moved += 1
                b.setdefault(part, {}).setdefault(new, v)
    if moved:
        archive._save(src, a)
        archive._save(dst, b)
        archive.write_index(arch)
    return moved


def _done(marker: Path) -> bool:
    return marker.exists()


def college(root: Path = ROOT, verbose: bool = True) -> dict | None:
    """The college build's part: archive, Recommended, ledger, Best Bets, parlay and forecast logs."""
    marker = root / MARKER.relative_to(ROOT)
    if _done(marker):
        return None
    m = id_map(root)
    counts = {f: relabel_csv(root / f, m) for f in COLLEGE_FILES}
    counts["archive games moved"] = move_archive(m, root)
    rec = {"done_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "fix": "H1", "map": m, "counts": counts}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(rec, indent=1))
    if verbose:
        print(f"  H1 relabel: {len(m)} bowls week 1 -> {C.POSTSEASON_WEEK}; {counts}")
    return rec


def market(root: Path = ROOT, verbose: bool = True) -> dict | None:
    """The market alerts part (data/market), after the college build has relabelled."""
    marker, college_marker = root / MARKET_MARKER.relative_to(ROOT), root / MARKER.relative_to(ROOT)
    if _done(marker) or not college_marker.exists():
        return None
    m = json.loads(college_marker.read_text()).get("map") or {}
    counts = {}
    for f in MARKET_FILES:
        counts[f] = relabel_csv(root / f, m) if f.endswith(".csv") else relabel_json_text(root / f, m)
    rec = {"done_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "fix": "H1", "counts": counts}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(rec, indent=1))
    if verbose:
        print(f"  H1 relabel (market): {counts}")
    return rec
