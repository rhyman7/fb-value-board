"""College board build for the shadow columns: live inputs recorded once, then replayed (fix D1).

    SHADOW_NET=DIR SHADOW_NET_MODE=record python scripts/shadow_cfb_build.py   # fetch, save, build
    SHADOW_NET=DIR python scripts/shadow_cfb_build.py                          # build from the saved inputs

Why: the reach check's college build runs with --offline (no ESPN or CFBD lines, no wind forecasts,
no starting-QB fetch), so its numbers differ from the published board (Dec 4 first run: 83% equal).
A live build in every column would fetch at a different minute, mixing line moves into each column.
So the shadow's first college build of a run fetches the live inputs and saves them; every other
build, the baseline and each column in every shard, replays the same ones. What a flip changes
(model code and data files) still applies; only these four fetches are fixed:
  espn.current_lines, cfbd.current_lines (only with CFBD_API_KEY), weather.fill_wind,
  starters.fetch (docs/starters.json).
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cfbmodel import cfbd, espn, pipeline, starters as QBS, weather  # noqa: E402

NET = Path(os.environ.get("SHADOW_NET") or ROOT / "shadow-net")
MODE = os.environ.get("SHADOW_NET_MODE", "replay")
FILE = NET / "cfb_live.pkl"
store: dict = pickle.loads(FILE.read_bytes()) if MODE == "replay" and FILE.exists() else {}
if MODE == "replay" and not store:
    sys.exit(f"no recorded college inputs at {FILE}: run once with SHADOW_NET_MODE=record")


def _calls(name, fn):
    def wrapped(*a, **k):
        key = (name, repr(a), repr(sorted(k.items())))
        if MODE == "record":
            store[key] = fn(*a, **k)
        elif key not in store:
            raise RuntimeError(f"{name}{a} was not recorded")
        return store[key].copy() if hasattr(store[key], "copy") else store[key]
    return wrapped


_fill = weather.fill_wind


def fill_wind(games, verbose=True):
    if MODE == "record":
        out = _fill(games, verbose=verbose)
        cols = ["wind"] + [c for c in out.columns if c not in games.columns]
        store["wind"] = out[["game_id"] + cols].copy()
        return out
    w = store["wind"]
    g = games.copy()
    for c in w.columns[1:]:
        g[c] = g["game_id"].map(w.set_index("game_id")[c])
    return g


_fetch = QBS.fetch


def fetch(path=None, *a, verbose=True, **k):
    path = QBS.PATH if path is None else path
    if MODE == "record":
        ok = _fetch(path, *a, verbose=verbose, **k)
        store["starters"] = (ok, Path(path).read_text() if Path(path).exists() else None)
        return ok
    ok, text = store["starters"]
    if text is not None:
        Path(path).write_text(text)
    return ok


espn.current_lines = _calls("espn.current_lines", espn.current_lines)
cfbd.current_lines = _calls("cfbd.current_lines", cfbd.current_lines)
weather.fill_wind = fill_wind
QBS.fetch = fetch

if __name__ == "__main__":
    pipeline.run(refresh=False, with_backtest=False, verbose=False, live=True)
    if MODE == "record":
        NET.mkdir(parents=True, exist_ok=True)
        FILE.write_bytes(pickle.dumps(store))
