"""One-off (Dec 14, 2026; fix H7): regrade the Parlays record's NFL prop legs voided for players who played.

    python scripts/regrade_parlay_voids.py            # print what would change
    python scripts/regrade_parlay_voids.py --write    # change data/parlays/nfl_results.csv and nfl_sgp_results.csv

The Parlays record's results files are append-only; this is their first sanctioned correction (like
the prop log's scripts/regrade_no_snap.py, fix B1). Before Dec 14, 2026 `parlaylog.leg_result`
voided any prop leg whose player had no line in the archive's box scores, even when he was active
and on the field. The prop log grades such a player as a real 0 (`proplog.no_stats_status`); the
books do too. The rule is now `proplog.Settle`, the one the graders use. Only NFL rows that hold a
void leg are looked at; each is graded again with the new rule and rewritten (result, units and the
leg counts, or leg_results for same-game pairs) when it changes. graded_at stays. Nothing else in the
files changes. Safe to run again: a row already regraded grades the same.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import parlaylog as PL  # noqa: E402


def _rows(path: Path):
    with path.open(newline="") as f:
        rd = csv.DictReader(f)
        return rd.fieldnames, list(rd)


def _write(path: Path, cols, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)          # the csv module's default line ending, as the graders' to_csv
        w.writeheader()
        w.writerows(rows)


def main(write: bool = False, root: Path = PL.DIR) -> int:
    changed = 0
    for name, sgp in (("nfl", False), ("nfl_sgp", True)):
        lpath, rpath = root / f"{name}_log.csv", root / f"{name}_results.csv"
        if not (lpath.exists() and rpath.exists()):
            continue
        log = pd.read_csv(lpath).drop_duplicates("key").set_index("key")
        cols, rows = _rows(rpath)
        voided = [r for r in rows if r["key"] in log.index and
                  ("P" in r.get("leg_results", "") if sgp else int(float(r.get("legs_void") or 0)) > 0)]
        if not voided:
            continue
        settle = PL.settler("nfl", log.loc[[r["key"] for r in voided], "season"].dropna().astype(int).unique())
        cache, n = {}, 0
        for r in voided:
            x = log.loc[r["key"]]
            k = (int(x["season"]), int(x["week"]))
            if k not in cache:
                cache[k] = PL._archive("nfl", *k)
            if not cache[k]:
                continue
            legs = json.loads(x["legs"])
            res = [PL.leg_result(l, cache[k], settle) for l in legs]
            if any(v is None for v in res):
                continue
            if sgp:
                new = {"result": "L" if "L" in res else "P" if "P" in res else "W", "leg_results": "".join(res)}
            else:
                won = [l for l, v in zip(legs, res) if v == "W"]
                lost = sum(v == "L" for v in res)
                result, units = ("L", -1.0) if lost else ("P", 0.0) if not won else \
                    ("W", float(np.prod([PL._dec(l["price"]) for l in won])) - 1)
                new = {"result": result, "units": str(round(units, 4)), "legs_won": str(len(won)),
                       "legs_lost": str(int(lost)), "legs_void": str(sum(v == "P" for v in res))}
            if any(str(r[c]) != v and not (c == "units" and abs(float(r[c]) - float(v)) < 1e-9) for c, v in new.items()):
                labs = [l.get("lab") for l, v, o in zip(legs, res, r.get("leg_results") or [None] * len(legs)) if l["m"] == "prop"]
                print(f"  {name} {r['kind']} wk{k[1]}: {r['result']} {r.get('units', '')} -> {new['result']} {new.get('units', '')}  {labs}")
                r.update(new)
                n += 1
        if write and n:
            _write(rpath, cols, rows)
        print(f"{name}: {n} rows {'regraded' if write else 'would be regraded'} (of {len(voided)} with a void leg)")
        changed += n
    return changed


if __name__ == "__main__":
    main(write="--write" in sys.argv)
