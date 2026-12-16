"""What's live, reach check: does each listed setting actually change what the boards show?

    python scripts/whats_live_reach.py --static            # quick: every row has a flip, every flip applies
    python scripts/whats_live_reach.py                     # every row: rebuild with it flipped (about 2 min a row)
    python scripts/whats_live_reach.py --rows a,b          # just these rows
    python scripts/whats_live_reach.py --shard 2/6         # the 2nd of 6 equal slices (the Action's matrix)

Why (Dec 3, 2026 model review, fix A4): `whats_live.py --check` only confirms each setting can be
found. It passed for two weeks while the college stacked margin never reached the board
(nflmodel/slate.with_market overwrote it). This check proves the opposite direction: each row's
`flip` in data/whats_live.json is applied to the code or data, the board is rebuilt offline from
the same inputs, and the check fails if nothing the board writes under docs/ changed.

- `flip.edits`: text replacements, each `find` must occur exactly once in its file (`to` replaces it);
  `json_del` / `json_set` edit a key of a JSON file (`json_set` needs the key to exist, unless
  `"create": true`: a waiting row writing back a key it removed), `json_del_match` removes every key under a path
  that contains `contains`; `flip.delete` removes a file. `flip.note` says when the flip is not
  exactly the row's "off" (a fitted value has no off; the old values were not kept).
- `flip.boards`: which builds to rerun, `nfl` (nflmodel.pipeline + the Props section) and/or `cfb`
  (run_cfb.py + the college Props section). Both run offline: no download, no Odds API call.
- `flip.needs: ["pff"]`: the setting only does anything with the private PFF data (.pff-data/). Without
  it the row is reported SKIPPED (never passed); the Action checks the data out with PFF_DATA_TOKEN.
- `flip.fresh`: saved files the offline build would otherwise reuse (a cache built from inputs the
  setting reads). The row gets its own baseline: both builds run with these files deleted, so both
  rebuild them.
- `flip.quiet`: why the setting can do nothing in some weeks (it acts only on players listed
  Questionable, say). If nothing changes, the row is reported QUIET: not passed, and not a failure
  of the run. It is REACHES in a week when it acts.
- `flip.reach: "shadow"`: the setting acts only where prop chances are priced against live odds
  (propmarket.price, which needs the Odds API) and in the shadow columns, so an offline build can't
  show it under docs/. Both builds then also hash what scripts/shadow_columns.extract logs for each
  board (the model's chance and mean at every Props line, re-priced from the rebuilt board), and the
  row REACHES if that changes. The row gets its own baseline. (Dec 4, 2026, fix E5: nfl-posted-offset.)
- `flip.skip`: a reason the row cannot be flipped (a fitted value, not a switch). Reported, never passed.
- A `waiting` row is switched off, so its flip turns it ON: the same question, the other way round.

Needs a clean git tree (it restores docs/ and data/ with git between builds) and the downloaded
files in data/raw/ (one ordinary build, `python run.py --no-backtest`, fetches them). Runs in the
"What's live reach" Action, never in the board builds: a failing row must not stop a board.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIST = ROOT / "data" / "whats_live.json"
PY = sys.executable

# Each board: the commands that rebuild it offline. The Props sections run after their board, as in
# the Update board Actions (they read the board's data.json).
BOARDS = {
    "nfl": [[PY, "-c", "from nflmodel import pipeline; pipeline.run(refresh=False, with_backtest=False, verbose=False)"],
            [PY, "-c", "from nflmodel import propboard; propboard.build()"]],
    "cfb": [[PY, "run_cfb.py", "--no-backtest", "--no-refresh", "--offline"],
            [PY, "-m", "nflmodel.cfbpropboard"]],
}
# Clock times the build stamps (generated, built, frozen_at, ...): blanked before comparing, so two
# builds of the same inputs match. Dates alone are kept.
CLOCK = re.compile(rb"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z| UTC|[+-]\d{2}:?\d{2})?")


# ---------------------------------------------------------------- the flip itself

def _jpath(obj, path):
    for k in path[:-1]:
        obj = obj[k]
    return obj


def apply_flip(flip: dict, root: Path = ROOT) -> list[str]:
    """Apply a row's flip to the files under root. Returns problems (and applies nothing) if any edit
    would not apply exactly as written."""
    bad, plan, pending = [], [], {}
    for ed in flip.get("edits", []):
        f = root / ed["file"]
        if not f.is_file():
            bad.append(f"{ed['file']} not found")
            continue
        text = pending.get(f, f.read_text())   # edits to the same file stack (fix D4, Dec 4, 2026)
        if "find" in ed:
            n = text.count(ed["find"])
            if n != 1:
                bad.append(f"{ed['file']}: the text to flip occurs {n} times, not once: {ed['find']!r}")
                continue
            pending[f] = text.replace(ed["find"], ed["to"])
            plan.append((f, pending[f]))
        else:
            data = json.loads(text)
            path = ed.get("json_del") or ed.get("json_set") or ed.get("json_del_match")
            try:
                parent = _jpath(data, path)
                if "json_del_match" in ed:               # every key under path containing the text
                    sub = parent[path[-1]]
                    gone = [k for k in sub if ed["contains"] in k]
                    if not gone:
                        raise KeyError(ed["contains"])
                    for k in gone:
                        del sub[k]
                elif "json_del" in ed:
                    del parent[path[-1]]
                else:
                    if path[-1] not in parent and not ed.get("create"):   # create: write back a removed key
                        raise KeyError(path[-1])
                    parent[path[-1]] = ed["value"]
            except (KeyError, IndexError, TypeError):
                bad.append(f"{ed['file']}: key {path} not found")
                continue
            pending[f] = json.dumps(data, indent=1) + "\n"
            plan.append((f, pending[f]))
    for d in flip.get("delete", []):
        if not (root / d).is_file():
            bad.append(f"{d} not found (the flip deletes it)")
        else:
            plan.append((root / d, None))
    if bad:
        return bad
    for f, body in plan:
        f.unlink() if body is None else f.write_text(body)
    return []


def rows(data: dict) -> list[dict]:
    return [dict(e, _sec=sec) for sec in ("applied", "waiting", "fitted") for e in data.get(sec, [])]


def static_problems(data: dict) -> list[str]:
    """No build: every row has a flip or a skip reason, names its boards, and its edits would apply."""
    out = []
    applied = {e["id"]: e for e in data.get("applied", [])}
    for rid in ((data.get("recheck") or {}).get("combo") or {}).get("rows") or []:   # fix G2
        e = applied.get(rid)
        if e is None:
            out.append(f"recheck.combo names {rid}, which isn't a live row in \"applied\"")
        elif e.get("kept") == "fix" or e.get("status") == "waiting":
            out.append(f"recheck.combo names {rid}, which the January recheck doesn't judge")
        elif "skip" in (e.get("flip") or {"skip": 1}):
            out.append(f"recheck.combo names {rid}, which has no flip to switch it")
    for e in rows(data):
        fl = e.get("flip")
        if not fl:
            out.append(f"{e['id']}: no \"flip\" (how the reach check switches it); add one, or \"flip\": {{\"skip\": reason}}")
            continue
        if "skip" in fl:
            continue
        out += [f"{e['id']}: flip.fresh names {f}, which doesn't exist (a new season's file?)"
                for f in fl.get("fresh", []) if not (ROOT / f).is_file()]
        if not set(fl.get("boards", [])) <= set(BOARDS) or not fl.get("boards"):
            out.append(f"{e['id']}: flip.boards must name nfl and/or cfb")
        import tempfile, shutil
        with tempfile.TemporaryDirectory() as tmp:          # dry run on copies of the files it touches
            t = Path(tmp)
            for p in [x["file"] for x in fl.get("edits", [])] + fl.get("delete", []):
                if (ROOT / p).is_file():
                    (t / p).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(ROOT / p, t / p)
            out += [f"{e['id']}: {b}" for b in apply_flip(fl, t)]
    return out


# ---------------------------------------------------------------- builds

def _git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def restore() -> None:
    """Back to the committed tree: undo the flip and everything the build wrote. Ignored files
    (data/raw/, .pff-data/) stay."""
    _git("checkout", "--", ".")
    _git("clean", "-fdq")


def fingerprint() -> dict[str, str]:
    """A hash of every JSON/JS file under docs/, with clock times blanked."""
    return {f.relative_to(ROOT).as_posix(): hashlib.sha1(CLOCK.sub(b"<t>", f.read_bytes())).hexdigest()
            for f in sorted((ROOT / "docs").rglob("*")) if f.suffix in (".json", ".js") and f.is_file()}


def build(boards: list[str], shadow: bool = False) -> tuple[dict[str, str], str]:
    for b in boards:
        for cmd in BOARDS[b]:
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if r.returncode:
                return {}, f"{' '.join(cmd[-1:])} failed:\n{(r.stdout + r.stderr)[-1500:]}"
    fp = fingerprint()
    for b in boards if shadow else []:      # flip.reach "shadow": what the shadow columns would log
        code = ("import sys, json, hashlib; sys.path.insert(0, 'scripts'); import shadow_columns as S; "
                f"x = S.extract({b!r}); print(len(x), hashlib.sha1(json.dumps(x, sort_keys=True).encode()).hexdigest())")
        r = subprocess.run([PY, "-c", code], cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            return {}, f"shadow extract {b} failed:\n{(r.stdout + r.stderr)[-1500:]}"
        fp[f"shadow:{b}"] = r.stdout.strip().splitlines()[-1]
    return fp, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", action="store_true", help="only check the flips apply; no builds")
    ap.add_argument("--rows", help="comma-separated row ids")
    ap.add_argument("--shard", help="i/n: run the i-th of n slices of the rows (rows grouped by board)")
    ap.add_argument("--board", help="only rows that rebuild this board")
    a = ap.parse_args()
    data = json.loads(LIST.read_text())
    bad = static_problems(data)
    if a.static:
        for b in bad:
            print("PROBLEM  " + b)
        print(f"{len(bad)} problem(s)" if bad else f"Reach (static): every row has a flip that applies ({len(rows(data))} rows).")
        return 1 if bad else 0
    if bad:
        for b in bad:
            print("PROBLEM  " + b)
        return 1
    if _git("status", "--porcelain").strip():
        print("The git tree has changes. Commit or stash them first: this check restores docs/ and data/ with git between builds.")
        return 2

    todo = rows(data)
    if a.rows:
        want = set(a.rows.split(","))
        todo = [e for e in todo if e["id"] in want]
    if a.board:
        todo = [e for e in todo if a.board in e["flip"].get("boards", [])]
    if a.shard:                                         # consecutive slices of the rows sorted by board, so
        i, n = (int(x) for x in a.shard.split("/"))     # a slice mostly needs one baseline build
        todo = sorted(todo, key=lambda e: (e["flip"].get("boards", ["~"]), e["id"]))
        k = -(-len(todo) // n)
        todo = todo[(i - 1) * k:i * k]
    pff = (ROOT / ".pff-data").is_dir()
    results, base = [], {}
    for e in todo:
        fl = e["flip"]
        if "skip" in fl:
            results.append((e["id"], "SKIPPED", fl["skip"]))
            continue
        if "pff" in fl.get("needs", []) and not pff:
            results.append((e["id"], "SKIPPED", "needs the private PFF data (.pff-data/), not here"))
            continue
        boards = fl["boards"]
        fresh = fl.get("fresh", [])
        shadow = fl.get("reach") == "shadow"
        # this row needs its own baseline: caches rebuilt, the shadow hash, or more than one board.
        # Two boards' baselines can't be merged: each one-board baseline holds the other board's
        # files as committed, not rebuilt, so the merge compared committed files with rebuilt ones
        # (fix H14, review F-25; only role-change-spread has two boards today)
        own = bool(fresh) or shadow or len(boards) > 1

        def clear():
            for p in fresh:
                (ROOT / p).unlink(missing_ok=True)
        if own:                                         # this row's own baseline (caches rebuilt, shadow hash)
            t = time.time()
            clear()
            ref, err = build(boards, shadow)
            restore()
            if err:
                results.append((e["id"], "FAILED", f"the row's own baseline broke: {err}"))
                continue
            print(f"  baseline {e['id']} (own): {time.time() - t:.0f} s", flush=True)
        for b in [] if own else boards:               # the unflipped build, once per board per run
            if b not in base:
                t = time.time()
                fp, err = build([b])
                restore()
                if err:
                    print(f"BASELINE {b} build failed: {err}")
                    return 1
                base[b] = fp
                print(f"  baseline {b}: {len(fp)} files, {time.time() - t:.0f} s", flush=True)
        t = time.time()
        apply_flip(fl)
        clear()
        fp, err = build(boards, shadow)
        restore()
        if err:
            results.append((e["id"], "FAILED", f"the build with it flipped broke: {err}"))
        else:
            ref = ref if own else {k: v for b in boards for k, v in base[b].items()}
            moved = sorted(k for k in set(ref) | set(fp) if ref.get(k) != fp.get(k))
            if moved:
                results.append((e["id"], "REACHES", f"{len(moved)} files change: {', '.join(moved[:4])}{' ...' if len(moved) > 4 else ''}"))
            elif fl.get("quiet"):
                results.append((e["id"], "QUIET", f"nothing changes this week; {fl['quiet']}"))
            else:
                results.append((e["id"], "FAILED", "flipping it changes nothing the board writes under docs/"))
        print(f"  {results[-1][0]}: {results[-1][1]} ({time.time() - t:.0f} s)", flush=True)

    print()
    for rid, verdict, why in results:
        print(f"{verdict:8} {rid}: {why}")
    failed = [r for r in results if r[1] == "FAILED"]
    print(f"\n{sum(r[1] == 'REACHES' for r in results)} reach the board, {len(failed)} failed, "
          f"{sum(r[1] == 'QUIET' for r in results)} quiet this week, "
          f"{sum(r[1] == 'SKIPPED' for r in results)} skipped (quiet and skipped are listed above, not passed).")
    out = os.environ.get("GITHUB_STEP_SUMMARY")
    if out:
        with open(out, "a") as f:
            f.write("| Row | Result | Detail |\n|---|---|---|\n")
            f.writelines(f"| {r} | {v} | {w.splitlines()[0][:200]} |\n" for r, v, w in results)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
