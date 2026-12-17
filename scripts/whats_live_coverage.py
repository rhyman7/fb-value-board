"""Model-constant coverage check for the football boards (audit item U15, Dec 17, 2026).

    python scripts/whats_live_coverage.py           # list every setting that isn't accounted for
    python scripts/whats_live_coverage.py --check   # exit 1 if any isn't (the Smoke test Action)

Every module-level setting (an UPPER_CASE name assigned at the top of a file) in nflmodel/ and
cfbmodel/ must be accounted for in one of two places:

1. A row in data/whats_live.json (applied, waiting or fitted) that names the setting (in its
   settings, flip, title, what, off or rule text) AND names its file (in settings or code).
   A name alone isn't enough: HALF_LIFE in dvp.py and in rolechange.py are different settings.
2. data/whats_live_exempt.json: a whole file ("files": path -> reason) or one setting
   ("settings": "path:NAME" -> reason). A reason is one of REASONS below, "row:<row id>" for
   machinery of a row that already names its switch, or "baseline:<hash>" for a setting that was
   part of the model before provisional changes were tracked (Nov 4, 2026, when the keep rule's
   first changes went on: fb-value-board PR #198) and hasn't changed since.

A new setting fails --check until it is given a row or an exemption. So does a baseline setting
whose value changes: the hash is of its value as written, so changing it means it is no longer
the baseline and needs a row (a model change) or another reason. This is what H26 found in
basketball (three live college pieces with no row); the check stops the same gap opening in
football. It reads code and JSON only: no board, data file or credit is touched.

Not a pytest test, for the same reason as whats_live.py --check: a stale list must never stop a
board from building.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "data" / "whats_live.json"
EXEMPT = ROOT / "data" / "whats_live_exempt.json"
DIRS = ("nflmodel", "cfbmodel")
LISTS = ("applied", "waiting", "fitted")
NAME = re.compile(r"[A-Z][A-Z0-9_]*[A-Z0-9]")
# Why a setting needs no What's live row. Anything else needs a row.
REASONS = {
    "plumbing": "paths, URLs, file and column names, schedules, retries, books to fetch: no board number depends on it",
    "staking": "a staking, bet-selection or record rule Ryan decided (fix-decisions.md), not a model change",
    "fix": "a bug fix or input correction, not a model change (decision 0.3)",
    "display": "changes only what a page shows or labels, not a projection, price or stake",
    "research": "used only by a log, a research record or a one-time script, not by a board number",
}


def settings(path: Path) -> dict[str, str]:
    """UPPER_CASE names assigned at module level (plain or annotated), each with a short hash of
    its value as written (the last assignment wins, as at import)."""
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        value = getattr(node, "value", None)
        for t in targets:
            names = [t] if isinstance(t, ast.Name) else [e for e in getattr(t, "elts", []) if isinstance(e, ast.Name)]
            for n in names:
                if NAME.fullmatch(n.id):
                    out[n.id] = value_hash(value)
    return out


def value_hash(node) -> str:
    # ast.unparse, not ast.dump: dump differs between Python versions (3.13 drops empty fields).
    return hashlib.sha1((ast.unparse(node) if node is not None else "").encode()).hexdigest()[:8]


def inventory() -> dict[str, dict[str, str]]:
    return {str(p.relative_to(ROOT)): settings(p) for d in DIRS for p in sorted((ROOT / d).glob("*.py"))}


def row_cover(live: dict) -> set[tuple[str, str]]:
    """(file, NAME) pairs a What's live row accounts for."""
    out = set()
    for key in LISTS:
        for r in live.get(key, []):
            if not isinstance(r, dict):
                continue
            files = {s["file"] for s in r.get("settings", []) if isinstance(s, dict) and "file" in s}
            code = r.get("code", [])
            files |= {str(c).split(":")[0].split(" ")[0] for c in (code if isinstance(code, list) else [code])}
            text = json.dumps({k: r.get(k) for k in ("settings", "flip", "title", "what", "off", "rule")})
            for n in set(re.findall(r"\b[A-Z][A-Z0-9_]*[A-Z0-9]\b", text)):
                out |= {(f, n) for f in files}
    return out


def problems(inv: dict, live: dict, ex: dict) -> tuple[list[str], list[str]]:
    """(unaccounted settings, bad or stale exemptions)."""
    cover = row_cover(live)
    rows = {r["id"] for key in LISTS for r in live.get(key, []) if isinstance(r, dict)}
    files, sets = ex.get("files", {}), ex.get("settings", {})
    bad = [f"{k}: file reason {v!r} is not one of {', '.join(REASONS)}" for k, v in files.items() if v not in REASONS]
    bad += [f"{k}: no longer in the code" for k in files if k not in inv]
    missing = []
    for k, v in sets.items():
        f, _, n = k.partition(":")
        kind, _, arg = str(v).partition(":")
        if f not in inv or n not in inv[f]:
            bad.append(f"{k}: exempted, but no longer in the code")
        elif kind == "row" and arg not in rows:
            bad.append(f"{k}: row {arg!r} is not in data/whats_live.json")
        elif kind == "baseline" and arg != inv[f][n]:
            missing.append(f"{k}: value changed since the Nov 4, 2026 baseline (now {inv[f][n]}); a model "
                           "change needs a row, anything else another reason")
        elif kind not in ("row", "baseline") and v not in REASONS:
            bad.append(f"{k}: reason {v!r} is not one of {', '.join(REASONS)}, row:<id> or baseline:<hash>")
    for f, names in inv.items():
        if f in files:
            continue
        missing += [f"{f}:{n}" for n in names if (f, n) not in cover and f"{f}:{n}" not in sets]
    return missing, bad


def main() -> int:
    live = json.loads(LIVE.read_text(encoding="utf-8"))
    ex = json.loads(EXEMPT.read_text(encoding="utf-8"))
    inv = inventory()
    missing, bad = problems(inv, live, ex)
    n = sum(len(v) for v in inv.values())
    for m in missing:
        print(f"no row or exemption: {m}")
    for b in bad:
        print(f"exemption problem: {b}")
    if missing or bad:
        print(f"\n{len(missing)} of {n} settings unaccounted for, {len(bad)} exemption problems.\n"
              "Give each a row in data/whats_live.json (a model change) or an entry in "
              "data/whats_live_exempt.json with a reason (CONVENTIONS.md, 'Model-constant coverage').")
        return 1 if "--check" in sys.argv[1:] else 0
    print(f"{n} settings in {len(inv)} files: every one has a What's live row or an exemption.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
