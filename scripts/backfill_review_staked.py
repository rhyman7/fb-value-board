"""One-time backfill for review item B5 (Ryan, Dec 18, 2026).

The Weekly Review listed a bet as staked only when its model `stake` was above 0, so weeks after the
haircut cap showed no staked bets. `review.week_facts` now uses `archive.shown_stake` (model, book or
bucket stake). This rewrites, in NFL weeks 8-14 and college weeks 9-15 only:
  - each game's `bets` list, from the frozen archive with the fixed rule;
  - the week summary's `bets` (W-L-P) and `units`;
  - the drafted week note "No bets were staked; ..." where the week did have staked bets, replaced
    by the line the draft writes now, marked "(corrected Dec 18, 2026)".
Every other field is left as it was (checked before writing), in the same JSON format the
review writes (both formats round-trip byte for byte). Then index.json is rebuilt.
College weeks 1-7 (the October replay) are left alone. A done marker stops a second run.

    python scripts/backfill_review_staked.py            # dry run: prints the counts
    python scripts/backfill_review_staked.py --write
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nflmodel import archive as AR, review as R  # noqa: E402

WEEKS = {"nfl": range(8, 15), "cfb": range(9, 16)}
ARCH = {"nfl": ROOT / "docs/archive", "cfb": ROOT / "docs/cfb/archive"}
MARKER = ROOT / "review/data/backfill_staked_b5.json"
OLD_NOTE = re.compile(r"No bets were staked(; [^.]*)?\.")


def staked(ag: dict, res: dict) -> list[dict]:
    out = []
    for b in ag.get("bets", []):
        if AR.shown_stake(b) > 0:
            r = next((x for x in res.get("bets", []) if x["market"] == b["market"] and x["side"] == b["side"]), {})
            out.append({"pick": b["pick"], "odds": b.get("odds"), "ev": b.get("ev_rec", b.get("ev")),
                        "result": r.get("result"), "units": r.get("units"), "clv": r.get("clv")})
    return out


def note(s: dict) -> str:
    w = s["bets"]
    return f"Staked bets: {w[0]}-{w[1]}" + (f"-{w[2]}" if w[2] else "") + f", {s['units']:+.2f} units. (corrected Dec 18, 2026)"


def main(write: bool) -> None:
    if MARKER.exists():
        print("already done:", MARKER.read_text())
        return
    log = []
    for lg, weeks in WEEKS.items():
        for wk in weeks:
            f = R.OUT / lg / f"2026_w{wk:02d}.json"
            if not f.exists():
                continue
            raw = f.read_text()
            x = json.loads(raw)
            A = json.loads((ARCH[lg] / f"2026_w{wk:02d}.json").read_text())
            before = sum(len(g["bets"]) for g in x["games"])
            new = json.loads(raw)
            for g in new["games"]:
                ag = A["games"].get(g["id"])
                if ag is not None:
                    g["bets"] = staked(ag, A["results"].get(g["id"], {}))
            sm = new["summary"]
            sm["bets"] = [sum(b["result"] == r for g in new["games"] for b in g["bets"]) for r in ("W", "L", "P")]
            sm["units"] = round(sum((b["units"] or 0) for g in new["games"] for b in g["bets"]), 2)
            # nothing but the bet lists and the two summary fields may change
            strip = lambda d: {**d, "summary": {k: v for k, v in d["summary"].items() if k not in ("bets", "units")},
                               "games": [{k: v for k, v in g.items() if k != "bets"} for g in d["games"]]}
            assert strip(new) == strip(x), f"{f.name}: a field other than bets changed"
            after = sum(len(g["bets"]) for g in new["games"])
            rf = f.with_name(f.stem + ".reads.json")
            fixed_note = False
            if rf.exists() and after:
                rraw = rf.read_text()
                rd = json.loads(rraw)
                notes = rd.get("week_notes") or []
                for i, n in enumerate(notes):
                    if isinstance(n, str) and OLD_NOTE.search(n):
                        notes[i] = OLD_NOTE.sub(note(sm), n).strip()
                        fixed_note = True
                if fixed_note and write:
                    rf.write_text(json.dumps(rd, indent=1, ensure_ascii=False))
            if write and new != x:
                f.write_text(json.dumps(new, separators=(",", ":"), allow_nan=False))
            log.append({"league": lg, "week": wk, "bets_before": before, "bets_after": after,
                        "record": sm["bets"], "units": sm["units"], "note_corrected": fixed_note})
            print(lg, wk, before, "->", after, sm["bets"], sm["units"], "note" if fixed_note else "")
    if write:
        for lg in WEEKS:
            R.write_index(lg)
        MARKER.write_text(json.dumps({"item": "B5", "approved": "2026-12-18", "weeks": log}, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    main(ap.parse_args().write)
