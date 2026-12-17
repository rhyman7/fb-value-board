"""One-off (Dec 16, 2026; open item A6): blank the game total stored as a moneyline's close_line.

    python scripts/blank_ml_close_line.py            # print what would change
    python scripts/blank_ml_close_line.py --write    # change the archive files

Until fix 753dbdc (Dec 3, 2026, "Small fixes from the outside review"), `archive.closing_value` put
the sharp closing *total* in `close_line` for every bet that wasn't a spread, so graded moneyline
bets in the frozen weekly archives carry the game's total as their closing line (NFL weeks 8-12,
college weeks 9-13; 758 rows on Dec 16, 2026). A moneyline has no closing line: the field should be
empty, as it is for every moneyline graded since. Their close_prob and clv were computed correctly
and are left as they are, and nothing else in any file changes. No page shows the field (the
ledger's Close column already skips moneylines); this keeps a later reader from misusing it.

A sanctioned one-time correction of the frozen archives (Ryan's OK, Dec 16, 2026). Safe to run again:
a blank close_line is left alone. The files are rewritten in archive.py's own format.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIRS = (ROOT / "docs" / "archive", ROOT / "docs" / "cfb" / "archive")


def fix(d: dict) -> int:
    n = 0
    for v in (d.get("results") or {}).values():
        for b in (v.get("bets") or []) if isinstance(v, dict) else []:
            if b.get("market") == "Moneyline" and b.get("close_line") is not None:
                b["close_line"] = None
                n += 1
    return n


def main(write: bool = False) -> int:
    total = 0
    for folder in DIRS:
        for path in sorted(folder.glob("*_w*.json")):
            d = json.loads(path.read_text())
            n = fix(d)
            if n:
                print(f"{path.relative_to(ROOT)}: {n} moneyline close_line values")
                total += n
                if write:
                    path.write_text(json.dumps(d, separators=(",", ":")))
    print(f"{total} rows {'blanked' if write else 'would be blanked'}")
    return total


if __name__ == "__main__":
    main("--write" in sys.argv)
