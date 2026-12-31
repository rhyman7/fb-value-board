"""One-time correction (Outstanding tracker L4, Dec 31, 2026; Ryan: "fix the three items").

Ole Miss at Oklahoma moved from Nov 14 to Nov 15, 2026 and was filed under Week 12 for six hours.
1. docs/cfb/archive/2026_w12.json: the Week 12 copy comes out. The real one, frozen eight minutes before
   kickoff, stays in Week 11.
2. data/cfb/ledger_status.csv: the Week 12 Over 48.5 is noted as off the sheet at the first build after
   the game went back to Week 11 (2026-11-14 21:28 UTC). One row is added; none is changed.
Marker: data/corrections/2026-12-31-l4-moved-game.json. Running it again does nothing.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cfbmodel import archive as A  # noqa: E402

GAME = "2026_12_MISS_OU"
ROW = f"{GAME}|Total|over,2026-11-14 21:28,0"


def main() -> None:
    p = ROOT / "docs/cfb/archive/2026_w12.json"
    d = json.loads(p.read_text())
    if GAME in d["games"]:
        A.drop_game(d, GAME)
        A._save(p, d)
    s = ROOT / "data/cfb/ledger_status.csv"
    lines = s.read_text().splitlines()
    if ROW not in lines:
        i = next(k for k, x in enumerate(lines[1:], 1) if x.split(",")[1] > "2026-11-14 21:28")
        s.write_text("\n".join(lines[:i] + [ROW] + lines[i:]) + "\n")
    m = ROOT / "data/corrections/2026-12-31-l4-moved-game.json"
    m.parent.mkdir(exist_ok=True)
    m.write_text(json.dumps({"files": ["docs/cfb/archive/2026_w12.json", "data/cfb/ledger_status.csv"],
                             "decision": "Outstanding tracker L4: Ole Miss at Oklahoma counted once, Ryan, Dec 31, 2026", "date": "2026-12-31"}, indent=1) + "\n")


if __name__ == "__main__":
    main()
