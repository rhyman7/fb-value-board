"""Fix H4 (review F-07, Dec 13, 2026): the Live record's Close column shows the closing line in
the pick's own terms. Ledger close_line is stored home-favoured-positive (the away side's
handicap), so a home-side spread pick shows its negative, as recommended._close_own does."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _close_own_src(f):
    m = re.search(r"^  const closeOwn = .*;$", (ROOT / f).read_text(), re.M)
    assert m, f"closeOwn missing from {f}"
    return m.group(0)


@pytest.mark.parametrize("f", ["site/template.html", "site/cfb-template.html"])
def test_close_column_reads_in_the_picks_own_sign(f):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    rows = [
        {"market": "Spread", "side": "home", "close_line": -17.0},    # MIA +15.5, closed MIA +17
        {"market": "Spread", "side": "home", "close_line": 4.5},      # home favourite at the close: -4.5
        {"market": "Spread", "side": "away", "close_line": 3.5},      # away rows unchanged
        {"market": "Spread", "side": "home", "close_line": 0},
        {"market": "Total", "side": "over", "close_line": 44.5},
        {"market": "Moneyline", "side": "home", "close_line": 44.5},  # old rows held the total
        {"market": "Spread", "side": "home", "close_line": None},
    ]
    js = _close_own_src(f).strip() + "\nconsole.log(JSON.stringify(" + json.dumps(rows) + ".map(closeOwn)));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == ["17", "-4.5", "3.5", "0", "44.5", "", ""]


def test_live_home_spreads_mostly_agree_with_their_own_line_after_the_flip():
    """On the live ledgers most spread picks close on the same side of zero as the line taken
    (the few that don't crossed pick'em or moved a lot); before the flip most home rows didn't."""
    for f in ("docs/data.json", "docs/cfb/data.json"):
        rows = [r for r in json.loads((ROOT / f).read_text())["ledger"]["rows"]
                if r["market"] == "Spread" and r["side"] == "home" and r.get("close_line") not in (None, 0) and r.get("line")]
        if len(rows) < 20:
            continue
        agree = sum((r["line"] > 0) == (-r["close_line"] > 0) for r in rows)
        assert agree / len(rows) > 0.8, (f, agree, len(rows))
