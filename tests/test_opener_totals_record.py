"""Fix H8 (review F-22, Dec 14, 2026): an opener bet on a total shows the totals record. The NFL
openers report stores it as `openers.totals`, the college one as `openers.total`; the page read only
`total`, so an NFL opener total showed the spreads record labelled "Totals 3+ off the opener".
`openerRecord` reads either name, as `sheet._rate` has since Dec 3, and never the spreads record
for a total."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _src(f):
    m = re.search(r"^const openerRecord = .*;$", (ROOT / f).read_text(), re.M)
    assert m, f"openerRecord missing from {f}"
    return m.group(0)


@pytest.mark.parametrize("f", ["site/template.html", "site/cfb-template.html"])
def test_opener_total_reads_the_totals_record_under_either_name(f):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    spreads = {"rows": [{"threshold": 2, "rule": "spreads"}]}
    tot = {"rows": [{"threshold": 3, "rule": "totals"}]}
    cases = [
        ({**spreads, "totals": tot}, "Total"),    # NFL report
        ({**spreads, "total": tot}, "Total"),     # college report
        ({**spreads, "totals": tot}, "Spread"),
        (spreads, "Total"),                       # no totals record: none, never the spreads one
    ]
    js = _src(f) + "\nconsole.log(JSON.stringify(" + json.dumps(cases) + \
        ".map(([o, m]) => { const s = openerRecord(o, m); return s ? s.rows[0].rule : null; })));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == ["totals", "totals", "spreads", None]


@pytest.mark.parametrize("f", ["site/template.html", "site/cfb-template.html"])
def test_bucket_text_uses_the_helper(f):
    s = (ROOT / f).read_text()
    assert "const src = openerRecord(OP, b.market);" in s
    assert 'OP.total ? OP.total : OP' not in s


def test_live_nfl_report_keeps_its_totals_under_totals():
    op = json.loads((ROOT / "docs/data.json").read_text()).get("openers") or {}
    if not op:
        pytest.skip("no openers report on the live NFL board")
    assert "total" not in op and (op.get("totals") or {}).get("rows"), "the NFL report's name changed; check openerRecord"
