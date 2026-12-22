"""Stakes also read in $10 units, to a tenth and never rounded to a whole unit (review item I19, Dec 22, 2026)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1] / "site"
PAGES = ("template.html", "cfb-template.html")


def _line(text, start):
    return next(x for x in text.splitlines() if x.startswith(start))


@pytest.mark.parametrize("name", PAGES)
def test_units_follow_the_bankroll_and_are_not_rounded_to_whole_units(name):
    if not shutil.which("node"):
        pytest.skip("node not installed")
    text = (SITE / name).read_text()
    js = "\n".join(["const state = { bankroll: 1000 }; const comma = String; const pct = x => (100 * x).toFixed(1) + '%';",
                    _line(text, "const UNIT ="), _line(text, "const unitsText ="), _line(text, "const stakeMoney ="), _line(text, "const stakeText ="),
                    "const out = [0.0127, 0.0032, 0.01, 0.0002, 0.03].map(unitsText); out.push(stakeText({ stake: 0.0127 }), stakeText({ stake: 0 }));",
                    "state.bankroll = 500; out.push(unitsText(0.0127)); console.log(JSON.stringify(out));"])
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out == ["1.3 units", "0.3 units", "1 unit", "under 0.1 units", "3.0 units", "$13 (1.3%), 1.3 units", "—", "0.6 units"]


@pytest.mark.parametrize("name", PAGES)
def test_every_stake_on_a_staked_bet_carries_units(name):
    text = (SITE / name).read_text()
    assert "document.createTextNode(unitsText(st))" in text              # the Best bets card and its PDF
    assert "u: unitsText(s)" in text                                  # egStake: the bet cards and the verdict
    assert 'text: st.u + " · " + st.p' in text and '"Stake " + st.t + ", " + st.u' in text
    assert re.search(r'stake: "\$" \+ comma\(Math\.round\(sheetStake\(b, q\) \* state\.bankroll\)\) \+ " \(" \+ unitsText', text)   # the top tile
