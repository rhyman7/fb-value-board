"""Second review F5: betting words and green belong only to a side with a stake."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_market as RM

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["site/template.html", "site/cfb-template.html"]


def bet(**k):
    return {"market": "Spread", "side": "away", "tier": "opener", "stake": 0.0, "bucket_stake": 0.0, "books": [], **k}


@pytest.mark.parametrize("b,want", [
    (bet(opener_hold=True), "Tracked, no stake"),
    (bet(tier="price", price_hold=True), "Tracked, no stake"),
    (bet(tier=None), "No stake"),
    (bet(tier=None, bucket_stake=0.01), "No stake"),
    (bet(bucket_stake=0.011), "Staked 1.1% of bankroll"),
])
def test_stake_word(b, want):
    r = {"game": "G", "market": "Spread", "side": "away"}
    assert RM.stake_word([{"id": "G", "bets": [b]}], r) == want
    assert RM.stake_word([], r) == "No stake"


def test_alert_texts_say_the_stake(tmp_path, monkeypatch):
    from nflmodel import sheet as SH
    (tmp_path / "docs").mkdir()
    game = {"id": "2026_17_HOU_GB", "home": "GB", "away": "HOU", "kickoff": "2099-01-03T18:00Z", "bets": [bet(opener_hold=True)]}
    (tmp_path / "docs" / "data.json").write_text(json.dumps({"meta": {}, "slate": {"games": [game]}}))
    row = {"game": game["id"], "away": "HOU", "home": "GB", "kickoff": game["kickoff"], "market": "Spread", "side": "away", "pick": "HOU +4.5",
           "model": 0.8, "opener": 4.5, "now": 4.5, "gap_open": 3.7, "left": 3.7, "move": 0.0, "closed": 0.0, "status": "Live",
           "bucket": {"threshold": 3}, "tease": {"line": 10.5, "prob": 0.70, "wong": False, "clears": False}}
    monkeypatch.setattr(RM.C, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(RM, "GAPS_STATE", tmp_path / "s.json")
    monkeypatch.setattr(RM, "GAPS_LOG", tmp_path / "g.csv")
    monkeypatch.setattr(RM, "_fresh_lines", lambda lg, g: ({}, None))
    monkeypatch.setattr(SH, "line_moves", lambda *a, **k: [dict(row)])
    try:
        from cfbmodel import relabel_postseason
        monkeypatch.setattr(relabel_postseason, "market", lambda: None)
    except ImportError:
        pass
    push, out = tmp_path / "p.txt", tmp_path / "a.md"
    assert RM.cmd_alerts(SimpleNamespace(push=str(push), out=str(out))) == 0
    title, body = push.read_text().split("\n", 1)
    assert title == "Line movement: NFL 1"          # market.yml reads the leagues from this line
    assert "Live. Tracked, no stake. 6-pt tease to +10.5 (70%)" in body
    assert "| Live | Tracked, no stake |" in out.read_text() and "bet a Live side" not in out.read_text()
    assert (tmp_path / "g.csv").read_text().splitlines()[0] == ",".join(RM.GAPS_COLS)   # the log's columns are unchanged


@pytest.mark.parametrize("f", PAGES)
def test_page_rule(f):
    s = (ROOT / f).read_text()
    assert not re.search("bet it now", s, re.I)
    assert "mb && ON_CARD(mb) ? \"good\" : \"\"" in s            # Line movement's green tag
    assert "g.bets.filter(ON_CARD)" in s                         # the game card leads with a staked bet
    assert "const cell = ON_CARD(b) ? evCell : spct" in s        # Best prices' highlight
