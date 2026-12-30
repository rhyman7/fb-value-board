"""The boost calculator sizes nothing from the model's chance (review item I12, Dec 19, 2026).

Both boards stake the model at 0 (HAIRCUT_CAP), so `renderBoost()` judges a boost on the
sharp no-vig chance alone and shows the model's chance as information only.
"""
import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"


def _render_boost(name: str) -> str:
    text = (SITE / name).read_text()
    m = re.search(r"function renderBoost\(\) \{(.*?)\n\}\n", text, re.S)
    assert m, f"renderBoost() not found in {name}"
    return m.group(1)


def test_boost_box_has_no_model_sized_stake():
    for name in ("template.html", "cfb-template.html"):
        body = _render_boost(name)
        assert "kelly" not in body.lower(), name
        assert "evAt(b.prob)" not in body, name
        assert "not used for stakes" in body, name
        assert "bet up to the book's boost cap" in body, name


def test_only_a_sharp_reference_gives_a_verdict():
    """Review item I26 (Ryan, Dec 22, 2026, option A): props and derivatives the sharp book doesn't quote
    show an estimate, never "+EV" or "bet up to the cap"."""
    for name in ("template.html", "cfb-template.html"):
        body = _render_boost(name)
        assert 'sharp = ref === "sharp"' in body, name
        assert "sharp && ev > 0 && (boost || st > 0) ? H(" in body, name   # the chip
        assert '(!sharp ? "" : ev <= 0 ?' in body, name                 # the bet / no bet line
        assert body.count("Estimate only") == 2 and "Rough estimate" in body, name


def test_the_books_own_line_is_priced():
    for name in ("template.html", "cfb-template.html"):
        text = (SITE / name).read_text()
        for el in ("boost-type", "boost-game", "boost-player", "boost-side", "boost-line", "boost-rung", "boost-book", "boost-odds", "boost-pct"):
            assert f'id="{el}"' in text, (name, el)
        body = _render_boost(name)
        assert "o.at(x)" in body and "b.market_prob" not in body, name   # the chance at the line entered, not the anchor's


def test_no_boost_never_says_bet_up_to_the_cap():
    """Second review F29 (Dec 29, 2026): "bet up to the book's boost cap" needs a boost entered. With none, the box
    gives the board's own stake at that book or says there is none, and the worth allows for a refunded push."""
    for name in ("template.html", "cfb-template.html"):
        body = _render_boost(name)
        assert 'boost ? "+EV against the sharp number: bet up to the book\'s boost cap." : plain' in body, name
        assert body.count("boost cap") == 1, name
        for words in ("No boost entered: ", "the card's stake applies", "tracked, no stake.", "no stake on the board at this price."):
            assert words in body, (name, words)
        assert "* (1 - push)" in body and "o.push(x)" in body, name
