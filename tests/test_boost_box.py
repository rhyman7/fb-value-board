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
