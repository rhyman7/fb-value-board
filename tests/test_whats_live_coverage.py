"""scripts/whats_live_coverage.py: the model-constant coverage check (audit item U15).

Synthetic inputs only, so a stale exemptions file never fails a board build (the real files are
checked by `whats_live_coverage.py --check` in the Smoke test Action)."""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import whats_live_coverage as W  # noqa: E402

LIVE = {"applied": [{"id": "row-a", "settings": [{"label": "KNOB", "file": "nflmodel/a.py"}], "code": ["nflmodel/a.py"],
                     "title": "A knob"}], "waiting": [], "fitted": []}
H = W.value_hash(ast.parse("1.5", mode="eval").body)


def inv(**extra):
    base = {"nflmodel/a.py": {"KNOB": "k", "HELPER": "h"}, "nflmodel/b.py": {"KNOB": "k", "RIDGE": H},
            "nflmodel/log.py": {"DIR": "d"}}
    base["nflmodel/b.py"].update(extra)
    return base


EX = {"files": {"nflmodel/log.py": "plumbing"},
      "settings": {"nflmodel/a.py:HELPER": "row:row-a", "nflmodel/b.py:KNOB": "fix", "nflmodel/b.py:RIDGE": f"baseline:{H}"}}


def test_all_accounted_for():
    assert W.problems(inv(), LIVE, EX) == ([], [])


def test_new_setting_fails():
    missing, bad = W.problems(inv(NEW_TERM="n"), LIVE, EX)
    assert missing == ["nflmodel/b.py:NEW_TERM"] and bad == []


def test_row_name_needs_the_rows_file():
    ex = {"files": EX["files"], "settings": {k: v for k, v in EX["settings"].items() if k != "nflmodel/b.py:KNOB"}}
    assert W.problems(inv(), LIVE, ex)[0] == ["nflmodel/b.py:KNOB"]   # KNOB in b.py isn't row-a's KNOB


def test_baseline_value_change_fails():
    i = inv()
    i["nflmodel/b.py"]["RIDGE"] = W.value_hash(ast.parse("2.0", mode="eval").body)
    missing, _ = W.problems(i, LIVE, EX)
    assert len(missing) == 1 and missing[0].startswith("nflmodel/b.py:RIDGE: value changed")


def test_bad_and_stale_exemptions():
    ex = {"files": {"nflmodel/log.py": "plumbing", "nflmodel/gone.py": "plumbing"},
          "settings": {**EX["settings"], "nflmodel/a.py:HELPER": "row:no-such-row", "nflmodel/b.py:KNOB": "because",
                       "nflmodel/b.py:OLD": "fix"}}
    _, bad = W.problems(inv(), LIVE, ex)
    assert any("gone.py" in b for b in bad) and any("no-such-row" in b for b in bad)
    assert any("'because'" in b for b in bad) and any("OLD: exempted, but no longer" in b for b in bad)


def test_settings_reads_module_level_names(tmp_path):
    p = tmp_path / "m.py"
    p.write_text("A_B = 1\nlower = 2\nXY: int = 3\nCC, DD = 4, 5\nZ = 9\nA_B = 6\ndef f():\n    INNER = 7\n")
    got = W.settings(p)
    assert set(got) == {"A_B", "XY", "CC", "DD"}   # one-letter names are aliases, not settings
    assert got["A_B"] == W.value_hash(ast.parse("6", mode="eval").body)
