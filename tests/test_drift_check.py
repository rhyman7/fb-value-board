"""The read-only drift check (review item N8)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("drift_check", ROOT / "scripts" / "drift_check.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)
CFG = json.loads(D.RULES.read_text())


def ids(text):
    return [h["rule"] for h in D.wording("x.md", text, CFG["rules"])]


def test_live_wording_is_found_and_history_is_not():
    assert ids("Open a pull request and merge it yourself once they pass.") == ["merge-yourself"]
    assert ids('Until Dec 18, 2026 this bullet said "merge it yourself"; in practice') == []
    assert ids("run the checks, and merge it\n  yourself once they pass") == ["merge-yourself"]
    assert ids("This task's own data files: merge it yourself if they pass") == []
    assert ids("Read data/props/prop_log.csv for the prices") == ["single-file-log"]
    assert ids("College props: data/props/cfb_prop_log.csv") == []
    assert ids('track.load("data/plays_log.json", {})') == []
    assert ids("Reply with 'do U7' to run it") == ["old-tracker-id"]
    assert ids("When Ryan says \"do M7\" or \"do N8\"") == []
    assert ids('titles end "Nightly Hardwood Slate", the\nname it used to have') == ["old-site-name"]


def test_named_files_and_docs():
    own = {"scripts/a.py"}
    assert D.named_files("r/scripts/tasks/t.md", "run scripts/a.py then scripts/gone.py", own, own) == ["scripts/gone.py"]
    assert D.docs_named("read claude/x.md\nclaude/y.py moved to the archive repo") == {"claude/x.md": False, "claude/y.py": True}
    assert D.docs_named("work in /home/claude/x.md") == {}


def test_task_settings():
    ok = {"name": "Weekly digest", "model": CFG["task_model"], "project": "this", "push": "yes"}
    assert D.check_tasks([ok, ok | {"name": "Kalshi depth log backup", "push": "no"},
                          ok | {"name": "NFL dashboard daily update", "project": "old"},
                          ok | {"name": "A reminder", "model": "", "push": ""}], CFG) == []
    assert len(D.check_tasks([ok | {"model": "claude-fable-5-2", "project": "old", "push": "no"}], CFG)) == 3
