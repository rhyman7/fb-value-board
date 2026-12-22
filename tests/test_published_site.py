"""The website leaves off the bulk data folders and keeps what the pages need (item I25)."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import published_site as ps  # noqa: E402


def test_config_excludes_bulk_data_and_nothing_the_pages_need():
    exclude = ps.excluded()
    assert "data/market/" in exclude and "data/props/" in exclude
    assert all(e.startswith("data/") and e.endswith("/") for e in exclude)
    assert ps.bad_excludes(exclude) == []


def test_every_repo_file_the_pages_link_is_published():
    exclude = ps.excluded()
    pages = ["index.html", "review/index.html", "site/template.html", "site/cfb-template.html",
             "site/parlays.html", "docs/recommended/index.html", "docs/whats-live/index.html"]
    for page in pages:
        text = (ROOT / page).read_text(encoding="utf-8")
        for ref in re.findall(r"[\"'`(](?:\.\./)+(data/[\w./-]+)", text):
            assert ps.is_published(ref, exclude), f"{page} uses {ref}, which isn't published"


def test_a_needed_path_or_its_parent_on_the_list_is_caught():
    assert ps.bad_excludes(["data/recommended/"]) and ps.bad_excludes(["data/"])
    assert ps.bad_excludes(["docs/cfb/"])
    assert not ps.bad_excludes(["data/market/"])


def test_is_published():
    ex = ["data/market/"]
    assert ps.is_published("data/recommended/nfl_picks.csv", ex)
    assert ps.is_published("data/market_note.md", ex)
    assert not ps.is_published("data/market/history/a.csv", ex)
    assert not ps.is_published(".github/workflows/smoke.yml", ex)
