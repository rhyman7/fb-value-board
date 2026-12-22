"""What the website publishes, and how big it is (review item I25, Dec 22, 2026).

GitHub Pages publishes this repo from its root, less the folders in _config.yml's `exclude`
list. GitHub's guide is 1 GB for a published site. This counts the files in the checkout that
get published and, with --check, fails if they pass LIMIT_MB or if a path the pages need is
excluded. The Smoke test Action runs it on pull requests. The size check is kept
out of pytest on purpose: the board builds run pytest, and the site's size must never stop one.

Usage: python scripts/published_site.py [--check]
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIMIT_MB = 800
# Paths the pages load or link. None may be excluded.
NEEDED = ("index.html", "docs/", "review/", "data/recommended/",
          "favicon.ico", "favicon-192.png", "apple-touch-icon.png")


def excluded(text=None):
    """The folders in _config.yml's exclude list (plain quoted items, one a line)."""
    text = (ROOT / "_config.yml").read_text(encoding="utf-8") if text is None else text
    block = re.search(r"^exclude:[ \t]*\n((?:[ \t]+-.*\n?)+)", text, re.M)
    return re.findall(r'-\s*"([^"]+)"', block.group(1)) if block else []


def is_published(path, exclude):
    """Jekyll skips dot and underscore names, and anything under an excluded folder."""
    if any(part[0] in "._#~" for part in path.split("/")):
        return False
    return not any(path.startswith(e) for e in exclude)


def bad_excludes(exclude):
    """Excluded entries that would hide a path the pages need."""
    return [e for e in exclude for n in NEEDED if n.startswith(e) or e.startswith(n)]


def tracked():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    return [p for p in out.stdout.decode("utf-8").split("\0") if p]


def sizes(paths, exclude):
    """MB published and MB left off."""
    on = off = 0
    for p in paths:
        f = ROOT / p
        if f.is_file():
            if is_published(p, exclude):
                on += f.stat().st_size
            else:
                off += f.stat().st_size
    return on / 1e6, off / 1e6


def main(argv):
    exclude = excluded()
    on, off = sizes(tracked(), exclude)
    print(f"Published site: {on:.0f} MB (limit here {LIMIT_MB}, GitHub's guide 1,000). "
          f"In the repo only: {off:.0f} MB.")
    problems = [f"_config.yml excludes {e}, which the pages need" for e in bad_excludes(exclude)]
    if on > LIMIT_MB:
        problems.append(f"{on:.0f} MB is over {LIMIT_MB}: add the new bulk data folder to _config.yml")
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems and "--check" in argv else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
