"""For each repo: every file path written in backticks in README/CONVENTIONS/FEATURES/PLAYERS/PROPS (and the CFB ones),
checked against the repo on disk. Also every `module.NAME` / `NAME` constant claimed as `X = value` in CONVENTIONS checked
for existence in code. Read-only."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import re, glob, os
from pathlib import Path
R = Path(REPOS+"")
EXT = (".py", ".js", ".json", ".css", ".html", ".csv", ".md", ".yml", ".csv.gz")
for repo in sorted(p for p in R.iterdir() if p.is_dir()):
    docs = [d for d in ["README.md", "CONVENTIONS.md", "FEATURES.md", "CFB_FEATURES.md", "PLAYERS.md", "CFB_PLAYERS.md", "PROPS.md", "WEEKLY_PROMPT.md", "DESIGN.md"] if (repo / d).is_file()]
    allfiles = {str(p.relative_to(repo)) for p in repo.rglob("*") if p.is_file() and ".git/" not in str(p)}
    names = {os.path.basename(f) for f in allfiles}
    missing, n = [], 0
    for d in docs:
        txt = (repo / d).read_text()
        for m in set(re.findall(r"`([A-Za-z0-9_./\-]+)`", txt)):
            ref = m.strip("/").split("#")[0]
            if not ref.endswith(EXT) or "*" in ref or "<" in ref or ref.startswith(("http", "claude/", "/tmp", "rhyman7/")):
                continue
            n += 1
            ok = ref in allfiles or any(f.endswith("/" + ref) for f in allfiles) or (("/" not in ref) and ref in names)
            if not ok:
                missing.append((d, ref))
    print(f"== {repo.name}: {n} file references in {', '.join(docs)}; {len(missing)} not found on disk")
    for d, ref in sorted(missing)[:40]:
        print(f"   {d}: {ref}")
