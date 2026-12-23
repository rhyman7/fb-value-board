"""Read-only drift check (review item N8, Dec 23, 2026): retired rules, paths and names still in use.

    python scripts/drift_check.py --repos /home/claude [--skills DIR] [--tasks tasks.csv]
    python scripts/drift_check.py --rules          the rule list, for reading prompts and Project docs by eye

It reads each repo's rule files (CONVENTIONS, README, DESIGN, WEEKLY_PROMPT, scripts/tasks, workflows) from
origin/main in the clones under --repos, and skill files in --skills, and looks for:
  1. the retired wording in scripts/drift_rules.json, less lines that only record history;
  2. scripts and workflows a task file names that are not in its repo;
  3. Project docs a task file or skill names that sit only in the archive, and a list of the other docs
     named, to compare with the Project's own list (a script can't see the Project);
  4. repos whose CONVENTIONS has no "How changes get made" section;
  5. with --tasks: a task off the standard model, in the old Project, or with push off.
--tasks is a CSV with name,model,project,push: project is "this" or "old", push is "yes" or "no".
It changes nothing, uses no network and always exits 0: what to fix is Ryan's call. How the monthly run
uses it is in scripts/tasks/drift_check.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path

RULES = Path(__file__).with_name("drift_rules.json")
REPOS = ["fb-value-board", "bb-value-board", "nfl", "cfb", "nba", "cbb", "rhyman7.github.io", "prop-ladder",
         "kalshi-data", "pff-data", "edge-model-archive"]
RULE_FILE = re.compile(r"^(CONVENTIONS|README|DESIGN|WEEKLY_PROMPT)\.md$|^scripts/tasks/.*\.md$|^\.github/workflows/.*\.ya?ml$")
TASK_FILE = re.compile(r"scripts/tasks/|WEEKLY_PROMPT|^skill:")
SELF = {"scripts/tasks/drift_check.md"}                       # names the retired wording on purpose
DOC = re.compile(r"(?<![\w/.])claude/[A-Za-z0-9_./-]+\.(?:md|py)\b")
NAMED = re.compile(r"(?<![\w/.-])((?:scripts|experiments|\.github/workflows)/[\w./-]+\.(?:py|ya?ml|sh))\b")


def git(repo: Path, *args) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def wording(name: str, text: str, rules: list[dict]) -> list[dict]:
    """Lines with retired wording. The line and the one before it decide 'only history'."""
    lines, out = text.splitlines(), []
    for r in rules:
        find, allow = re.compile(r["find"], re.I), re.compile(r["allow"], re.I)
        for i, line in enumerate(lines):
            two = line.rstrip() + " " + (lines[i + 1].strip() if i + 1 < len(lines) else "")   # a phrase can wrap
            m = find.search(two)
            if m and m.start() < len(line.rstrip()) and not allow.search(" ".join([lines[i - 1] if i else "", two[:max(len(line), m.end())]])):
                a = max(0, m.start() - 60)
                out.append({"rule": r["id"], "where": f"{name}:{i + 1}", "text": two[a:m.end() + 80].strip(), "now": r["now"]})
    return out


def named_files(name: str, text: str, own: set[str], every: set[str]) -> list[str]:
    """Scripts and workflows a task file names that its repo (or, for a skill, any repo) lacks."""
    have = every if name.startswith("skill:") else own
    return sorted({p for p in NAMED.findall(text) if p not in have and p not in every})


def docs_named(text: str) -> dict[str, bool]:
    """{Project doc named: does a line naming it also say it is archived}."""
    out: dict[str, bool] = {}
    for line in text.splitlines():
        for p in DOC.findall(line):
            out[p] = out.get(p, False) or "archive" in line.lower()
    return out


def check_tasks(rows: list[dict], cfg: dict) -> list[str]:
    out = []
    for t in rows:
        if t["model"] and t["model"] != cfg["task_model"]:
            out.append(f"{t['name']}: runs on {t['model']}, not {cfg['task_model']}")
        if t["project"] == "old" and t["name"] not in cfg["old_project_ok"]:
            out.append(f"{t['name']}: sits under the old Dashboards Project and is not one of the tasks left there")
        if t["push"] == "no" and not re.search(cfg["push_off_ok"], t["name"], re.I):
            out.append(f"{t['name']}: push notifications are off")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", type=Path)
    ap.add_argument("--skills", type=Path)
    ap.add_argument("--tasks", type=Path)
    ap.add_argument("--rules", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(RULES.read_text())
    if a.rules or not a.repos:
        for r in cfg["rules"]:
            print(f"- {r['id']} (since {r['since']}): find /{r['find']}/  now: {r['now']}")
        return
    texts, trees, missing_repo = {}, {}, []
    for repo in REPOS:
        d = a.repos / repo
        if not (d / ".git").exists():
            missing_repo.append(repo)
            continue
        trees[repo] = set(git(d, "ls-tree", "-r", "--name-only", "origin/main").splitlines())
        for f in sorted(trees[repo]):
            if RULE_FILE.match(f) and f not in SELF:
                texts[f"{repo}/{f}"] = (repo, git(d, "show", f"origin/main:{f}"))
    for f in sorted(a.skills.glob("**/*.md")) if a.skills else []:
        texts[f"skill:{f.parent.name if f.name == 'SKILL.md' else f.stem}"] = ("", f.read_text(errors="replace"))
    every = set().union(*trees.values()) if trees else set()
    archived = {p for p in trees.get("edge-model-archive", ()) if p.startswith("claude/")}

    print(f"Read {len(texts)} files in {len(trees)} repos" + (f". NOT READ (no clone): {', '.join(missing_repo)}" if missing_repo else ""))
    print("\n## 1. Retired wording")
    hits = [h for n, (_, t) in texts.items() for h in wording(n, t, cfg["rules"])]
    for h in hits:
        print(f"- [{h['rule']}] {h['where']}: \"{h['text']}\" -> now: {h['now']}")
    print("\n## 2. Files a task names that don't exist")
    gone = [f"{n}: {p}" for n, (r, t) in texts.items() if TASK_FILE.search(n) for p in named_files(n, t, trees.get(r, set()), every)]
    none = "- none"
    print("\n".join(f"- {x}" for x in gone) or none)
    print("\n## 3. Project docs named by a task or skill")
    old, look = [], {}
    for n, (_, t) in texts.items():
        if not TASK_FILE.search(n):
            continue
        for p, says in docs_named(t).items():
            if p in archived and not says:
                old.append(f"{n}: {p} is in the archive repo (fine if the Project kept a copy)")
            elif p not in archived:
                look.setdefault(p, []).append(n)
    print("\n".join(f"- {x}" for x in old) or none)
    print("Compare with the Project's doc list:")
    print("\n".join(f"- {p} ({', '.join(v)})" for p, v in sorted(look.items())) or none)
    print("\n## 4. CONVENTIONS without \"How changes get made\"")
    lacking = [f"{r} (no CONVENTIONS.md)" for r in trees if f"{r}/CONVENTIONS.md" not in texts]
    lacking += [r for r in trees if f"{r}/CONVENTIONS.md" in texts and not re.search(r"^#+ .*How changes get made", texts[f"{r}/CONVENTIONS.md"][1], re.M | re.I)]
    print("\n".join(f"- {r}" for r in lacking) or none)
    if a.tasks:
        rows = list(csv.DictReader(a.tasks.open()))
        print(f"\n## 5. Scheduled tasks ({len(rows)} checked)")
        print("\n".join(f"- {x}" for x in check_tasks(rows, cfg)) or none)


if __name__ == "__main__":
    main()
