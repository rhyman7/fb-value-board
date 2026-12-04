"""Print the current value of every setting listed in each repo's data/whats_live.json (read-only)."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, re, sys
from pathlib import Path
for repo in ["fb-value-board", "bb-value-board"]:
    ROOT = Path(REPOS+"") / repo
    d = json.loads((ROOT / "data/whats_live.json").read_text())
    print("=====", repo)
    for sec in ("applied", "waiting", "fitted"):          # "fitted" split out of "waiting" Dec 4, 2026 (fix D3)
        for e in d.get(sec, []):
            for s in e["settings"]:
                f = ROOT / s["file"]
                v = None
                if f.is_file():
                    t = f.read_text()
                    if "json" in s:
                        v = json.loads(t)
                        for k in s["json"]:
                            v = v.get(k) if isinstance(v, dict) else None
                    else:
                        m = re.search(s["regex"], t, re.M | re.S)
                        v = re.sub(r"\s+", " ", m.group(1)).strip()[:150] if m else None
                print(f"{sec:8s} {e['id']:28s} {s['label']:40s} = {str(v)[:150]}")
