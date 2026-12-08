"""Classify every live provisional row in data/whats_live.json (both repos) by how it went live, from its basis text."""
import json, re, os, collections
REPOS = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7"))
c = collections.Counter()
for r in ["fb-value-board", "bb-value-board"]:
    d = json.load(open(f"{REPOS}/{r}/data/whats_live.json"))
    for e in d["applied"]:
        b = e.get("basis", "")
        if e.get("kept") == "fix": cls = "fix (relabelled)"
        elif re.search(r"call|trade-off|choice|not kept", b, re.I): cls = "Ryan's call / trade-off"
        elif "Kept Nov 4-10" in b: cls = "old any-improvement rule (Nov 4-10)"
        elif b.startswith("Kept under the rule"): cls = "passed current keep rule"
        else: cls = "other: " + b[:60]
        c[cls] += 1; print(f"{r[:2]} {e['id']:32s} {e['since']} | {cls}")
print(dict(c))
