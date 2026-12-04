"""Split the model docs into dated sections (Oct-Dec 2026) and print heading + verdict keywords, read-only."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import re, sys
from pathlib import Path
R = Path(REPOS+"")
files = [R/"fb-value-board"/f for f in ["FEATURES.md","CFB_FEATURES.md","PLAYERS.md","CFB_PLAYERS.md","PROPS.md"]] + [R/"bb-value-board/README.md"]
KW = ["not kept","kept","trade-off","applied","Ryan's call","mixed","no edge","nothing kept","provisional","1 standard error","SE","pre-set"]
for f in files:
    lines = f.read_text().splitlines()
    heads = [i for i,l in enumerate(lines) if re.match(r"^#{2,4} ", l)]
    for j,i in enumerate(heads):
        h = lines[i]
        if not re.search(r"(Oct|Nov|Dec)[a-z]* \d+, 2026", h): continue
        end = heads[j+1] if j+1 < len(heads) else len(lines)
        body = " ".join(lines[i+1:end])
        bold = re.findall(r"\*\*([^*]{3,140})\*\*", body)
        v = [b for b in bold if re.search(r"kept|appl|trade|pass|fail|not |no |mixed|Ryan", b, re.I)][:4]
        print(f"{f.name}:{i+1}: {h[:150]}\n     -> {' | '.join(v)[:400]}")
