"""Part 14: every committed version of docs/feed/nba.json and cbb.json (git history of rhyman7/bb-value-board,
blobless clone at $REVIEW_WORK/C-basketball/bbv-hist, blobs dumped to ../feeds by
`git show <sha>:docs/feed/<league>.json`). Per build: injury source, injury list size, games, games with a
market line, games with any player prop line, and odd values (missing model numbers, |model - line| big)."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, glob, os, subprocess
import pandas as pd

F = WORK+"/C-basketball/feeds"
G = WORK+"/C-basketball/bbv-hist"
when = {}
for line in subprocess.run(["git", "-C", G, "log", "--format=%H %aI %s"], capture_output=True, text=True).stdout.splitlines():
    h, t, *s = line.split(" ")
    when[h] = (t, " ".join(s))
rows = []
for f in glob.glob(f"{F}/*.json"):
    lg, h = os.path.basename(f)[:-5].split("_")
    try:
        d = json.load(open(f))
    except Exception as e:
        rows.append(dict(lg=lg, t=when[h][0], err=repr(e))); continue
    gs = d.get("games", [])
    inj = d.get("injuryReport")
    n_inj = sum(len((g.get("missing") or {}).get("home_names") or []) + len((g.get("missing") or {}).get("away_names") or []) for g in gs)
    props = 0
    for g in gs:
        pl = g.get("players") or {}
        if any((p.get("props") or {}) for side in ("home", "away") for p in (pl.get(side) or [])):
            props += 1
    big = sum(1 for g in gs if g.get("mkt_spread") is not None and g.get("margin") is not None and abs(g["margin"] - g["mkt_spread"]) >= 8)
    nomodel = sum(1 for g in gs if g.get("margin") is None)
    rows.append(dict(lg=lg, t=when[h][0][:16], msg=when[h][1][:30], gen=str(d.get("generatedAt"))[:16], src=d.get("injurySource"), inj_ok=inj,
                     n_inj=n_inj, games=len(gs), lines=sum(1 for g in gs if g.get("mkt_spread") is not None),
                     props=props, gap8=big, no_model=nomodel))
df = pd.DataFrame(rows).sort_values(["lg", "t"])
pd.set_option("display.width", 250)
print(df.to_string(index=False))
n = df[df.lg == "nba"]
print("\nNBA builds:", len(n), "injury source counts:", n.src.value_counts(dropna=False).to_dict(),
      "builds with 0 injuries listed:", int((n.n_inj == 0).sum()))
