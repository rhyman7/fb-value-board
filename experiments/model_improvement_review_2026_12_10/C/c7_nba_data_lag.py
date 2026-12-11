"""C7: How current are the NBA board's game inputs at build time? Read-only; needs bb-value-board history
(git fetch --filter=blob:none --depth=3000 origin main). For each committed docs/feed/nba.json: generatedAt and
marketRatingsGames (games the market ratings were fit on), vs the count of NBA games on Past nights
(docs/archive/nba/<date>.json) dated before the build's ET date. A shortfall = games already played that the build
did not have (hoopR/ESPN lag)."""
import os, json, subprocess, glob, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude") + "/bb-value-board"
def git(*a): return subprocess.run(["git", "-C", R, *a], capture_output=True, text=True).stdout
arch = {}
for f in sorted(glob.glob(R + "/docs/archive/nba/*.json")):
    d = json.load(open(f)); g = d.get("games", d if isinstance(d, list) else [])
    arch[os.path.basename(f)[:10]] = len(g)
rows = []
for line in git("log", "origin/main", "--format=%H %cI", "--", "docs/feed/nba.json").splitlines():
    h, t = line.split()
    try: d = json.loads(git("show", f"{h}:docs/feed/nba.json"))
    except Exception: continue
    gen = pd.Timestamp(d.get("generatedAt") or t).tz_convert("America/New_York")
    rows.append(dict(gen=gen, day=gen.strftime("%Y-%m-%d"), hour=gen.hour, mr_games=d.get("marketRatingsGames")))
x = pd.DataFrame(rows).sort_values("gen")
x["archived_before_day"] = [sum(v for k, v in arch.items() if k < dday) for dday in x.day]
x["games_last_night"] = [arch.get((pd.Timestamp(dday) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), 0) for dday in x.day]
first = x.groupby("day").head(1)
print("archive nights:", min(arch), "to", max(arch), "games", sum(arch.values()))
print(x[["gen", "mr_games", "archived_before_day", "games_last_night"]].to_string(index=False))
