"""(a) Week 13 (Dec 2-7): projection behind each logged prop snapshot (open/flag/refresh/close) vs the
board's projection (docs/data.json from git) (i) at the commit just before the snapshot and (ii) the last
board before kickoff. Main lines, over rows, 4 stats. Read-only (git show)."""
import os, json, subprocess, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7")); B = R + "/fb-value-board"
log = subprocess.run(["git", "-C", B, "log", "--since=2026-11-30", "--format=%H %ct", "--", "docs/data.json"], capture_output=True, text=True).stdout.split("\n")
commits = sorted([(int(l.split()[1]), l.split()[0]) for l in log if l.strip()])
boards = {}
def board(h):
    if h not in boards:
        d = json.loads(subprocess.run(["git", "-C", B, "show", f"{h}:docs/data.json"], capture_output=True, text=True).stdout)
        P = d["players"]["players"]; boards[h] = {(p["game"], p["id"], st): (p.get("proj") or {}).get(st) for p in P for st in ("pass_yds", "rush_yds", "rec_yds", "receptions")}
    return boards[h]
def before(ts):
    c = [h for t, h in commits if t <= ts]; return c[-1] if c else None
sm = {"player_pass_yds": "pass_yds", "player_rush_yds": "rush_yds", "player_reception_yds": "rec_yds", "player_receptions": "receptions"}
pl = pd.read_csv(B + "/data/props/prop_log.csv", low_memory=False, dtype={"player_id": str})
w = pl[(pl.week == 13) & (pl.side == "over") & pl.market.isin(sm)].copy(); w["stat"] = w.market.map(sm)
w["ts"] = ((pd.to_datetime(w.time) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).astype(int)
w["ko"] = pd.to_datetime(w.commence, utc=True, errors="coerce")
ko = w.dropna(subset=["ko"]).groupby("game_id").ko.first()
w["ko"] = w.game_id.map(ko)
w = w.drop_duplicates(["game_id", "player_id", "stat", "snapshot", "time"])
out = []
for r in w.itertuples():
    h1 = before(r.ts); h2 = before(int(r.ko.timestamp()) - 60) if pd.notna(r.ko) else None
    b1 = board(h1).get((r.game_id, r.player_id, r.stat)) if h1 else None
    b2 = board(h2).get((r.game_id, r.player_id, r.stat)) if h2 else None
    out.append(dict(game=r.game_id, snap=r.snapshot, time=r.time, stat=r.stat, line=r.line, proj=r.proj, b_at=b1, b_last=b2))
o = pd.DataFrame(out)
o["d_at"] = (o.proj - o.b_at).abs(); o["d_last"] = (o.proj - o.b_last).abs()
o["flip_last"] = np.sign(o.proj - o.line) != np.sign(o.b_last - o.line)
print("week 13 board commits used:", len(boards))
print(o.groupby("snap").agg(n=("proj", "size"), first=("time", "min"), last=("time", "max"), games=("game", "nunique"),
      abs_vs_board_at_time=("d_at", "mean"), abs_vs_last_pregame_board=("d_last", "mean"), side_flip_vs_last=("flip_last", "mean")).round(3).to_string())
f = o[o.snap == "flag"]
print("\nflag (the priced snapshot shown on the Props section) vs last pregame board, by stat:")
print(f.groupby("stat").agg(n=("proj", "size"), mean_abs=("d_last", "mean"), max_abs=("d_last", "max"), flips=("flip_last", "mean")).round(3).to_string())
# Thursday Dec 3 view: what did the Props section have for Sunday games on Thu Dec 3 18:04 UTC board? latest open before then
thu = pd.Timestamp("2026-12-03 18:04")
op = w[(w.snapshot == "open") & (pd.to_datetime(w.time) < thu)]
print("\nOn Thu Dec 3 18:04 UTC: latest priced snapshot per Sunday/Monday game:", op.groupby("game_id").time.max().value_counts().to_dict())
print("refresh rows (all markets) by day:", pl[pl.snapshot == "refresh"].assign(day=lambda x: x.time.str[:10]).groupby("day").agg(rows=("row_id", "size"), games=("game_id", "nunique")).to_dict("index"))
