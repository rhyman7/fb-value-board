"""B1 (read-only): every NFL shadow column and all_off vs live on FINISHED games (week 13 Sun/Mon, Dec 6-8, 2026).
Snapshot: last build before kickoff (scripts/shadow_read.load). Measures, each paired by game, SE clustered by game:
  props: Brier of p_over at every Props line (main + alt) vs over/under result (push/void out); game: |margin miss|,
  |total miss| on proj_*, win Brier on win_adj. Outcomes: nfl/data/weeks/13.json scores; props actual from
  fb-value-board data/props/prop_log.csv + prop_results.csv. Prints column - live (negative = column better, i.e.
  the live piece HURTS). Builds before Dec 7 have no drift control (weather): noted. EARLY: one NFL Sunday."""
def _prop_log(path):
    """The NFL prop log became weekly files under data/props/prop_log/ on Dec 19, 2026 (review item B1).
    Given the old prop_log.csv path, hand pandas the weekly files joined, header once (same rows,
    same order as nflmodel.proplog.read_log). The old file is used if it still exists."""
    import glob as _g, io as _io, os as _os
    path = str(path)
    if _os.path.exists(path):
        return path
    files = sorted(_g.glob(_os.path.join(path[:-len(".csv")], "*.csv")))
    if not files:
        return path
    parts = []
    for i, f in enumerate(files):
        with open(f, newline="") as fh:
            t = fh.read()
        parts.append(t if i == 0 else t.split("\n", 1)[1] if "\n" in t else "")
    return _io.StringIO("".join(parts))

from pathlib import Path
import sys, os, json, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude"); LOG = os.environ.get("SHADOW_LOG", "/home/claude/imprev/work/B/shadow/fb-value-board")
sys.path.insert(0, f"{R}/fb-value-board/scripts"); import shadow_read as S
_cache = {}
_orig = S.read_league
def _rl(log, lg):
    if lg not in _cache: _cache[lg] = _orig(Path(log), lg)
    return _cache[lg]
S.read_league = _rl
LG = sys.argv[1] if len(sys.argv) > 1 else "nfl"
# outcomes
sched = {}
for wk in (13, 14):
    p = f"{R}/nfl/data/weeks/{wk}.json"
    for g in json.load(open(p))["schedule"]["games"]:
        if g.get("homeScore") is not None: sched[g["id"]] = g
pl = pd.read_csv(_prop_log(f"{R}/fb-value-board/data/props/prop_log.csv"), usecols=["row_id", "game_id", "player_id", "stat"], dtype=str)
pr = pd.read_csv(f"{R}/fb-value-board/data/props/prop_results.csv", usecols=["row_id", "actual", "result"])
a = pl.merge(pr, on="row_id"); a = a[a.result != "void"].dropna(subset=["actual"])
act = a.groupby(["game_id", "player_id", "stat"]).actual.agg(lambda s: s.mode().iloc[0]).to_dict()
d = _rl(LOG, LG)
cols = sorted(c for c in d.col.unique() if c not in ("live", "shard") and not c.startswith(("live@", "noop@")))
out = []
for c in cols:
    pr_ = S.load(LOG, LG, c, kind="prop", qty="p_over")
    if len(pr_):
        k = pr_.key.str.split("|", expand=True); pr_["stat"] = k[2]; pr_["line"] = k[3].astype(float); pr_["pid"] = k[1]
        pr_["y"] = [act.get((g, p, s)) for g, p, s in zip(pr_.game, pr_.pid, pr_.stat)]
        pr_ = pr_.dropna(subset=["y", "live", "shadow"]); pr_ = pr_[pr_.y != pr_.line]
        o = (pr_.y > pr_.line).astype(float)
        pr_["dl"] = (pr_.shadow - o) ** 2 - (pr_.live - o) ** 2
        g = pr_.groupby("game").dl.sum(); n = len(pr_); nmov = int((pr_.shadow != pr_.live).sum())
        m = g.sum() / n; se = np.sqrt(len(g) / (len(g) - 1) * ((g - pr_.groupby("game").size() * m) ** 2).sum()) / n if len(g) > 1 else np.nan
        out.append((c, "prop Brier", n, nmov, len(g), m, se))
    gm = S.load(LOG, LG, c, kind="game")
    if len(gm):
        w = gm.pivot_table(index="game", columns="qty", values=["live", "shadow"])
        rows = []
        for gid in w.index:
            s = sched.get(gid)
            if not s: continue
            mg = s["homeScore"] - s["awayScore"]; t = s["homeScore"] + s["awayScore"]; y = 1.0 if mg > 0 else (0.5 if mg == 0 else 0.0)
            L = w.loc[gid, "live"]; X = w.loc[gid, "shadow"]
            rows.append(dict(dm=abs(mg - X.proj_margin) - abs(mg - L.proj_margin), dt=abs(t - X.proj_total) - abs(t - L.proj_total),
                             dw=(X.win_adj - y) ** 2 - (L.win_adj - y) ** 2, mv=float((X.proj_margin != L.proj_margin) or (X.proj_total != L.proj_total))))
        r = pd.DataFrame(rows)
        if len(r):
            for q, lab in (("dm", "margin |miss|"), ("dt", "total |miss|"), ("dw", "win Brier")):
                out.append((c, lab, len(r), int(r.mv.sum()), len(r), r[q].mean(), r[q].std(ddof=1) / np.sqrt(len(r))))
o = pd.DataFrame(out, columns=["col", "measure", "n", "n_moved", "games", "col_minus_live", "se"])
o["z"] = o.col_minus_live / o.se
pd.set_option("display.width", 200)
print(o.round(5).to_string(index=False))
o.to_csv(f"/home/claude/imprev/work/B/b1_{LG}.csv", index=False)
