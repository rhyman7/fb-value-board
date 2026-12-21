"""Reviewer D: fb-value-board prop_log rows whose `week` != the game_id's week (Mon/Tue runs for next week's
games). proplog.grade looks up game-day availability by (season, week, team, player_id), so a wrong week can
turn 'active, no stats' into 'did not play' (void). Checks voids against nflverse snap counts.
Usage: python fb_week_label_voids.py <fb repo> <ext dir>"""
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

import sys, os
import pandas as pd
REPO, EXT = sys.argv[1], sys.argv[2]
log = pd.read_csv(_prop_log(os.path.join(REPO, "data/props/prop_log.csv")), dtype={"player_id": str}, low_memory=False)
res = pd.read_csv(os.path.join(REPO, "data/props/prop_results.csv"))
x = log[log.snapshot == "flag"].merge(res, on="row_id")
x["gw"] = x.game_id.str.split("_").str[1].astype(int)
x["wrongwk"] = x.gw != x.week
sn = pd.read_csv(os.path.join(REPO, "data/cache/snaps_2026.csv"), dtype={"player_id": str})
snapped = set(zip(sn.game_id, sn.player_id))
covered = set(sn.game_id)
av = pd.read_csv(os.path.join(REPO, "data/cache/player_avail_2026.csv"), dtype={"player_id": str})
act = av[av.active == 1]
actset = set(zip(act.season, act.week, act.team, act.player_id))
x["snapped"] = [(g, p) in snapped for g, p in zip(x.game_id, x.player_id)]
x["active_rightwk"] = [(s, w, t, p) in actset for s, w, t, p in zip(x.season, x.gw, x.team, x.player_id)]
x["active_logwk"] = [(s, w, t, p) in actset for s, w, t, p in zip(x.season, x.week, x.team, x.player_id)]
for wrong in (False, True):
    s = x[x.wrongwk == wrong]
    v = s[s.result == "void"]
    print(f"wrong week={wrong}: graded rows {len(s)}, voids {len(v)} ({len(v)/max(len(s),1):.1%}), "
          f"voids where player took a snap {int(v.snapped.sum())}, voids active (right wk) {int(v.active_rightwk.sum())}")
v = x[(x.result == "void") & x.snapped]
print("voided but snapped, by wrong-week:", v.groupby("wrongwk").size().to_dict())
print(v[["player", "game_id", "week", "stat", "line", "side", "wrongwk"]].drop_duplicates(["player", "game_id"]).head(20).to_string())
# what would they have been: stat 0 (no box line) -> over loses, under wins
