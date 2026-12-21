"""Reviewer D: fb-value-board NFL prop grading (prop_log flag rows + prop_results) vs nflverse
stats_player_week_2026 (+ snap counts). Usage: python fb_nfl_props_check.py <fb repo> <ext dir>"""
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

import sys, os, collections
import pandas as pd, numpy as np
REPO, EXT = sys.argv[1], sys.argv[2]
log = pd.read_csv(_prop_log(os.path.join(REPO, "data/props/prop_log.csv")), dtype={"player_id": str}, low_memory=False)
res = pd.read_csv(os.path.join(REPO, "data/props/prop_results.csv"))
print("results rows", len(res), "dup row_ids", res.row_id.duplicated().sum())
x = log[log.snapshot == "flag"].merge(res, on="row_id", how="inner")
x = x[x.season == 2026]
nv = pd.read_csv(os.path.join(EXT, "nfl_week_2026.csv"), low_memory=False)
nv["anytime"] = nv[["rushing_tds", "receiving_tds", "special_teams_tds", "fumble_recovery_tds"]].fillna(0).sum(axis=1)
nv["anytime_rr"] = nv[["rushing_tds", "receiving_tds"]].fillna(0).sum(axis=1)
MAP = {"rec_yds": "receiving_yards", "receptions": "receptions", "rush_yds": "rushing_yards", "carries": "carries",
       "pass_yds": "passing_yards", "pass_att": "attempts", "completions": "completions", "pass_td": "passing_tds",
       "ints": "passing_interceptions", "anytime_td": "anytime"}
nv = nv.set_index(["game_id", "player_id"])
sc = pd.read_csv(os.path.join(EXT, "snap_counts_2026.csv"))
snapgames = set(sc.game_id)
c = collections.Counter(); bad = []
for r in x.to_dict("records"):
    key = (r["game_id"], r["player_id"])
    if r["game_id"] not in set(nv.index.get_level_values(0)):
        c["no_ref_game"] += 1; continue
    col = MAP.get(r["stat"])
    if col is None:
        c["stat_unmapped:" + str(r["stat"])] += 1; continue
    if key in nv.index:
        v = float(nv.loc[key, col]) if not isinstance(nv.loc[key, col], pd.Series) else float(nv.loc[key, col].iloc[0])
        ref_present = True
    else:
        v, ref_present = 0.0, False
    if r["result"] == "void":
        c["void_ref_present" if ref_present else "void_ref_absent"] += 1
        if ref_present:
            bad.append(("void_but_stats", r, v))
        continue
    line = float(r["line"])
    exp = "push" if v == line else ("win" if (v > line) == (r["side"] == "over") else "loss")
    if exp == r["result"]:
        c["match"] += 1
    else:
        c["MISMATCH"] += 1; bad.append(("mismatch", r, v))
print(dict(c))
fl = collections.Counter(); usd = collections.defaultdict(float)
for k, r, v in bad:
    fl[(k, r["stat"], int(r["flagged"]))] += 1
for k, v in sorted(fl.items()):
    print(k, v)
seen = set()
for k, r, v in bad:
    t = (k, r["player"], r["game_id"], r["stat"], r["line"], r["side"], r["actual"], v, r["result"], int(r["flagged"]))
    if t[:6] in seen: continue
    seen.add(t[:6]); print(t)
