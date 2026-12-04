"""Part 16: records and grading spot-checks.
1) bb-value-board archive finals and su/ats/ou flags vs hoopR team scores (NBA + college).
2) bb-value-board docs/nba/prop_picks.json record vs my regrade (p10).
3) Prop Ladder NBA plays (9-book, Fixed, Pinnacle logs): logged `actual`/`result`/`profit` vs hoopR box.
"""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, glob, math, re, unicodedata
import numpy as np, pandas as pd

R = REPOS+"/bb-value-board"; P = REPOS+"/prop-ladder/data"
H = WORK+"/C-basketball/hoopr"

# ---- 1) archive finals
for lg, f in [("nba", "nba_team_box_2027.parquet"), ("cbb", "mbb_team_box_2027.parquet")]:
    tb = pd.read_parquet(f"{H}/{f}")
    sc = tb.pivot_table(index="game_id", columns="team_home_away", values="team_score", aggfunc="first").rename(columns={"home": "hs", "away": "as_"})
    rows = []
    for fn in glob.glob(f"{R}/docs/archive/{lg}/2026-*.json"):
        for g in json.load(open(fn))["games"].values():
            if g.get("final"):
                rows.append(g)
    a = pd.DataFrame(rows); a["gid"] = a.id.astype(int)
    a = a.join(sc, on="gid")
    a["fh"] = a.final.apply(lambda x: x["home"]); a["fa"] = a.final.apply(lambda x: x["away"])
    m = a.dropna(subset=["hs"])
    bad = m[(m.fh != m.hs) | (m.fa != m.as_)]
    # recompute flags
    act = m.fh - m.fa
    su = np.where(np.sign(m.margin) == np.sign(act), "W", "L")
    s = np.sign(m.margin - m.mkt_spread); r = np.sign(act - m.mkt_spread) * s
    ats = np.where(r > 0, "W", np.where(r < 0, "L", "P"))
    st = np.sign(m.total - m.mkt_total); rt = np.sign(m.fh + m.fa - m.mkt_total) * st
    ou = np.where(rt > 0, "W", np.where(rt < 0, "L", "P"))
    has = m.mkt_spread.notna()
    print(f"{lg}: archived graded {len(a)}, matched to hoopR {len(m)}, score mismatches {len(bad)}; "
          f"su flag mismatches {(su != m.su).sum()}; ats mismatches {((ats != m.ats) & has).sum()} of {has.sum()}; "
          f"ou mismatches {((ou != m.ou) & m.mkt_total.notna()).sum()}")
    if len(bad):
        print(bad[["id", "date", "away", "home", "fa", "fh", "as_", "hs"]].head(10).to_string())
    zero = m[(m.margin - m.mkt_spread) == 0]
    print(f"   games where model == line (no side): {len(zero)}, flagged as {zero.ats.value_counts().to_dict()}")

# ---- 2) prop picks record in the published json
pj = json.load(open(f"{R}/docs/nba/prop_picks.json"))
print("\nprop_picks.json record:", json.dumps(pj.get("record", {}))[:800])

# ---- 3) Prop Ladder NBA grading vs hoopR
pb = pd.read_parquet(f"{H}/nba_player_box_2027.parquet")


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return " ".join(s.split())


pb["n"] = pb.athlete_display_name.apply(norm)
pb["d"] = pd.to_datetime(pb.game_date_time).dt.tz_convert("America/New_York").dt.date.astype(str) if "game_date_time" in pb else pb.game_date.astype(str)
pb["threePointersMade"] = pb.three_point_field_goals_made
pb["played"] = (~pb.did_not_play.fillna(False)) & (pb.minutes.fillna(0) > 0)
box = pb.drop_duplicates(["n", "d"]).set_index(["n", "d"])
STAT = {"points": ["points"], "rebounds": ["rebounds"], "assists": ["assists"], "threePointersMade": ["threePointersMade"],
        "steals": ["steals"], "blocks": ["blocks"], "points+rebounds+assists": ["points", "rebounds", "assists"],
        "points+rebounds": ["points", "rebounds"], "points+assists": ["points", "assists"], "rebounds+assists": ["rebounds", "assists"]}


def imp_dec(a):
    a = float(a); return 1 + (a / 100 if a > 0 else 100 / -a)


for f in ["plays_log.json", "fixed_plays_log.json", "pin_plays_log.json"]:
    d = pd.DataFrame(json.load(open(f"{P}/{f}")).values())
    d = d[(d.sport == "NBA") & d.status.isin(["graded", "void"])].copy()
    d["d"] = pd.to_datetime(d.start, utc=True).dt.tz_convert("America/New_York").dt.date.astype(str)
    d["n"] = d.player.apply(norm)
    d = d[d.d <= pb.d.max()]
    j = d.join(box[["played"] + sorted({c for v in STAT.values() for c in v})], on=["n", "d"], how="left")
    found = j.played.notna()
    j = j[found].copy()
    j["mine"] = [sum(r[c] for c in STAT[r.stat]) if r.stat in STAT else np.nan for _, r in j.iterrows()]
    gr = j[j.status == "graded"]
    played = gr[gr.played == True]
    mism_actual = played[(played.mine - played.actual).abs() > 1e-9]
    res = np.where(played.side == "o", np.sign(played.mine - played.line), np.sign(played.line - played.mine))
    myres = np.where(res > 0, "win", np.where(res < 0, "loss", "push"))
    mism_res = played[myres != played.result]
    myprof = np.where(myres == "win", 10 * (played.first_odds.apply(imp_dec) - 1), np.where(myres == "loss", -10, 0))
    print(f"\n{f} NBA: graded+void through {pb.d.max()}: {len(d)}; matched to hoopR {found.sum()} ({found.mean()*100:.1f}%); "
          f"graded but player DNP in hoopR {(gr.played==False).sum()}; void but player played {((j.status=='void') & (j.played==True)).sum()}; "
          f"actual mismatches {len(mism_actual)}; result mismatches {len(mism_res)}; profit diff total {(played.profit - myprof).abs().sum():.2f}")
    if len(mism_actual):
        print(mism_actual[["player", "d", "stat", "line", "side", "actual", "mine"]].head(8).to_string())
    vp = j[(j.status == "void") & (j.played == True)]
    if len(vp):
        print("  void but played, by book:", vp.book.value_counts().to_dict(), vp[["player", "d", "stat"]].drop_duplicates().head(5).to_string())
