"""Part 16c: (1) Prop Ladder NCAAB plays (three logs) vs hoopR men's college box (name + ET date), as p16_records.py does
for NBA. (2) Size of the wrong-player grading found on Dec 2, 2026 (Scottie Barnes, DNP, graded on Harrison Barnes's line
via the last-name fallback): plays, profit, and ROI of each log with those plays voided instead."""
import os, json, re, unicodedata, math
import numpy as np, pandas as pd
REPOS = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7"))
WORK = os.environ.get("REVIEW_WORK", os.path.expanduser("~/review/work"))
P = REPOS + "/prop-ladder/data"; H = WORK + "/C/hoopr"


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s); s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s); return " ".join(s.split())


pb = pd.read_parquet(f"{H}/mbb_player_box_2027.parquet")
pb["n"] = pb.athlete_display_name.apply(norm); pb["d"] = pb.game_date.astype(str)
pb["threePointersMade"] = pb.three_point_field_goals_made
pb["played"] = (~pb.did_not_play.fillna(False)) & (pb.minutes.fillna(0) > 0)
box = pb.drop_duplicates(["n", "d"]).set_index(["n", "d"])
STAT = {"points": ["points"], "rebounds": ["rebounds"], "assists": ["assists"], "threePointersMade": ["threePointersMade"],
        "points+rebounds+assists": ["points", "rebounds", "assists"], "points+rebounds": ["points", "rebounds"],
        "points+assists": ["points", "assists"], "rebounds+assists": ["rebounds", "assists"]}
for f in ["plays_log.json", "fixed_plays_log.json", "pin_plays_log.json"]:
    d = pd.DataFrame(json.load(open(f"{P}/{f}")).values())
    # (2) Barnes
    b = d[(d.player == "Scottie Barnes") & (d.start.str.startswith("2026-12-03T01")) & (d.status == "graded")]
    g = d[d.status == "graded"]
    roi = g.profit.sum() / (10 * len(g)); roi2 = (g.profit.sum() - b.profit.sum()) / (10 * (len(g) - len(b)))
    print(f"{f}: Scottie Barnes Dec 2 (DNP) graded plays {len(b)}, profit {b.profit.sum():+.2f}; log ROI {roi*100:+.2f}% -> {roi2*100:+.2f}% if voided")
    # (1) NCAAB
    c = d[(d.sport == "NCAAB") & (d.status == "graded")].copy()
    if not len(c): print("   NCAAB graded: none"); continue
    c["d"] = pd.to_datetime(c.start, utc=True).dt.tz_convert("America/New_York").dt.date.astype(str); c["n"] = c.player.apply(norm)
    j = c.join(box[["played"] + sorted({x for v in STAT.values() for x in v})], on=["n", "d"], how="inner")
    j = j[j.played == True]
    j["mine"] = [sum(r[x] for x in STAT[r.stat]) if r.stat in STAT else np.nan for _, r in j.iterrows()]
    res = np.where(j.side == "o", np.sign(j.mine - j.line), np.sign(j.line - j.mine))
    myres = np.where(res > 0, "win", np.where(res < 0, "loss", "push"))
    print(f"   NCAAB graded {len(c)}, matched & played {len(j)}; actual mismatches {(abs(j.mine-j.actual)>1e-9).sum()}; result mismatches {(myres!=j.result).sum()}")
