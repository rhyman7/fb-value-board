"""Part 16b: Prop Ladder re-settlement after stat corrections (fix B7, Dec 3). Counts plays carrying `corrections` /
`rechk` in each log, and for the NBA plays whose logged actual differs from hoopR's box (p16_records.py), shows
whether they were rechecked. Also the 'graded but DNP in hoopR' plays: hoopR minutes and did_not_play."""
import os, json, re, unicodedata
import numpy as np, pandas as pd
REPOS = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7"))
WORK = os.environ.get("REVIEW_WORK", os.path.expanduser("~/review/work"))
P = REPOS + "/prop-ladder/data"; H = WORK + "/C/hoopr"


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s); s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s); return " ".join(s.split())


pb = pd.read_parquet(f"{H}/nba_player_box_2027.parquet")
pb["n"] = pb.athlete_display_name.apply(norm); pb["d"] = pb.game_date.astype(str)
box = pb.drop_duplicates(["n", "d"]).set_index(["n", "d"])
for f in ["plays_log.json", "fixed_plays_log.json", "pin_plays_log.json"]:
    d = pd.DataFrame(json.load(open(f"{P}/{f}")).values())
    has_c = d.corrections.notna() if "corrections" in d else pd.Series(False, index=d.index)
    rk = d.rechk.notna() if "rechk" in d else pd.Series(False, index=d.index)
    print(f"\n{f}: plays {len(d)}; with rechk {int(rk.sum())}; with corrections {int(has_c.sum())}")
    if has_c.any():
        c = d[has_c]
        print("  corrections by sport:", c.sport.value_counts().to_dict())
        ex = c.iloc[0]; print("  example:", ex.player, ex.stat, ex.line, ex.side, ex.result, ex.corrections)
        flips = sum(1 for cc in c.corrections for x in cc if x.get("from") != x.get("to"))
        print("  correction entries that changed the result:", flips)
    n = d[(d.sport == "NBA") & d.status.isin(["graded"])].copy()
    n["d"] = pd.to_datetime(n.start, utc=True).dt.tz_convert("America/New_York").dt.date.astype(str); n["n"] = n.player.apply(norm)
    for who, day in [("javonte green", "2026-11-29"), ("dyson daniels", "2026-12-01")]:
        x = n[(n.n == who) & (n.d == day)]
        if len(x):
            print(f"  {who} {day}: plays {len(x)}, rechk values {x.rechk.dropna().unique()[:5] if 'rechk' in x else None}, corrections {int(x.corrections.notna().sum()) if 'corrections' in x else 0}, actuals {sorted(x.actual.unique())[:6]}")
    j = n.join(box[["minutes", "did_not_play"]], on=["n", "d"], how="inner")
    dnp = j[(j.did_not_play == True) | (j.minutes.fillna(0) == 0)]
    print(f"  graded plays whose player has 0 min / DNP in hoopR: {len(dnp)}; players: {dnp[['player','d']].drop_duplicates().values.tolist()[:8]}; their actuals {sorted(dnp.actual.unique())[:8]}")
