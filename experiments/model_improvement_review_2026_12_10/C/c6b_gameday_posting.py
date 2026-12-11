"""C6b: for C6's Game Day reports, the conferences' own posting lead (game time minus posted time, same local clock)
and our lag from posting to first sight (posted UTC = kickoff UTC - posting lead). Reads C6's output csv."""
import os, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude") + "/fb-value-board/"
W = os.environ.get("REVIEW_WORK", "/home/claude/imprev/work") + "/C/"
c = pd.read_csv(R + "data/cfb/availability/2026/conf_log.csv")
g = c[c.report_type == "Game Day"].groupby(["team", "game_date"]).agg(posted=("posted_time", "first"), gt=("game_time", "first"), pdate=("publish_date", "first")).reset_index()
g["lead_min"] = (pd.to_datetime(g["game_date"] + " " + g["gt"]) - pd.to_datetime(g["pdate"] + " " + g["posted"])).dt.total_seconds() / 60
d = pd.read_csv(W + "c6_gameday.csv").merge(g, on=["team", "game_date"])
d["seen"] = pd.to_datetime(d["seen"]); d["ko"] = pd.to_datetime(d["ko"])
d = d[d.ko.notna()]
d["posted_utc"] = d.ko - pd.to_timedelta(d.lead_min, unit="m"); d["lag"] = (d.seen - d.posted_utc).dt.total_seconds() / 60
print("conference posting lead before kickoff (min):", d.lead_min.describe().round(0).to_dict())
print("our lag posting -> first sight (min):", d.lag.describe().round(0).to_dict())
a = d[d.min_seen_to_ko < 0]
print(f"seen after kickoff: {len(a)}; of them posted >= 60 min before kickoff: {(a.lead_min>=60).sum()}; median lag {a.lag.median():.0f} min")
print("median lag by day:", d.groupby(d.seen.dt.strftime("%m-%d")).lag.median().round(0).to_dict())
print("share seen after kickoff, Nov 14 on:", round((d[d.seen >= "2026-11-14"].min_seen_to_ko < 0).mean(), 2), "n", (d.seen >= "2026-11-14").sum())
