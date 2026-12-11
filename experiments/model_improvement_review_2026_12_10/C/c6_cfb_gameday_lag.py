"""C6: College conference Game Day availability reports - do they reach the board before kickoff? Read-only.
Needs fb-value-board history (git fetch --filter=blob:none --depth=3000 origin main; git show pulls blobs on demand).
Inputs: data/cfb/availability/2026/conf_log.csv (every report row, with the time our Action first saw it, `seen` UTC);
school->abbr from every committed docs/cfb/availability.json on Saturdays; kickoff (UTC) from data/forecast_log/cfb_2026.csv
by (abbr, kickoff date); board build times = commits touching docs/cfb/data.json.
Per Game Day report: minutes from our first sight to kickoff; whether a board build landed between sight and kickoff;
whether the report changed anything vs the same team's previous report that week (a player newly Out/Doubtful, or
Q/GTD -> Out, or a newly listed Q/GTD)."""
import os, json, subprocess, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude") + "/fb-value-board/"
W = os.environ.get("REVIEW_WORK", "/home/claude/imprev/work") + "/C/"
def git(*a): return subprocess.run(["git", "-C", R, *a], capture_output=True, text=True).stdout
abbr = {}
for h in git("log", "origin/main", "--format=%H", "--", "docs/cfb/availability.json").split()[::6][:80]:
    try: t = json.loads(git("show", f"{h}:docs/cfb/availability.json")).get("teams", {})
    except Exception: continue
    for s, v in t.items(): abbr.setdefault(s, v.get("abbr"))
c = pd.read_csv(R + "data/cfb/availability/2026/conf_log.csv")
c = c[c.exempt != "Exempt"]
c["abbr"] = c.team.map(abbr)
f = pd.read_csv(R + "data/forecast_log/cfb_2026.csv")
f["ko"] = pd.to_datetime(f.kickoff, utc=True); f["d"] = f.ko.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
ko = {}
for r in f.sort_values("at").drop_duplicates("game_id", keep="last").itertuples():  # newest kickoff (TBD times start at midnight ET)
    ko[(r.home, r.d)] = r.ko; ko[(r.away, r.d)] = r.ko
c["ko"] = [ko.get((a, d)) for a, d in zip(c.abbr, c.game_date)]
c["seen"] = pd.to_datetime(c.seen, utc=True)
builds = pd.to_datetime(pd.Series(git("log", "origin/main", "--format=%cI", "--", "docs/cfb/data.json").split()), utc=True).sort_values().values
rep = c.groupby(["conf", "team", "game_date", "report_type", "report_id"]).agg(seen=("seen", "min"), ko=("ko", "first"), abbr=("abbr", "first")).reset_index()
print(f"team names mapped to board abbreviations: {c.abbr.notna().mean():.2f}; reports with a kickoff found: {rep.ko.notna().mean():.2f}")
order = {"Initial": 0, "Update 1": 1, "Update 2": 2, "Game Day": 3}
rows = []
for (team, gd), g in c.groupby(["team", "game_date"]):
    g = g.assign(o=g.report_type.map(order))
    gdr = g[g.report_type == "Game Day"]
    if gdr.empty: continue
    prev = g[g.o < 3]
    prev = prev[prev.o == prev.o.max()] if len(prev) else prev
    pst = dict(zip(prev.player, prev.status)); gst = dict(zip(gdr.player, gdr.status))
    newly_out = [p for p, s in gst.items() if s in ("Out", "Doubtful") and pst.get(p) not in ("Out", "Doubtful")]
    newly_q = [p for p, s in gst.items() if s in ("Questionable", "Game Time Decision") and p not in pst]
    cleared = [p for p, s in pst.items() if s in ("Questionable", "Game Time Decision", "Doubtful") and p not in gst]
    seen = gdr.seen.min(); k = gdr.ko.iloc[0]
    built = bool(k is not None and pd.notna(k) and ((builds > seen.to_datetime64()) & (builds < pd.Timestamp(k).to_datetime64())).any())
    rows.append(dict(team=team, game_date=gd, conf=gdr.conf.iloc[0], seen=seen, ko=k, min_seen_to_ko=(pd.Timestamp(k) - seen).total_seconds() / 60 if k is not None and pd.notna(k) else np.nan,
                     build_after_seen=built, newly_out=len(newly_out), newly_q=len(newly_q), cleared=len(cleared), names_out="; ".join(newly_out)))
d = pd.DataFrame(rows)
d.to_csv(W + "c6_gameday.csv", index=False)
k = d[d.min_seen_to_ko.notna()]
print(f"Game Day reports (team-games): {len(d)}; with kickoff: {len(k)}; dates {d.game_date.min()} to {d.game_date.max()}")
print(f"  first seen AFTER kickoff: {(k.min_seen_to_ko<0).sum()} ({(k.min_seen_to_ko<0).mean():.2f}); seen 0-30 min before: {((k.min_seen_to_ko>=0)&(k.min_seen_to_ko<30)).sum()}; "
      f"median minutes seen->kickoff {k.min_seen_to_ko.median():.0f}")
print(f"  a board build between first sight and kickoff: {k.build_after_seen.sum()} of {len(k)} ({k.build_after_seen.mean():.2f})")
ch = k[(k.newly_out > 0) | (k.newly_q > 0) | (k.cleared > 0)]
print(f"  Game Day reports that changed something vs the team's previous report: {len(ch)} ({len(ch)/len(k):.2f}); with a newly Out/Doubtful player: {(k.newly_out>0).sum()}")
print(f"  ...of those with a newly Out/Doubtful player, reached a board build before kickoff: {k[k.newly_out>0].build_after_seen.sum()} of {(k.newly_out>0).sum()}")
print(k.groupby(k.seen.dt.tz_convert('America/New_York').dt.strftime('%m-%d')).agg(n=("team", "size"), after_ko=("min_seen_to_ko", lambda s: (s < 0).sum()),
      built=("build_after_seen", "sum"), newly_out=("newly_out", lambda s: (s > 0).sum())).to_string())
