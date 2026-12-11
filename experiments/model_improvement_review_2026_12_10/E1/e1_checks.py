"""E1 read-only checks (Dec 10, 2026). python -I e1_checks.py
1) CFB underdog implied team score vs actual (Arscott 2023 censoring idea), closing spread+total, 2015-2025.
2) CFB rivalry underdogs (Cox 2026) out of sample, 2015-2025, crude rivalry proxy:
   pair met in >= 8 regular seasons and home stadiums < 250 miles apart; P5 = 2024 SEC/ACC/Big 12/Big Ten/Pac-12 + Notre Dame.
"""
import glob
import numpy as np
import pandas as pd

R = "/home/claude/fb-value-board/data/cfb/cache/"
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R + "games_*.csv"))])
d = d.dropna(subset=["spread_line", "total_line", "home_score", "away_score"])
d = d[d.season <= 2025]
s = d.spread_line.abs()
fh = d.spread_line > 0
d = d.assign(s=s, dog_imp=(d.total_line - s) / 2,
             dog=np.where(fh, d.away_score, d.home_score))
d["err"] = d.dog - d.dog_imp
print("1) seasons", d.season.min(), d.season.max(), "games", len(d))
for b, x in d.groupby(pd.cut(d.s, [-0.1, 7, 14, 21, 28, 35, 70]), observed=True):
    ov, un = (x.dog > x.dog_imp).mean(), (x.dog < x.dog_imp).mean()
    print(f"  spread {b}: n {len(x)}  implied dog {x.dog_imp.mean():.1f}  mean err {x.err.mean():+.2f} ± {x.err.std()/np.sqrt(len(x)):.2f}"
          f"  dog over share {ov/(ov+un):.3f} ± {np.sqrt(.25/len(x)):.3f}")

t = pd.read_csv(R + "teams_2024.csv").set_index("team_id")
P5 = {"SEC", "ACC", "Big 12", "Big Ten", "Pac-12"}
x = d[(d.postseason != True) & d.home_id.isin(t.index) & d.away_id.isin(t.index)].copy()  # noqa: E712
x["pair"] = [tuple(sorted(p)) for p in zip(x.home_id, x.away_id)]
x["meets"] = x.pair.map(x.groupby("pair").season.nunique())
def miles(a, b):
    la1, lo1, la2, lo2 = map(np.radians, [t.lat[a], t.lon[a], t.lat[b], t.lon[b]])
    return 3959 * 2 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
x["riv"] = (x.meets >= 8) & np.array([miles(a, b) < 250 for a, b in zip(x.home_id, x.away_id)])
p5 = lambda i: (t.conference.get(i) in P5) or t.school.get(i) == "Notre Dame"
x["np5"] = [(not p5(a)) and (not p5(b)) for a, b in zip(x.home_id, x.away_id)]
m = np.where(x.spread_line > 0, x.home_score - x.away_score, x.away_score - x.home_score) - x.spread_line.abs()
x["fc"] = np.where(m > 0, 1.0, np.where(m < 0, 0.0, np.nan))
x = x.dropna(subset=["fc"])
x = x[x.spread_line != 0]
print("2) favourite cover rate")
for lab, sub in [("all", x), ("proxy rivalry", x[x.riv]), ("non-rivalry", x[~x.riv]),
                 ("NP5-NP5 proxy rivalry", x[x.riv & x.np5]), ("NP5-NP5 non-rivalry", x[~x.riv & x.np5])]:
    print(f"  {lab}: n {len(sub)}  {sub.fc.mean():.3f} ± {np.sqrt(.25/len(sub)):.3f}")
