"""B3 (read-only): NFL Parlays single prop legs logged as value >= 0 (scored on wv, the books' over chance moved by the
over-lean shade). Which side, which stat, and how they did (flat 1-unit ROI at the logged price, clustered by game).
A leg is 'shade-made' if its stat/pos is shaded (receptions, rec_yds, RB rush_yds: over -2.66 pts; QB pass_yds +1.23)."""
import json, numpy as np, pandas as pd
R = "/home/claude/fb-value-board/data/parlays"
L = pd.read_csv(f"{R}/nfl_log.csv"); Z = pd.read_csv(f"{R}/nfl_results.csv")
L = L[(L.kind == "leg") & L.key.str.contains("|prop|", regex=False)].merge(Z[["key", "result", "units"]], on="key")
L = L[L.result.isin(["W", "L", "P"])]
k = L.key.str.split("|"); L["st"] = k.str[4]; L["side"] = k.str[5]; L["g"] = k.str[1]
L["lk"] = L.key.str.rsplit("|", n=1).str[0]; L = L.sort_values("logged_at").drop_duplicates("lk")
def roi(x):
    g = x.groupby("g").units.sum(); n = len(x); m = g.sum() / n
    se = np.sqrt(len(g) / (len(g) - 1) * ((g - x.groupby("g").size() * m) ** 2).sum()) / n if len(g) > 1 else np.nan
    return pd.Series(dict(n=n, games=len(g), roi=m, se=se, mean_value=x.value.mean()))
pd.set_option("display.width", 200)
print(L.groupby(["st", "side"]).apply(roi).round(3).to_string())
print("ALL", roi(L).round(4).to_dict())
sh = L.st.isin(["receptions", "rec_yds", "rush_yds"])
print("shaded stats, under:", roi(L[sh & (L.side == "under")]).round(4).to_dict())
print("shaded stats, over:", roi(L[sh & (L.side == "over")]).round(4).to_dict())
print("weeks:", L.week.min(), L.week.max())
# --- without the shade: would the leg still have value >= 0? (value is scored on wv = shaded no-vig; unders on shaded
# stats got +2.66 pts, QB pass-yds overs +1.23). value_plain = (wv - shade_to_side) * decimal - 1.
dec = np.where(L.price > 0, 1 + L.price / 100, 1 + 100 / L.price.abs())
sh_side = np.where(L.st.isin(["receptions", "rec_yds", "rush_yds", "carries"]), np.where(L.side == "under", 0.0266, -0.0266),
          np.where(L.st == "pass_yds", np.where(L.side == "over", 0.0123, -0.0123), 0.0))
L["value_plain"] = (L.chance_v - sh_side) * dec - 1
print("legs logged:", len(L), "| still value >= 0 without the shade:", int((L.value_plain >= 0).sum()),
      "| made by the shade:", int(((L.value_plain < 0) & (L.value >= 0)).sum()))
m = (L.value_plain < 0)
print("shade-made legs:", roi(L[m]).round(4).to_dict()); print("legs with value without it:", roi(L[~m]).round(4).to_dict())
