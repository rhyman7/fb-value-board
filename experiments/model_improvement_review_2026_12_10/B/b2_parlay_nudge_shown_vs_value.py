"""B2 (read-only): does the model nudge on Parlays prop legs (w = books' number + capped pull toward the model) beat the
books' number it starts from (wv, what value/stake are already scored on)? Graded single legs in
fb-value-board/data/parlays/{nfl,cfb}_log.csv + _results.csv, 2026. One row per leg (first logging; key without book).
Brier(w) - Brier(wv); negative = nudge better. SE clustered by game. Push/void out. Split by leg type."""
import os, json, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude")
def run(lg, since=None):
    L = pd.read_csv(f"{R}/fb-value-board/data/parlays/{lg}_log.csv"); Rz = pd.read_csv(f"{R}/fb-value-board/data/parlays/{lg}_results.csv")
    L = L[L.kind == "leg"].merge(Rz[["key", "result"]], on="key")
    L = L[L.result.isin(["W", "L"])]
    L["lk"] = L.key.str.rsplit("|", n=1).str[0]
    L = L.sort_values("logged_at").drop_duplicates("lk")
    if since: L = L[L.ko >= since]
    leg = L.legs.map(lambda s: json.loads(s)[0])
    L["m"] = leg.map(lambda l: l["m"]); L["g"] = leg.map(lambda l: l["g"])
    L["typ"] = np.where(L.m != "prop", L.m, np.where(L.key.str.contains("anytime"), "prop-td",
                 leg.map(lambda l: "prop-" + ("rung" if ("+ " in l.get("lab", "")) else "main/moved"))))
    y = (L.result == "W").astype(float)
    L["d"] = (L.chance - y) ** 2 - (L.chance_v - y) ** 2
    L["moved"] = (L.chance != L.chance_v)
    L["ret_w"] = 0  # placeholder
    out = []
    for t, x in list(L.groupby("typ")) + [("ALL props", L[L.m == "prop"])]:
        g = x.groupby("g").d.sum(); n = len(x)
        if n < 2 or len(g) < 2: continue
        m = g.sum() / n; se = np.sqrt(len(g) / (len(g) - 1) * ((g - x.groupby("g").size() * m) ** 2).sum()) / n
        out.append((lg, t, n, int(x.moved.sum()), len(g), x.chance.mean(), x.chance_v.mean(), (x.result == "W").mean(), m, se))
    return pd.DataFrame(out, columns=["lg", "type", "legs", "moved", "games", "mean_w", "mean_wv", "hit", "brier_w_minus_wv", "se"])
pd.set_option("display.width", 200)
for lg in ("nfl", "cfb"):
    o = run(lg); o["z"] = o.brier_w_minus_wv / o.se; print(o.round(5).to_string(index=False))
