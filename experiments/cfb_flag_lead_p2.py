"""Pre-set test P2 (fix G8): do college game-line flags first seen 24-72 h before kickoff close worse
than flags first seen in other windows?

Plan written before any read of the judged window: Project doc
claude/plan-cfb-flag-lead-p2-2026-12-16.md (from claude/model-improvement-review-2026-12-10.md, P2),
with Ryan's two additions of Dec 16, 2026: the lead time is derived (kickoff - flagged_at; no stored
field), and the mismatched-close guard below.

Rows: data/cfb/ledger.csv with its results; counted rows (ledger.counted), price rows flagged
against the consensus line left out (as ledger.summary does), graded W/L/P.
Lead time: hours from flagged_at to kickoff. The window is (24, 72]; "other" is every other lead.
Judged window: college games kicked off from Dec 13, 2026 (the 2026 bowls) through 2027 week 8,
read once after 2027 week 8 (this script refuses before Oct 25, 2027). The 2026 regular season is
the lead: --lead reports it, never judged.
Pieces, judged separately: (1) price tier; (2) model and opener tiers pooled. NFL: reported only.
Measures (window minus other windows, SE clustered by game):
  1. Same-line CLV against Pinnacle's raw no-vig close: close_novig x decimal(odds_net) - 1, rows
     whose closing book is Pinnacle and whose closing line equals the bet line in the bet's sign
     (a home spread compares -close_line), plus moneylines.
  2. Curve CLV (clv). Guard: a row whose closing line is more than 10 points from its bet line, in
     the bet's sign, is listed and left out of this measure as a likely wrong close.
  3. Return per $10 (10 x units).
Candidate: a college flag first seen 24-72 h out shows "wait: re-check under 24 h" and isn't counted
until it is still flagged inside 24 h. Keep: the window is below zero by at least 1 SE on measure 1,
below the other windows by at least 1 SE on measures 1 and 2, and not better on measure 3. Mixed is
a trade-off (waiting, not live). A pass goes to Ryan as a plan and mockup first.

Usage: python experiments/cfb_flag_lead_p2.py [--lead] [--league cfb|nfl]
"""
import argparse, datetime as dt, sys
import numpy as np, pandas as pd

sys.path.insert(0, ".")
from nflmodel import bowls, ledger as LG  # noqa: E402

START = pd.Timestamp("2026-12-13T05:00Z")
READ_FROM = dt.date(2027, 10, 25)

LAST_WEEK_2027 = 8   # the window ends with each league's 2027 week 8 (the plan; end added Dec 17, 2026, U5,
                     # before any window read: the script had a start date and no end)


def in_window(x: pd.DataFrame) -> pd.Series:
    """Rows from START on, through 2027 week 8: every 2026 row (NFL playoffs included) and 2027 rows
    of weeks 1-8. College bowls are never scored (Ryan, Dec 20, 2026; dated addendum in the plan,
    before any window was read); College Football Playoff games stay in."""
    season, week = x["season"].astype(int), x["week"].astype(int)
    return (x["ko"] >= START) & ((season <= 2026) | ((season == 2027) & (week <= LAST_WEEK_2027))) \
        & ~bowls.is_bowl(x["data_id"].astype(str))
LO, HI, GUARD = 24.0, 72.0, 10.0
PATHS = {"cfb": ("data/cfb/ledger.csv", "data/cfb/ledger_results.csv"),
         "nfl": ("data/ledger.csv", "data/ledger_results.csv")}


def load(lg: str) -> pd.DataFrame:
    p, r = PATHS[lg]
    x = pd.read_csv(p).merge(pd.read_csv(r), on="row_id", how="left")
    x["tier"] = x["tier"].fillna("").replace("", "model")
    x = x[LG.counted(x) & ~((x["tier"] == "price") & x["anchor"].astype(str).str.lower().eq("consensus"))]
    x = x.assign(ko=pd.to_datetime(x["kickoff"], utc=True))
    x["lead_h"] = (x["ko"] - pd.to_datetime(x["flagged_at"], utc=True)).dt.total_seconds() / 3600
    x["win"] = (x["lead_h"] > LO) & (x["lead_h"] <= HI)
    return x


def own_close(x: pd.DataFrame) -> pd.Series:
    cl = x["close_line"].astype(float)
    return pd.Series(np.where((x["market"] == "Spread") & (x["side"] == "home"), -cl, cl), index=x.index)


def measures(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    o = g["odds_net"].astype(float)
    dec = np.where(o > 0, 1 + o / 100, 1 + 100 / o.abs())
    oc = own_close(g)
    same = (g["market"] == "Moneyline") | np.isclose(oc, g["line"].astype(float))
    ok = same & g["close_book"].astype(str).str.lower().eq("pinnacle") & g["close_novig"].notna()
    g["m1"] = np.where(ok, g["close_novig"].astype(float) * dec - 1, np.nan)
    far = (g["market"] != "Moneyline") & oc.notna() & ((oc - g["line"].astype(float)).abs() > GUARD)
    g["guarded"] = far
    g["m2"] = np.where(far, np.nan, g["clv"].astype(float))
    g["m3"] = 10 * g["units"].astype(float)
    return g


def diff(x: pd.DataFrame, col: str):
    """window minus other mean of col, and the window's own mean, SEs clustered by game."""
    x = x.dropna(subset=[col]).reset_index(drop=True)
    w = x["win"]
    if w.sum() < 2 or (~w).sum() < 2:
        return (np.nan,) * 4 + (len(x), int(w.sum()))
    y = x[col].astype(float).values
    X = np.c_[np.ones(len(y)), w.astype(float).values]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtX = np.linalg.inv(X.T @ X)
    meat = np.zeros((2, 2))
    for _, idx in x.groupby("game_id").groups.items():
        s = X[idx].T @ e[idx]
        meat += np.outer(s, s)
    k = x["game_id"].nunique()
    V = XtX @ meat @ XtX * k / (k - 1)
    wy = x[w]
    m = wy[col].mean()
    gs = (wy[col] - m).groupby(wy["game_id"]).sum()
    kw = len(gs)
    sw = float(np.sqrt((gs ** 2).sum() * kw / (kw - 1)) / len(wy)) if kw > 1 else np.nan
    return float(b[1]), float(np.sqrt(V[1, 1])), float(m), sw, len(x), int(w.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", action="store_true", help="the seen 2026 regular season only")
    ap.add_argument("--league", default="cfb", choices=["cfb", "nfl"])
    a = ap.parse_args()
    x = load(a.league)
    if a.lead:
        x = x[x["ko"] < START]
        print(f"LEAD (seen, not judged): {a.league} games before Dec 13, 2026")
    else:
        if dt.date.today() < READ_FROM:
            sys.exit("P2's judged window is read once, after 2027 week 8 (plan-cfb-flag-lead-p2-2026-12-16.md).")
        x = x[in_window(x)]
    g = measures(x[x["result"].isin(["W", "L", "P"])])
    print(f"rows in: {len(x)}; graded: {len(g)}; in (24, 72]: {int(g['win'].sum())}; games {g['game_id'].nunique()}"
          + ("" if a.league == "cfb" and not a.lead else "  [reported, not judged]" if a.league == "nfl" else ""))
    for name, part in (("price tier", g[g["tier"] == "price"]),
                       ("model + opener", g[g["tier"].isin(["model", "opener"])])):
        print(f"\n{name}")
        for col, lab, sc, u in (("m1", "1 same-line CLV", 100, "%"), ("m2", "2 curve CLV", 100, "%"),
                                ("m3", "3 return per $10", 1, " $")):
            d, s, m, sw, n, nw = diff(part, col)
            print(f"  {lab}: window {m * sc:+.2f}{u} ± {sw * sc:.2f}; window minus other {d * sc:+.2f}{u} ± {s * sc:.2f}"
                  f" (n={n}, window {nw})")
    gd = g[g["guarded"]]
    print(f"\nGuard (left out of measure 2, close line > {GUARD:g} pts from the bet line): {len(gd)}")
    for _, r in gd.iterrows():
        print(f"  {r.game_id} {r.market} {r.side} line {r.line} close (bet's sign) {own_close(gd.loc[[_]]).iloc[0]} clv {r.clv}")
    print(f"Same-line CLV available: {int(g['m1'].notna().sum())} of {len(g)}")


if __name__ == "__main__":
    main()
