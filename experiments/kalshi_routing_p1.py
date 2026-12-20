"""Pre-set test P1 (fix G6): do model-tier and opener-tier bets the board routes to Kalshi close
worse than the same tiers at DraftKings/FanDuel?

Plan written before any read of the judged window: Project doc
claude/plan-kalshi-routing-p1-2026-12-16.md (from claude/model-improvement-review-2026-12-10.md, P1).

Rows: the live NFL and college ledgers (data/ledger.csv, data/cfb/ledger.csv with their results),
counted rows only (ledger.counted: not logged at the consensus line), anchor == pinnacle,
tier in {model, opener}, book in {draftkings, fanduel, kalshi}, graded W/L/P.

Judged window: games kicked off from Dec 11, 2026 (05:00 UTC, midnight ET) through the end of the
2026 NFL regular season and the college bowls. If fewer than 60 Kalshi rows are graded by the
Jan 11, 2027 read, it isn't read then: the window runs on through 2027 week 8 (NFL and college),
cumulative from Dec 11, 2026, and is read once after that. Everything graded through Dec 10 (the
lead) is reported only with --lead, never judged.

Measures (Kalshi rows minus DK/FD rows, model and opener pooled; SE of the difference clustered by
game, as in the review's a6_book_gap.py; each league also reported alone, not judged):
  1. Same-line CLV against Pinnacle's raw no-vig close: close_novig x decimal(odds_net) - 1, rows
     whose closing book is Pinnacle and whose closing line equals the bet line in the bet's own
     sign (spreads: close_line is stored home-favoured-positive, so a home-side bet compares
     -close_line), plus moneylines.
  2. Key-number-curve CLV: the ledger's clv.
  3. Return per $10 at the logged price: 10 x units.
Keep (candidate rule: route a model or opener bet to Kalshi only when its after-fee EV beats the
best DK/FD EV on that side by at least 1.0 point): Kalshi worse on 1 and 2, each by at least 1 SE,
and not better on 3. Anything else that leans that way is a trade-off: a shadow book choice, not
live. A pass goes to Ryan as a plan and mockup before the Bet sheet or Best bets change.

Usage: python experiments/kalshi_routing_p1.py            (refuses before Jan 11, 2027)
       python experiments/kalshi_routing_p1.py --lead     (the seen rows through Dec 10 only)
"""
import argparse, datetime as dt, sys
import numpy as np, pandas as pd

sys.path.insert(0, ".")
from nflmodel import bowls, ledger as LG  # noqa: E402

START = pd.Timestamp("2026-12-11T05:00Z")
READ_FROM = dt.date(2027, 1, 11)

LAST_WEEK_2027 = 8   # the window ends with each league's 2027 week 8 (the plan; end added Dec 17, 2026, U5,
                     # before any window read: the script had a start date and no end)


def in_window(x: pd.DataFrame) -> pd.Series:
    """Rows from START on, through 2027 week 8: every 2026 row (NFL playoffs included) and 2027 rows
    of weeks 1-8. College bowls are never scored (Ryan, Dec 20, 2026; dated addendum in the plan,
    before any window was read); College Football Playoff games stay in."""
    season, week = x["season"].astype(int), x["week"].astype(int)
    return (x["ko"] >= START) & ((season <= 2026) | ((season == 2027) & (week <= LAST_WEEK_2027))) \
        & ~bowls.is_bowl(x["data_id"].astype(str))
MIN_KALSHI = 60
LEAGUES = {"nfl": ("data/ledger.csv", "data/ledger_results.csv"),
           "cfb": ("data/cfb/ledger.csv", "data/cfb/ledger_results.csv")}


def rows() -> pd.DataFrame:
    out = []
    for lg, (p, r) in LEAGUES.items():
        x = pd.read_csv(p).merge(pd.read_csv(r), on="row_id", how="left")
        x["lg"] = lg
        out.append(x)
    x = pd.concat(out, ignore_index=True)
    x["tier"] = x["tier"].fillna("").replace("", "model")
    x["ko"] = pd.to_datetime(x["kickoff"], utc=True)
    x = x[LG.counted(x) & x["anchor"].astype(str).str.lower().eq("pinnacle")
          & x["tier"].isin(["model", "opener"]) & x["book"].isin(["draftkings", "fanduel", "kalshi"])]
    x = x.assign(ka=x["book"].eq("kalshi"))
    return x


def same_line_clv(x: pd.DataFrame) -> pd.Series:
    o = x["odds_net"].astype(float)
    dec = np.where(o > 0, 1 + o / 100, 1 + 100 / o.abs())
    cl = x["close_line"].astype(float)
    own = np.where((x["market"] == "Spread") & (x["side"] == "home"), -cl, cl)
    same = (x["market"] == "Moneyline") | np.isclose(own, x["line"].astype(float))
    ok = same & x["close_book"].astype(str).str.lower().eq("pinnacle") & x["close_novig"].notna()
    return pd.Series(np.where(ok, x["close_novig"].astype(float) * dec - 1, np.nan), index=x.index)


def diff(x: pd.DataFrame, col: str):
    """Kalshi minus DK/FD mean of col, SE clustered by game (stacked regression on a Kalshi dummy)."""
    x = x.dropna(subset=[col]).reset_index(drop=True)
    if x["ka"].sum() < 2 or (~x["ka"]).sum() < 2:
        return np.nan, np.nan, len(x), int(x["ka"].sum())
    y = x[col].astype(float).values
    X = np.c_[np.ones(len(y)), x["ka"].astype(float).values]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtX = np.linalg.inv(X.T @ X)
    meat = np.zeros((2, 2))
    for _, idx in x.groupby("game_id").groups.items():
        s = X[idx].T @ e[idx]
        meat += np.outer(s, s)
    k = x["game_id"].nunique()
    V = XtX @ meat @ XtX * k / (k - 1)
    return float(b[1]), float(np.sqrt(V[1, 1])), len(y), int(x["ka"].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", action="store_true", help="report the seen rows through Dec 10 only")
    a = ap.parse_args()
    x = rows()
    if a.lead:
        x = x[x["ko"] < START]
        print("LEAD (seen, not judged): games before Dec 11, 2026")
    else:
        if dt.date.today() < READ_FROM:
            sys.exit("P1's judged window is not read before Jan 11, 2027 (plan-kalshi-routing-p1-2026-12-16.md).")
        x = x[in_window(x)]
    g = x[x["result"].isin(["W", "L", "P"])].copy()
    g["sl_clv"] = same_line_clv(g)
    g["ret10"] = 10 * g["units"].astype(float)
    nk = int(g["ka"].sum())
    print(f"graded rows: {len(g)} (Kalshi {nk}, DK/FD {len(g) - nk}); games {g['game_id'].nunique()}")
    if not a.lead and nk < MIN_KALSHI:
        print(f"Under {MIN_KALSHI} Kalshi rows: not read. The window runs on through 2027 week 8; nothing changes.")
    for lg in ("both", "nfl", "cfb"):
        y = g if lg == "both" else g[g["lg"] == lg]
        print(f"\n{lg}{' (judged)' if lg == 'both' else ' (reported)'}")
        for col, name, sc in (("sl_clv", "1 same-line CLV vs Pinnacle raw no-vig", 100), ("clv", "2 curve CLV", 100),
                              ("ret10", "3 return per $10", 1)):
            d, s, n, k = diff(y, col)
            unit = "%" if sc == 100 else " $"
            print(f"  {name}: Kalshi minus DK/FD {d * sc:+.2f}{unit} ± {s * sc:.2f} (n={n}, Kalshi {k})")
    print("\nSample accounting:")
    allx = rows()
    allx = allx[allx["ko"] < START] if a.lead else allx[in_window(allx)]
    print(f"  rows in (counted, Pinnacle-anchored, model/opener, DK/FD/Kalshi): {len(allx)}")
    print(f"  graded: {len(g)}; ungraded: {len(allx) - len(g)}")
    print(f"  same-line CLV available: {int(g['sl_clv'].notna().sum())} (dropped: close not Pinnacle, or close line moved off the bet line)")
    print(f"  curve CLV available: {int(g['clv'].notna().sum())}")


if __name__ == "__main__":
    main()
