"""Polymarket US look-back, NFL game lines (Ryan, Nov 30, 2026). Step 2 after
experiments/polymarket_history_probe.py found Polymarket US in The Odds API's history for NFL
game lines only, from October 2026 (no college, no props).

    python experiments/polymarket_lookback.py fetch --plan          # list snapshots and cost, spend nothing
    python experiments/polymarket_lookback.py fetch [--max-credits 3000]
    python experiments/polymarket_lookback.py analyze               # offline, from the saved files

fetch: one historical /sports/americanfootball_nfl/odds snapshot (h2h, spreads, totals; Pinnacle,
DraftKings, FanDuel, Kalshi and Polymarket US named together = one region, 30 credits) at
  - each distinct time the NFL board flagged a game-line bet (data/ledger.csv, from Oct 30), and
  - Friday and Sunday 16:00 UTC each week from Oct 9 to Nov 29 (market-wide price check).
Saved to experiments/out/polymarket_lookback/<snapshot>.json.gz; a stopped run picks up where it left off.

analyze: two questions, at the same moment and the same line.
  A. Flagged bets: for each ledger game-line row, the after-fee price at DraftKings, FanDuel,
     Kalshi and Polymarket US; which was best, and by how much Polymarket US beat the best of the
     other three when it did.
  B. Every game and side at every snapshot: each book's expected value against Pinnacle's no-vig
     price, at Pinnacle's line; how often each book had the best price.
Kalshi and Polymarket US prices carry no fee from the API. Each is charged its own taker fee,
coefficient x p x (1 - p) a contract: Kalshi 0.07 (odds.kalshi_fee), Polymarket US 0.11, the
coefficient its own API reports (still 0.11 on Dec 30, 2026). Until Dec 30, 2026 this script charged
Polymarket US Kalshi's 0.07. Read-only research: nothing feeds the boards.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nflmodel import odds as O  # noqa: E402
from nflmodel import oddsapi  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "polymarket_lookback"
BOOKS = ["pinnacle", "draftkings", "fanduel", "kalshi", "polymarket_us"]
POLYMARKET_US_FEE = 0.11
MINE = ["draftkings", "fanduel", "kalshi", "polymarket_us"]
MARKETS = ["h2h", "spreads", "totals"]
LEDGER_MARKET = {"Spread": "spreads", "Total": "totals", "Moneyline": "h2h"}


def snapshot_times() -> list[str]:
    led = pd.read_csv(ROOT / "data" / "ledger.csv")
    led = led[led["market"].isin(LEDGER_MARKET)]
    t = set(pd.to_datetime(led["flagged_at"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:00Z"))
    for d in pd.date_range("2026-10-09", "2026-11-29", freq="D", tz="UTC"):
        if d.dayofweek in (4, 6):                       # Friday, Sunday
            t.add(d.strftime("%Y-%m-%dT16:00:00Z"))
    return sorted(t)


def _file(ts: str) -> Path:
    return OUT / (ts.replace(":", "").replace("-", "") + ".json.gz")


def cmd_fetch(a):
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [t for t in snapshot_times() if not _file(t).exists()]
    print(f"{len(todo)} snapshots to fetch, about {30 * len(todo)} credits (cap {a.max_credits})")
    if a.plan:
        for t in todo:
            print(" ", t)
        return
    c = oddsapi.Client()
    if not c.ready:
        sys.exit("ODDS_API_KEY is not set")
    spent = 0
    for t in todo:
        if spent + 30 > a.max_credits:
            print("stopping at the credit cap"); break
        try:
            body = c.historical_sport_odds("americanfootball_nfl", MARKETS, t, BOOKS)
        except (oddsapi.BudgetError, oddsapi.ApiError) as err:
            print(f"{t}: {err}"); continue
        spent += 30
        with gzip.open(_file(t), "wt") as f:
            json.dump({"asked": t, "body": body}, f)
    print(f"spent about {spent} credits")


# ---------------------------------------------------------------- analysis

def _rows() -> pd.DataFrame:
    rows = []
    for p in sorted(OUT.glob("*.json.gz")):
        with gzip.open(p, "rt") as f:
            d = json.load(f)
        asked = pd.Timestamp(d["asked"])
        for ev in d["body"].get("data") or []:
            ko = pd.Timestamp(ev["commence_time"])
            if ko <= asked:
                continue
            for bk in ev.get("bookmakers", []):
                for mk in bk.get("markets", []):
                    for o in mk.get("outcomes", []):
                        name = o.get("name")
                        side = (name.lower() if mk["key"] == "totals"
                                else "home" if name == ev["home_team"] else "away" if name == ev["away_team"] else None)
                        if side is None or o.get("price") is None:
                            continue
                        rows.append({"asked": asked, "event": ev["id"], "home": ev["home_team"], "away": ev["away_team"],
                                     "kickoff": ko, "book": bk["key"], "market": mk["key"], "side": side,
                                     "line": o.get("point"), "price": float(o["price"])})
    r = pd.DataFrame(rows)
    if r.empty:
        return r
    r["net"] = [after_fee(p, b) for p, b in zip(r["price"], r["book"])]
    return r


def after_fee(price: float, book: str) -> float:
    """American odds net of the exchange's taker fee; a sportsbook's price is unchanged."""
    if book == "kalshi":
        return float(O.kalshi_effective_odds(price))
    if book == "polymarket_us":
        p = float(O.implied_prob(price))
        return float(O.prob_to_american(min(p + POLYMARKET_US_FEE * p * (1 - p), 1 - 1e-6)))
    return price


def _dec(american):
    a = np.asarray(american, dtype=float)
    return np.where(a > 0, 1 + a / 100, 1 + 100 / np.abs(a))


def flagged(r: pd.DataFrame) -> pd.DataFrame:
    from nflmodel import config as C
    name = {v: k for k, v in C.TEAM_NAMES.items()}
    led = pd.read_csv(ROOT / "data" / "ledger.csv")
    led = led[led["market"].isin(LEDGER_MARKET)].copy()
    led["asked"] = pd.to_datetime(led["flagged_at"], utc=True).dt.floor("min")
    r = r.assign(game=[f"{name.get(a, a)}@{name.get(h, h)}" for a, h in zip(r["away"], r["home"])])
    out = []
    for x in led.itertuples(index=False):
        mk = LEDGER_MARKET[x.market]
        parts = str(x.game_id).split("_")
        game = f"{parts[2]}@{parts[3]}" if len(parts) >= 4 else None
        q = r[(r["asked"] == x.asked) & (r["game"] == game) & (r["market"] == mk) & (r["side"] == x.side)]
        if mk != "h2h":
            # the ledger's line is the flagged book's own line for that side (home spread as posted for home)
            q = q[np.isclose(q["line"].astype(float), float(x.line))] if pd.notna(x.line) else q.iloc[0:0]
        rec = {"row_id": x.row_id, "week": x.week, "market": x.market, "side": x.side, "line": x.line,
               "flag_book": x.book, "flag_odds": x.odds}
        for b in MINE:
            v = q.loc[q["book"] == b, "net"]
            rec[b] = float(v.iloc[0]) if len(v) else np.nan
        out.append(rec)
    return pd.DataFrame(out)


def market_wide(r: pd.DataFrame) -> pd.DataFrame:
    """EV of each book's after-fee price against Pinnacle's no-vig chance, same line only."""
    pin = r[r["book"] == "pinnacle"]
    key = ["asked", "event", "market", "line_abs"]
    def lab(df):
        return df.assign(line_abs=df["line"].abs().fillna(0.0))
    pin = lab(pin)
    out = []
    for k, g in pin.groupby(key):
        if g["side"].nunique() != 2:
            continue
        p = 1 / _dec(g["price"].values)
        fair = dict(zip(g["side"], p / p.sum()))
        lines = dict(zip(g["side"], g["line"]))
        sub = lab(r[(r["asked"] == k[0]) & (r["event"] == k[1]) & (r["market"] == k[2]) & r["book"].isin(MINE)])
        for x in sub.itertuples(index=False):
            if x.side not in fair:
                continue
            if x.market != "h2h" and not np.isclose(float(x.line), float(lines[x.side])):
                continue
            ev = fair[x.side] * (_dec(x.net) - 1) - (1 - fair[x.side])
            out.append({"asked": x.asked, "event": x.event, "market": x.market, "side": x.side, "book": x.book,
                        "ev": float(ev)})
    return pd.DataFrame(out)


def cmd_analyze(a):
    r = _rows()
    if r.empty:
        sys.exit("nothing saved yet")
    pm = r[r["book"] == "polymarket_us"]
    res = {"snapshots": int(r["asked"].nunique()),
           "first_polymarket_us": str(pm["asked"].min()) if len(pm) else None,
           "games_priced_by_book": r.groupby("book")["event"].nunique().to_dict()}
    f = flagged(r)
    f.to_csv(OUT / "flagged.csv", index=False)
    have = f.dropna(subset=["polymarket_us"])
    others = have[["draftkings", "fanduel", "kalshi"]].max(axis=1)
    best = have[MINE].idxmax(axis=1)
    res["A_flagged"] = {
        "rows": int(len(f)), "rows_with_polymarket_us_at_same_line": int(len(have)),
        "best_book_counts": best.value_counts().to_dict(),
        "pm_beats_best_other": int((have["polymarket_us"] > others + 1e-9).sum()),
        "pm_ties_best_other": int(np.isclose(have["polymarket_us"], others).sum()),
        "median_gain_cents_when_pm_best": float(np.median((1 / _dec(others) - 1 / _dec(have["polymarket_us"]))[have["polymarket_us"] > others + 1e-9] * 100)) if (have["polymarket_us"] > others + 1e-9).any() else None,
        "by_market": {m: {"rows": int((have["market"] == m).sum()),
                          "pm_best": int(((have["market"] == m) & (have["polymarket_us"] > others + 1e-9)).sum())}
                      for m in LEDGER_MARKET},
    }
    w = market_wide(r)
    w.to_csv(OUT / "market_wide.csv", index=False)
    if len(w):
        # one row per snapshot x game x side, a column per book (moneylines only: The Odds API carries
        # no Polymarket US spreads or totals), kept where all four books priced it
        pv = w.pivot_table(index=["asked", "event", "market", "side"], columns="book", values="ev").dropna(subset=MINE)
        others = pv[["draftkings", "fanduel", "kalshi"]].max(axis=1)
        diff = (pv["polymarket_us"] - others) * 100
        res["B_market_wide"] = {
            "cells_all_four_books": int(len(pv)),
            "best_price_share": pv[MINE].idxmax(axis=1).value_counts(normalize=True).round(3).to_dict(),
            "pm_strictly_better_than_best_other": round(float((diff > 1e-7).mean()), 3),
            "pm_median_gain_pts_when_better": round(float(diff[diff > 1e-7].median()), 2),
            "pm_minus_best_other_mean_pts": round(float(diff.mean()), 2),
            "mean_ev_pct_by_book": (pv[MINE].mean() * 100).round(2).to_dict(),
            "positive_ev_share_by_book": (pv[MINE] > 0).mean().round(3).to_dict(),
            "positive_ev_share_best_of_dk_fd_kalshi": round(float((others > 0).mean()), 3),
            "positive_ev_share_best_of_four": round(float((pv[MINE].max(axis=1) > 0).mean()), 3),
        }
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--plan", action="store_true"); f.add_argument("--max-credits", type=int, default=3000)
    sub.add_parser("analyze")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
