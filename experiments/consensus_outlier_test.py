"""Test A (consensus outlier), pre-set in the Project doc claude/plan-book-ideas-tests-2026-11-30.md.

    python experiments/consensus_outlier_test.py --league nfl
    python experiments/consensus_outlier_test.py --league cfb

Rule fixed before the run (Nov 30, 2026), from "The Complete Book of Sports Betting":
- Consensus: the median line of every OTHER book quoting the game at the snapshot (the book being
  checked never votes for itself); 6+ other books or the game is skipped. Books: every book in
  The Odds API's "us" region (data/market/history_all/, the Market line backfill's all_books run).
- Spreads: a DraftKings or FanDuel spread 1.5+ points better for one side than the consensus when
  the consensus favourite gives 7 or less, 2+ when it gives more than 7. Totals: 2+ points.
  The bet takes the side the gap favours at that book's line and price. One bet per game, market
  and side: the bigger gap, then the better price.
- Snapshots: the game week's Monday open, and the close (10 minutes before the cluster of kickoffs).
- Pieces (each judged alone): market (spread, total) x snapshot (open, close) x filter (none,
  "model agrees": the raw walk-forward model without the week's quarterbacks or injuries, as in
  pinnacle_grade.py, is on the bet's side of the consensus). Per league.
- Periods: NFL tuning 2020-23, holdout 2024-25; college tuning 2021-23, holdout 2024-25.
  2026 to date reported, not judged.
- Pass (per piece): over 30 bets in each period; return > 0 and closing line value against
  Pinnacle's close > 0 in both periods, the holdout's each by at least 1 standard error
  (clustered by game).
- Reported: the 2-unit gaps (spread 2+ / 2.5+, total 3+), DraftKings and FanDuel apart, bets a week.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from nflmodel import market as M, marketbackfill as MB  # noqa: E402
import pinnacle_grade as PG  # noqa: E402

RETAIL = ["draftkings", "fanduel"]
MIN_OTHERS = 6
PERIODS = {"nfl": {"tuning": range(2020, 2024), "holdout": range(2024, 2026), "2026": range(2026, 2027)},
           "cfb": {"tuning": range(2021, 2024), "holdout": range(2024, 2026), "2026": range(2026, 2027)}}


def all_book_quotes(league: str, season: int, games: pd.DataFrame, names) -> tuple[dict, dict]:
    """Like pinnacle_grade.quotes, from data/market/history_all/ (every US book)."""
    d = MB.HIST_ALL / league / str(season)
    parts = []
    for f in sorted(d.glob("*_*.csv")):
        kind, stamp = f.stem.split("_", 1)
        if kind not in ("open", "close"):
            continue
        x = pd.read_csv(f)
        if len(x):
            parts.append(x.assign(kind=kind, requested=pd.to_datetime(stamp.split("_", 1)[0], format="%Y%m%dT%H%M", utc=True)))
    if not parts:
        return {}, {}
    rows = pd.concat(parts, ignore_index=True)
    snap = pd.to_datetime(rows["snapshot"], utc=True, errors="coerce")
    rows = rows[pd.to_datetime(rows["commence"], utc=True, errors="coerce") > snap]
    g = games[games["season"] == season][["game_id", "home_team", "away_team", "kickoff"]].copy()
    g["kickoff"] = pd.to_datetime(g["kickoff"], utc=True)
    want = dict(zip(g["game_id"], g["kickoff"].map(MB.open_time)))
    opens, closes = [], []
    for (kind, req), x in rows.groupby(["kind", "requested"]):
        m = M.match_games(x, g, league, names)
        m = m[m["game_id"].notna()]
        if kind == "open":
            opens.append(m[m["game_id"].map(want) == req])
        else:
            closes.append(m)
    cat = lambda p: pd.concat(p, ignore_index=True) if p else pd.DataFrame(columns=M.COLS + ["game_id"])
    return M.latest(cat(opens)), M.latest(cat(closes))


def candidates(q: dict, frame_g: pd.DataFrame) -> list[dict]:
    """Every qualifying outlier bet (before one-per-game/side), with its consensus and gap."""
    out = []
    for gid, books in q.items():
        if gid not in frame_g.index:
            continue
        r = frame_g.loc[gid]
        for market, lkey, okeys in (("Spread", "spread_line", ("home_spread_odds", "away_spread_odds")),
                                    ("Total", "total_line", ("over_odds", "under_odds"))):
            have = {b: v for b, v in books.items() if lkey in v and all(k in v for k in okeys)}
            for b in RETAIL:
                if b not in have:
                    continue
                others = [v[lkey] for bk, v in have.items() if bk != b]
                if len(others) < MIN_OTHERS:
                    continue
                cons = float(np.median(others))
                L = have[b][lkey]
                if market == "Spread":
                    thr = 1.5 if abs(cons) <= 7 else 2.0
                    big = 2.0 if abs(cons) <= 7 else 2.5
                    gap_home = cons - L                       # spread_line + = home favoured: lower = more for home
                    if gap_home >= thr:
                        side, gap, odds = "home", gap_home, have[b][okeys[0]]
                    elif -gap_home >= thr:
                        side, gap, odds = "away", -gap_home, have[b][okeys[1]]
                    else:
                        continue
                    shown = -L if side == "home" else L
                    agrees = (r.model_margin > cons) if side == "home" else (r.model_margin < cons)
                else:
                    thr, big = 2.0, 3.0
                    if L - cons >= thr:
                        side, gap, odds = "under", L - cons, have[b][okeys[1]]
                    elif cons - L >= thr:
                        side, gap, odds = "over", cons - L, have[b][okeys[0]]
                    else:
                        continue
                    shown = L
                    agrees = (r.model_total > cons) if side == "over" else (r.model_total < cons)
                out.append({"game_id": gid, "market": market, "side": side, "book": b, "line": L, "cons": cons,
                            "gap": gap, "two_unit": gap >= big, "odds": odds, "shown": shown,
                            "agrees": bool(agrees) if pd.notna(agrees) else False, "n_others": len(others)})
    return out


def grade(lg, rows: list[dict], frame_g, dist, pin_close) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    x = pd.DataFrame(rows)
    x = x.sort_values(["gap", "odds"], ascending=False).groupby(["game_id", "market", "side"]).head(1)
    res, prof, cl = [], [], []
    for r in x.itertuples():
        g = frame_g.loc[r.game_id]
        o = PG.outcome(r.market, r.side, r.shown, g.result, g.total)
        res.append(o)
        prof.append(PG._profit(o, r.odds))
        cl.append(PG.clv(lg, dist, pin_close, r.game_id, r.market, r.side, r.shown, r.odds))
    return x.assign(res=res, profit=prof, clv=cl)


def summarise(x: pd.DataFrame) -> dict:
    if x.empty:
        return {"bets": 0}
    c = x.dropna(subset=["clv"])
    return {"bets": int(len(x)), "w": int((x.res > 0).sum()), "l": int((x.res < 0).sum()), "p": int((x.res == 0).sum()),
            "ret": round(float(x.profit.mean()), 4), "ret_se": round(PG._se(x.profit, x.game_id), 4),
            "clv": round(float(c.clv.mean()), 4) if len(c) else None,
            "clv_se": round(PG._se(c.clv, c.game_id), 4) if len(c) > 1 else None, "clv_n": int(len(c))}


def verdict(t: dict, h: dict) -> str:
    if t.get("bets", 0) <= 30 or h.get("bets", 0) <= 30:
        return "too few bets"
    ok = (t["ret"] > 0 and (t["clv"] or -1) > 0 and h["ret"] > 0 and (h["clv"] or -1) > 0
          and h["ret"] >= h["ret_se"] and h["clv"] >= (h["clv_se"] or 9))
    return "PASS" if ok else "not kept"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=["nfl", "cfb"], required=True)
    a = ap.parse_args(argv)
    lg = PG.League(a.league)
    games = lg.games()
    frame = PG.model_frame(lg, games)
    PG.FALLBACK.update(dict(zip(games["game_id"], games["spread_line"])))
    frame_g = frame[frame["played"]].set_index("game_id")
    bets, books_per_game = [], []
    for per, seasons in PERIODS[a.league].items():
        for s in seasons:
            names = lg.team_names(s)
            open_q, close_q = all_book_quotes(a.league, s, games, names)
            _, pin_close = PG.quotes(a.league, s, games, names)
            dist = lg.bets.fit_distribution(games, s)
            for kind, q in (("open", open_q), ("close", close_q)):
                books_per_game += [len(v) for v in q.values()]
                g = grade(lg, candidates(q, frame_g), frame_g, dist, pin_close)
                if len(g):
                    bets.append(g.assign(season=s, period=per, kind=kind))
            print(f"{a.league} {s}: {len(open_q)} games at the open, {len(close_q)} at the close", flush=True)
    B = pd.concat(bets, ignore_index=True)
    report = {"league": a.league, "books_per_game_median": float(np.median(books_per_game)), "pieces": []}
    for market in ("Spread", "Total"):
        for kind in ("open", "close"):
            for filt in ("none", "model agrees"):
                x = B[(B.market == market) & (B.kind == kind)]
                if filt == "model agrees":
                    x = x[x.agrees]
                per = {p: summarise(x[x.period == p]) for p in ("tuning", "holdout", "2026")}
                rep = {"two_unit": {p: summarise(x[(x.period == p) & x.two_unit]) for p in ("tuning", "holdout")},
                       "by_book": {b: summarise(x[(x.book == b) & (x.period != "2026")]) for b in RETAIL},
                       "bets_per_season": round(len(x[x.period != "2026"]) / max(1, x[x.period != "2026"].season.nunique()), 1)}
                report["pieces"].append({"market": market, "snapshot": kind, "filter": filt, **per,
                                         "verdict": verdict(per["tuning"], per["holdout"]), "reported": rep})
    out = HERE / "out" / f"consensus_outlier_{a.league}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=float))
    B.to_csv(HERE / "out" / f"consensus_outlier_bets_{a.league}.csv", index=False)
    for p in report["pieces"]:
        t, h, n = p["tuning"], p["holdout"], p["2026"]
        f = lambda d: f"{d['bets']:4d} bets {d.get('ret', 0):+.1%}±{d.get('ret_se') or 0:.1%} CLV {(d.get('clv') or 0):+.1%}±{(d.get('clv_se') or 0):.1%}" if d["bets"] else "   0 bets"
        print(f"{p['market']:6s} {p['snapshot']:5s} {p['filter']:12s} | tuning {f(t)} | holdout {f(h)} | 2026 {f(n)} | {p['verdict']}")
    print("median books per game:", report["books_per_game_median"])


if __name__ == "__main__":
    main()
