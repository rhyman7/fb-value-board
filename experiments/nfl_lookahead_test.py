"""NFL week-ahead ("lookahead") lines: a pre-set test (Dec 28, 2026).

    python experiments/nfl_lookahead_test.py --stage tuning
    python experiments/nfl_lookahead_test.py --stage holdout     # only after tuning; reads its gate

Plan (saved before any lookahead line was scored): Project doc
claude/plan-nfl-lookahead-lines-test-2026-12-28.md. Nothing on the boards, the model, the stakes
or the scheduled tasks changes. No Odds API credits: every price is already under
data/market/history/nfl/.

THE BET (fixed, nothing tuned)
  When     The Wednesday 16:00 UTC snapshot of the week before the game (kind `wed`, the one
           7.4 to 14.4 days before kickoff). Every team's current-week game is still to come.
  Model    The board's raw walk-forward with no starters, injuries or weather (as
           backtest.opening_report runs it), with ratings as they stood before the current
           week: each game's `order` is moved back one week before the features are built, and
           the regression is trained on frames built the same way.
  Rule     Model's side when its number is sheet.OPENER_GAP (2.0) or more from the book's
           spread, or sheet.TOTAL_GAP (3.0) from its total. One bet per game and market at the
           better of DraftKings and FanDuel (better line, then better price).
  Games    Regular season, weeks 2 to 18.

PIECES   spreads and totals, each judged on its own.

MEASURES (3 per piece, higher is better; SEs clustered by season-week)
  1 clv_pts   Pinnacle's closing line minus the bet's line, in the bet's favour.
  2 clv       EV of the bet's price at Pinnacle's no-vig close carried to the bet's line
              (pinnacle_grade.clv).
  3 vs_wait   Measure 2 minus the same game's opener bet: the early run (true order) 2+ / 3+
              off the Monday open, better of DraftKings and FanDuel, games off a Monday game
              left out as in the board's opener test. No opener bet counts 0.
Reported, not judged: record and return at the price taken, the Friday snapshot, each book
apart, agreement with the opener side, the move from Wednesday to Monday's open.

SEASONS AND PASS RULE
  Tuning (a gate; nothing is fitted): 2023 and 2024. A piece goes on only if all three measures
  are above zero. Holdout: 2025, read once, only for a piece that cleared the gate; it passes
  only if each measure is above zero by 1 SE. Under 40 holdout bets is too small to judge.
  Anything else is a trade-off for Ryan and does not go live. 2019-25 were already seen for the
  opener rule, so a pass leads only to a plan for a tracked, unstaked tag.

Writes experiments/out/nfl_lookahead_test_<stage>.json and ..._<stage>_bets.csv. The two model
runs are cached in data/raw/lookahead_frames_nfl.pkl: delete it after any change to the model.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import pinnacle_grade as PG  # noqa: E402
from nflmodel import config as C, market as M, marketbackfill as MB, sheet as S  # noqa: E402

warnings.filterwarnings("ignore")
OUT = HERE / "out"
TUNING, HOLDOUT = [2023, 2024], [2025]
BOOKS = ["draftkings", "fanduel"]
LEAD = {"wed": (7.4, 14.4), "fri": (5.4, 12.4)}            # days before kickoff: the week before's snapshot
GAP = {"Spread": S.OPENER_GAP["nfl"], "Total": S.TOTAL_GAP}
MIN_HOLDOUT = 40
MARKETS = (("Spread", "model_margin", "spread_line", ("home_spread_odds", "away_spread_odds")),
           ("Total", "model_total", "total_line", ("over_odds", "under_odds")))


def frames(lg, games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(early run on the true order, lookahead run one week staler), both without the week's
    starters, injuries or weather."""
    path = C.RAW / "lookahead_frames_nfl.pkl"
    if path.exists():
        return pd.read_pickle(path)
    from nflmodel import data, extra, model
    from nflmodel.features_ext import PRODUCTION_METRICS, ExtRatingEngine
    _, tg, qb = data.load_all(refresh=False, verbose=False)
    te, qe = extra.load_extra(verbose=False)
    eng = ExtRatingEngine(tg, qb, te, qe, extra_metrics=PRODUCTION_METRICS, games=games)
    blind = games.assign(home_qb_id=np.nan, away_qb_id=np.nan, wind=np.nan, temp=np.nan)
    early, _ = model.walk_forward(model.build_frame(blind, eng))
    stale = blind.assign(order=np.where(blind["week"] >= 2, blind["order"] - 1, blind["order"]))
    look, _ = model.walk_forward(model.build_frame(stale, eng))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle((early, look), path)
    return early, look


def week_before_quotes(season: int, g: pd.DataFrame, kind: str) -> dict:
    rows = MB.load_kinds("nfl", season, kinds=(kind,))
    if rows.empty:
        return {}
    m = M.match_games(rows, g, "nfl", None)
    m = m[m["game_id"].notna()]
    lead = (m["game_id"].map(dict(zip(g["game_id"], g["kickoff"]))) - pd.to_datetime(m["snapshot"], utc=True)).dt.total_seconds() / 86400
    lo, hi = LEAD[kind]
    return M.latest(m[(lead > lo) & (lead < hi)])


def pick(q: dict, market: str, model: float, lkey: str, okeys) -> dict | None:
    """The model's side at the better of DraftKings and FanDuel among books it is GAP off."""
    best = None
    for book in BOOKS:
        b = (q or {}).get(book) or {}
        if lkey not in b or any(k not in b for k in okeys) or pd.isna(model):
            continue
        d = model - b[lkey]
        if abs(d) < GAP[market]:
            continue
        first = d > 0                                   # home (spread) or over (total)
        odds = b[okeys[0] if first else okeys[1]]
        # better line for the side: home/over want the lower number, away/under the higher
        key = (-b[lkey] if first else b[lkey], odds)
        cand = {"book": book, "first": first, "line": b[lkey], "odds": odds, "gap": abs(d), "key": key}
        if best is None or (cand["first"] == best["first"] and cand["key"] > best["key"]):
            best = cand
        elif cand["first"] != best["first"] and cand["gap"] > best["gap"]:
            best = cand                                 # books on either side of the model: the wider gap
    return best


def grade(lg, dist, close_q, r, market: str, b: dict) -> dict:
    first = b["first"]
    side = ("home" if first else "away") if market == "Spread" else ("over" if first else "under")
    shown = (-b["line"] if side == "home" else b["line"]) if market == "Spread" else b["line"]
    res = PG.outcome(market, side, shown, r.result, r.total)
    c = (close_q.get(r.game_id) or {}).get(M.SHARP) or {}
    lkey = "spread_line" if market == "Spread" else "total_line"
    return {"side": side, "book": b["book"], "line": b["line"], "odds": b["odds"], "gap": round(b["gap"], 2),
            "res": res, "profit": PG._profit(res, b["odds"]),
            "clv_pts": (c[lkey] - b["line"]) * (1 if first else -1) if lkey in c else np.nan,
            "clv": PG.clv(lg, dist, close_q, r.game_id, market, side, shown, b["odds"])}


def run(seasons: list[int], pieces: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    lg = PG.League("nfl")
    games = lg.games()
    games["kickoff"] = pd.to_datetime(games["kickoff"], utc=True)
    early, look = frames(lg, games)
    off_monday = set(games.loc[PG.early_games(lg, games), "game_id"])
    PG.FALLBACK.update(dict(zip(games["game_id"], games["spread_line"])))
    out, acct = [], []
    for s in seasons:
        g = games[(games["season"] == s) & (games["game_type"] == "REG") & games["week"].between(2, 18)]
        wed = week_before_quotes(s, g, "wed")
        fri = week_before_quotes(s, g, "fri")
        open_q, close_q = PG.quotes("nfl", s, games, None)
        dist = lg.bets.fit_distribution(games, s)
        lk = look[look["game_id"].isin(g["game_id"])].set_index("game_id")
        ea = early[early["game_id"].isin(g["game_id"])].set_index("game_id")
        a = {"season": s, "games": len(g), "played": int(g["played"].sum()),
             "wed_dk": sum("spread_line" in (wed.get(i, {}).get("draftkings") or {}) for i in g["game_id"]),
             "wed_fd": sum("spread_line" in (wed.get(i, {}).get("fanduel") or {}) for i in g["game_id"]),
             "wed_either": sum(any("spread_line" in (wed.get(i, {}).get(b) or {}) for b in BOOKS) for i in g["game_id"]),
             "fri_either": sum(any("spread_line" in (fri.get(i, {}).get(b) or {}) for b in BOOKS) for i in g["game_id"]),
             "model": int(lk["model_margin"].notna().sum()),
             "pin_close": sum("spread_line" in (close_q.get(i, {}).get(M.SHARP) or {}) for i in g["game_id"]),
             "mon_open": sum(any("spread_line" in (open_q.get(i, {}).get(b) or {}) for b in BOOKS) for i in g["game_id"])}
        for r in lk[lk["played"]].itertuples():
            gid = r.Index
            row0 = {"season": s, "week": int(r.week), "game_id": gid}
            rr = type("R", (), {"game_id": gid, "result": r.result, "total": r.total})
            for market, mcol, lkey, okeys in MARKETS:
                if market not in pieces:
                    continue
                b = pick(wed.get(gid), market, getattr(r, mcol), lkey, okeys)
                if b is None:
                    continue
                row = row0 | {"market": market} | grade(lg, dist, close_q, rr, market, b)
                # the opener bet on the same game (early run, Monday open)
                ob = None
                if gid in ea.index and gid not in off_monday:
                    ob = pick(open_q.get(gid), market, ea.at[gid, mcol], lkey, okeys)
                if ob is not None:
                    og = grade(lg, dist, close_q, rr, market, ob)
                    row |= {"open_side": og["side"], "open_line": og["line"], "open_odds": og["odds"], "open_clv": og["clv"]}
                    wm = (open_q.get(gid, {}).get(b["book"]) or {}).get(lkey)
                else:
                    wm = (open_q.get(gid, {}).get(b["book"]) or {}).get(lkey)
                row["open_bet"] = ob is not None
                row["move_to_open"] = (wm - b["line"]) * (1 if b["first"] else -1) if wm is not None else np.nan
                fb = pick(fri.get(gid), market, getattr(r, mcol), lkey, okeys)
                if fb is not None:
                    fg = grade(lg, dist, close_q, rr, market, fb)
                    row |= {"fri_clv": fg["clv"], "fri_clv_pts": fg["clv_pts"], "fri_profit": fg["profit"], "fri_res": fg["res"]}
                out.append(row)
        acct.append(a)
    return pd.DataFrame(out), acct


def _stat(v: pd.Series, groups: pd.Series) -> dict:
    ok = v.notna()
    v, groups = v[ok], groups[ok]
    return {"n": int(len(v)), "mean": round(float(v.mean()), 5) if len(v) else None,
            "se": round(PG._se(v, groups), 5) if len(v) > 1 else None}


def summarize(x: pd.DataFrame) -> dict:
    rep = {}
    for market, b in x.groupby("market"):
        wk = b["season"] * 100 + b["week"]
        b = b.assign(vs_wait=b["clv"] - b["open_clv"].where(b["open_bet"], 0.0).fillna(0.0))
        w, l, p = int((b.res > 0).sum()), int((b.res < 0).sum()), int((b.res == 0).sum())
        d = {"bets": len(b), "no_pinnacle_close": int(b["clv"].isna().sum()),
             "clv_pts": _stat(b["clv_pts"], wk), "clv": _stat(b["clv"], wk), "vs_wait": _stat(b["vs_wait"], wk),
             "record": f"{w}-{l}-{p}", "return": _stat(b["profit"], wk),
             "with_opener_bet": int(b["open_bet"].sum()),
             "opener_same_side": int((b["open_bet"] & (b["open_side"] == b["side"])).sum()),
             "move_to_open_pts": _stat(b["move_to_open"], wk),
             "friday": {"bets": int(b["fri_clv"].notna().sum()) if "fri_clv" in b else 0,
                        "clv": _stat(b["fri_clv"], wk) if "fri_clv" in b else None,
                        "clv_pts": _stat(b["fri_clv_pts"], wk) if "fri_clv_pts" in b else None,
                        "return": _stat(b["fri_profit"], wk) if "fri_profit" in b else None},
             "by_book": {bk: {"bets": len(q), "clv": _stat(q["clv"], q["season"] * 100 + q["week"]),
                              "return": _stat(q["profit"], q["season"] * 100 + q["week"])} for bk, q in b.groupby("book")},
             "by_season": {int(s): {"bets": len(q), "clv": _stat(q["clv"], q["season"] * 100 + q["week"]),
                                    "clv_pts": _stat(q["clv_pts"], q["season"] * 100 + q["week"]),
                                    "return": _stat(q["profit"], q["season"] * 100 + q["week"])} for s, q in b.groupby("season")}}
        rep[market] = d
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tuning", "holdout"], required=True)
    a = ap.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    tpath = OUT / "nfl_lookahead_test_tuning.json"
    if a.stage == "tuning":
        seasons, pieces = TUNING, ["Spread", "Total"]
    else:
        if not tpath.exists():
            sys.exit("run --stage tuning first")
        gate = json.loads(tpath.read_text())["gate"]
        seasons, pieces = HOLDOUT, [m for m, ok in gate.items() if ok]
        if not pieces:
            sys.exit("no piece cleared the tuning gate: the holdout is not read")
    x, acct = run(seasons, pieces)
    rep = {"stage": a.stage, "seasons": seasons, "pieces": pieces, "gap": GAP, "accounting": acct,
           "results": summarize(x) if len(x) else {}}
    names = ("clv_pts", "clv", "vs_wait")
    if a.stage == "tuning":
        rep["gate"] = {m: bool(m in rep["results"] and all((rep["results"][m][k]["mean"] or 0) > 0 for k in names))
                       for m in ("Spread", "Total")}
    else:
        rep["verdict"] = {}
        for m in pieces:
            r = rep["results"].get(m)
            if not r or r["bets"] < MIN_HOLDOUT:
                rep["verdict"][m] = "too small to judge"
                continue
            passed = [k for k in names if r[k]["mean"] is not None and r[k]["se"] and r[k]["mean"] - r[k]["se"] > 0]
            rep["verdict"][m] = "pass" if len(passed) == 3 else f"trade-off or fail: {len(passed)} of 3 by 1 SE"
    (OUT / f"nfl_lookahead_test_{a.stage}.json").write_text(json.dumps(rep, indent=1, default=str))
    x.round(5).to_csv(OUT / f"nfl_lookahead_test_{a.stage}_bets.csv", index=False)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
