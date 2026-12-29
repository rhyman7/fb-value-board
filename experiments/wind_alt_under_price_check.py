"""NFL forecast-wind under as a single alternate total: a price check (Dec 28, 2026).

    python experiments/wind_alt_under_price_check.py

Rule, written before any alternate price in a wind game was read (Project doc
claude/plan-wind-alt-under-price-check-2026-12-28.md):

- Legs: the saved NFL legs of the Dec 4 weather-teaser test (experiments/out/weather_under_teaser_legs.csv),
  unchanged. Piece W = forecast kickoff wind 15+ mph one day ahead (w15). Rule A (all saved legs) is reported.
- Prices: the per-game close (dclose) alternate totals and the same moment's main totals, DraftKings and
  FanDuel, 2024 and 2025 (data/market/history/nfl). No Odds API credits. 2026 has no stored alternate prices.
- Main line per book: its own closing total; if missing, the ladder under priced nearest even money.
- The rung: the book's alternate under at main + 6; if not listed, the nearest listed line from main + 5.5 to
  main + 6.5, the lower line on a tie; otherwise no rung.
- Game price: the better-paying of the DraftKings and FanDuel rungs at equal lines; the higher line otherwise.
  One $10 bet a game, graded at its own line, a push is no action. Break-even from the posted price.
- Five descriptive measures: (1) W rung price and break-even; (2) the same for control games (every other
  outdoor 2024-25 game) and W minus control; (3) W record and flat return by season (SEEN seasons, not
  evidence); (4) the main-line under and the teaser leg on the same games; (5) rule A legs.
  Reported only: rung prices 3, 4, 5, 7 and 10 points above the main line.
- Gate: closed if the median break-even of the W game price is 73.9% or more; Ryan's call from 71.0% to
  73.9%; below 71.0% it goes to the forward rule in the plan. The 2024-25 return decides nothing.

Writes experiments/out/wind_alt_under_price_check.json and .._rows.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from nflmodel import data, marketbackfill as MB  # noqa: E402
from nflmodel.market import NFL_NAME_TO_ABBR  # noqa: E402

OUT = HERE / "out"
SEASONS = [2024, 2025]
BOOKS = ["draftkings", "fanduel"]
TEASER_BE = (1 / (1 + 100 / 120)) ** 0.5
OFFSETS = [3, 4, 5, 6, 7, 10]


def imp(price):
    p = np.asarray(price, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p < 0, -p / (100 - p), 100 / (p + 100))


def pay(price: float) -> float:
    """Profit per $1 staked on a win."""
    return 100 / -price if price < 0 else price / 100


def american(be: float) -> int | None:
    if not np.isfinite(be) or be <= 0 or be >= 1:
        return None
    return int(round(-100 * be / (1 - be))) if be >= 0.5 else int(round(100 * (1 - be) / be))


def last_per_event(x: pd.DataFrame) -> pd.DataFrame:
    """Keep each event's rows from its latest snapshot before kickoff."""
    x = x.copy()
    x["snap"] = pd.to_datetime(x["snapshot"], utc=True, errors="coerce")
    top = x.groupby("event_id")["snap"].transform("max")
    return x[x["snap"] == top]


def ladders(season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(alternate unders, main totals) at the close, DraftKings and FanDuel, keyed by home/away/date."""
    d = MB.load_kinds("nfl", season, kinds=("dclose",))
    d = d[d.book.isin(BOOKS)]
    alt = last_per_event(d[(d.market == "alternate_totals") & (d.side == "under")])
    c = MB.load("nfl", season)
    c = c[(c.kind == "close") & c.book.isin(BOOKS) & (c.market == "totals") & (c.side == "under")]
    main = last_per_event(c)
    for x in (alt, main):
        x["home_team"], x["away_team"] = x.home_name.map(NFL_NAME_TO_ABBR), x.away_name.map(NFL_NAME_TO_ABBR)
        x["kick"] = pd.to_datetime(x.commence, utc=True)
    return alt, main


def rung(u: pd.DataFrame, main_line: float, off: float) -> pd.Series | None:
    """The book's under at main + off (exact), else for off = 6 the nearest in [5.5, 6.5], lower line on a tie."""
    t = u[np.isclose(u.line, main_line + off)]
    if len(t):
        return t.iloc[0]
    if off != 6:
        return None
    t = u[(u.line >= main_line + 5.5 - 1e-9) & (u.line <= main_line + 6.5 + 1e-9)].copy()
    if t.empty:
        return None
    t["gap"] = (t.line - (main_line + 6)).abs()
    return t.sort_values(["gap", "line"]).iloc[0]


def build() -> tuple[pd.DataFrame, dict]:
    g = data.load_games(refresh=False)
    g = g[g.played & g.total_line.notna() & g.season.isin(SEASONS) & g.roof.isin(["outdoors", "open"])].copy()
    g["kick_date"] = pd.to_datetime(g.gameday)
    legs = pd.read_csv(OUT / "weather_under_teaser_legs.csv")
    legs = legs[(legs.sport == "NFL") & legs.season.isin(SEASONS)]
    g["ruleA"] = g.game_id.isin(legs.game_id)
    g["W"] = g.game_id.isin(legs[legs.w15].game_id)
    acct = {"legs_file": {int(s): {"ruleA": int(len(x)), "W": int(x.w15.sum())} for s, x in legs.groupby("season")},
            "legs_found_in_games": int(g.ruleA.sum())}
    rows = []
    for s in SEASONS:
        alt, main = ladders(s)
        gs = g[g.season == s]
        for r in gs.itertuples():
            a = alt[(alt.home_team == r.home_team) & (alt.away_team == r.away_team)
                    & ((alt.kick.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None) - r.kick_date).abs() <= pd.Timedelta(days=1))]
            m = main[(main.home_team == r.home_team) & (main.away_team == r.away_team)
                     & ((main.kick.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None) - r.kick_date).abs() <= pd.Timedelta(days=1))]
            base = {"game_id": r.game_id, "season": s, "W": r.W, "ruleA": r.ruleA, "total": float(r.total),
                    "close_total": float(r.total_line), "has_dclose": bool(len(a))}
            for bk in BOOKS:
                u = a[a.book == bk]
                mm = m[m.book == bk]
                row = dict(base, book=bk, has_ladder=bool(len(u)))
                if len(u):
                    if len(mm):
                        row["main_line"], row["main_price"], row["main_src"] = float(mm.line.iloc[0]), float(mm.price.iloc[0]), "close"
                    else:
                        j = (pd.Series(imp(u.price.to_numpy()), index=u.index) - 0.5).abs().idxmin()
                        row["main_line"], row["main_price"], row["main_src"] = float(u.line[j]), float(u.price[j]), "ladder"
                    for off in OFFSETS:
                        t = rung(u, row["main_line"], off)
                        if t is not None:
                            row[f"line{off}"], row[f"price{off}"] = float(t.line), float(t.price)
                rows.append(row)
    return pd.DataFrame(rows), acct


def game_price(x: pd.DataFrame, off: int = 6) -> pd.DataFrame:
    """One row a game: the better-paying book at equal lines, the higher line otherwise."""
    lc, pc = f"line{off}", f"price{off}"
    if lc not in x:
        return pd.DataFrame()
    y = x[x[lc].notna()].copy()
    y["payout"] = y[pc].map(pay)
    y = y.sort_values(["game_id", lc, "payout"], ascending=[True, False, False]).drop_duplicates("game_id")
    y["be"] = imp(y[pc].to_numpy())
    r = np.sign(y[lc] - y.total)
    y["res"] = r
    y["ret"] = np.where(r > 0, y.payout, np.where(r < 0, -1.0, np.nan))
    return y


def price_stats(be: pd.Series) -> dict:
    be = be.dropna()
    if be.empty:
        return {"n": 0}
    q = be.quantile([0.25, 0.5, 0.75])
    return {"n": int(len(be)), "median_be": round(float(q[0.5]), 4), "median_price": american(float(q[0.5])),
            "q25_be": round(float(q[0.25]), 4), "q75_be": round(float(q[0.75]), 4), "mean_be": round(float(be.mean()), 4)}


def record(y: pd.DataFrame) -> dict:
    z = y[y.ret.notna()]
    n = len(z)
    if not n:
        return {"n": 0}
    w = int((z.res > 0).sum())
    return {"w": w, "l": n - w, "p": int((y.res == 0).sum()), "pct": round(w / n, 4),
            "ret": round(float(z.ret.mean()), 4), "ret_se": round(float(z.ret.std(ddof=1) / n ** 0.5), 4) if n > 1 else None,
            "mean_be": round(float(z.be.mean()), 4)}


def main_under(x: pd.DataFrame) -> dict:
    """The main-line under at the better DraftKings/FanDuel closing price, same games."""
    y = x[x.main_line.notna() & (x.main_src == "close")].copy()
    y["payout"] = y.main_price.map(pay)
    y = y.sort_values(["game_id", "main_line", "payout"], ascending=[True, False, False]).drop_duplicates("game_id")
    r = np.sign(y.main_line - y.total)
    y["res"], y["be"] = r, imp(y.main_price.to_numpy())
    y["ret"] = np.where(r > 0, y.payout, np.where(r < 0, -1.0, np.nan))
    return record(y)


def teaser_leg(x: pd.DataFrame) -> dict:
    y = x.drop_duplicates("game_id")
    r = np.sign(y.close_total + 6 - y.total)
    w, l = int((r > 0).sum()), int((r < 0).sum())
    return {"w": w, "l": l, "p": int((r == 0).sum()), "pct": round(w / (w + l), 4) if w + l else None, "needs": round(TEASER_BE, 4)}


def main() -> None:
    R, acct = build()
    OUT.mkdir(exist_ok=True)
    R.to_csv(OUT / "wind_alt_under_price_check_rows.csv", index=False)
    rep = {"plan": "claude/plan-wind-alt-under-price-check-2026-12-28.md", "seasons": SEASONS, "teaser_breakeven": round(TEASER_BE, 4)}

    # sample accounting
    sa = {}
    for nm, sel in (("W", R.W), ("ruleA", R.ruleA), ("control", ~R.ruleA)):
        x = R[sel]
        sa[nm] = {}
        for s, xs in x.groupby("season"):
            gp = game_price(xs)
            sa[nm][int(s)] = {"games": int(xs.game_id.nunique()), "with_dclose": int(xs[xs.has_dclose].game_id.nunique()),
                              "dk_rung": int(xs[(xs.book == "draftkings") & xs.get("price6", pd.Series(index=xs.index, dtype=float)).notna()].game_id.nunique()),
                              "fd_rung": int(xs[(xs.book == "fanduel") & xs.get("price6", pd.Series(index=xs.index, dtype=float)).notna()].game_id.nunique()),
                              "either_rung": int(len(gp)),
                              "main_from_ladder_rows": int((xs.get("main_src") == "ladder").sum()),
                              "rung_not_exact_6": int((~np.isclose(gp.line6 - gp.main_line, 6)).sum()) if len(gp) else 0}
    rep["sample_accounting"] = dict(acct, by_group=sa)

    W, A, CT = R[R.W], R[R.ruleA], R[~R.ruleA]
    gW, gA, gC = game_price(W), game_price(A), game_price(CT)

    # 1 and 2: prices
    def by_book(x):
        o = {bk: price_stats(pd.Series(imp(x[(x.book == bk) & x.price6.notna()].price6.to_numpy()))) for bk in BOOKS}
        o["game_price"] = price_stats(game_price(x).be)
        return o
    rep["m1_W_price"] = by_book(W)
    rep["m2_control_price"] = by_book(CT)
    d = gW.be.mean() - gC.be.mean()
    se = (gW.be.var(ddof=1) / len(gW) + gC.be.var(ddof=1) / len(gC)) ** 0.5 if len(gW) > 1 and len(gC) > 1 else float("nan")
    rep["m2_W_minus_control_be"] = {"diff_mean_be": round(float(d), 4), "se": round(float(se), 4),
                                    "diff_median_be": round(float(gW.be.median() - gC.be.median()), 4)}
    # the main line's own price in W vs control (is the main under already dear in wind games?)
    rep["main_under_price"] = {"W": price_stats(pd.Series(imp(W[W.main_src == "close"].main_price.to_numpy()))),
                               "control": price_stats(pd.Series(imp(CT[CT.main_src == "close"].main_price.to_numpy())))}

    # 3: W record (seen seasons)
    rep["m3_W_record"] = {"all": record(gW), **{int(s): record(x) for s, x in gW.groupby("season")}}
    # 4: same games, main-line under and teaser leg
    rep["m4_same_games"] = {"main_under": {"all": main_under(W), **{int(s): main_under(x) for s, x in W.groupby("season")}},
                            "teaser_leg": {"all": teaser_leg(W), **{int(s): teaser_leg(x) for s, x in W.groupby("season")}}}
    # 5: rule A
    rep["m5_ruleA"] = {"price": by_book(A), "record": {"all": record(gA), **{int(s): record(x) for s, x in gA.groupby("season")}}}
    rep["control_record"] = {"all": record(gC), **{int(s): record(x) for s, x in gC.groupby("season")}}

    # reported only: other offsets in W games
    rep["offsets_W"] = {}
    for off in OFFSETS:
        y = game_price(W, off)
        rep["offsets_W"][off] = dict(price_stats(y.be) if len(y) else {"n": 0}, record=record(y) if len(y) else {"n": 0})

    be = rep["m1_W_price"]["game_price"].get("median_be")
    rep["gate"] = {"median_be_W_game_price": be,
                   "verdict": None if be is None else ("closed" if be >= TEASER_BE else "ryans_call" if be >= 0.71 else "forward_rule")}
    (OUT / "wind_alt_under_price_check.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
