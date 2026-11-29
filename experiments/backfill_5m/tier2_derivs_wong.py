"""T8 and T9 of claude/plan-tier2-nfl-midweek-derivs-2026-11-29.md (rules written before the data was opened).

    python experiments/backfill_5m/tier2_derivs_wong.py

T8  DraftKings/FanDuel team totals and first-half spreads and totals at the open (dopen), flagged
    when the price's EV against the board's own derivative curve (derivs.shop, source "line":
    Pinnacle's full-game line, re-centred on Pinnacle's derivative quote where it has one) is
    sheet.PRICE_MIN or more. Graded on the result; CLV = EV of the price at Pinnacle's no-vig
    derivative close carried to the bet's line. Bar: 30+ bets, return and CLV above 0 by 2 SE.
T9  Wong teaser legs (teaserlog's definition, at Pinnacle's closing spread) priced as DK/FD
    alternate spreads 6 points better at the close.
Writes experiments/out/tier2_derivs_wong.json.
"""
from __future__ import annotations
import itertools, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent)); sys.path.insert(0, str(HERE.parent))
from nflmodel import bets as NB, data as ND, derivs as DV, market as M, marketbackfill as MB, odds as O, sheet as S, teaserlog as T  # noqa: E402
import pinnacle_grade as PG  # noqa: E402

warnings.filterwarnings("ignore")
SEASONS = (2023, 2024, 2025)
RETAIL = PG.RETAIL
KEEP = ("Team total", "1H Spread", "1H Total")


def moment_quotes(season, games, names):
    """(open quotes, close quotes, close rows): full-game and derivative rows together, per game."""
    rows = pd.concat([MB.load("nfl", season), MB.load_kinds("nfl", season, ("dopen", "dclose"))], ignore_index=True)
    g = games[games.season == season][["game_id", "home_team", "away_team", "kickoff"]].copy()
    g["kickoff"] = pd.to_datetime(g["kickoff"], utc=True)
    want = dict(zip(g.game_id, g.kickoff.map(MB.open_time)))
    opens, closes = [], []
    for (kind, req), x in rows.groupby(["kind", "requested"]):
        m = M.match_games(x, g, "nfl", names); m = m[m.game_id.notna()]
        if kind in ("open", "dopen"):
            opens.append(m[m.game_id.map(want) == req])
        else:
            closes.append(m)
    cat = lambda p: pd.concat(p, ignore_index=True) if p else pd.DataFrame(columns=M.COLS + ["game_id"])
    return M.latest(cat(opens)), M.latest(cat(closes)), cat(closes)


def deriv_result(market, side, line, r):
    """+1/0/-1 for a derivative side at its shown line. r: game row with result, total, home_h1, away_h1."""
    if market == "Team total":
        team, ou = side.split("_")
        pts = (r.total + r.result) / 2 if team == "home" else (r.total - r.result) / 2
        v = pts - line if ou == "over" else line - pts
    elif pd.isna(r.home_h1):
        return None
    elif market == "1H Spread":
        v = ((r.home_h1 - r.away_h1) if side == "home" else (r.away_h1 - r.home_h1)) + line
    else:
        t = r.home_h1 + r.away_h1
        v = t - line if side == "over" else line - t
    return int(np.sign(v))


def close_ev(market, side, quote, gid, close_q, dist, hdist):
    """EV of the bet's price at Pinnacle's derivative close carried to the bet's line (nan if Pinnacle has none)."""
    c = (close_q.get(gid) or {}).get(M.SHARP) or {}
    row = PG._quote_row(gid, c)
    if row is None:
        return np.nan
    fake = {}
    if market == "Team total":
        team, ou = side.split("_")
        fake = {f"tt_{team}_line": quote["line"], f"tt_{team}_over_odds": quote["odds"], f"tt_{team}_under_odds": quote["odds"]}
        key = (gid, market, side)
    elif market == "1H Spread":
        L = -quote["line"] if side == "home" else quote["line"]
        fake = {"h1_spread_line": L, "h1_home_spread_odds": quote["odds"], "h1_away_spread_odds": quote["odds"]}
        key = (gid, market, side)
    else:
        fake = {"h1_total_line": quote["line"], "h1_over_odds": quote["odds"], "h1_under_odds": quote["odds"]}
        key = (gid, market, side)
    q = {gid: {M.SHARP: c, "_bet": fake}}
    out = DV.shop(pd.DataFrame([row]), dist, hdist, q, ["_bet"], source="line")
    got = out.get(key) or []
    return float(got[0]["ev_line"]) if got and got[0].get("ev_line") is not None else np.nan


def t8(games, half):
    bets = []
    for s in SEASONS:
        names = PG.League("nfl").team_names(s)
        open_q, close_q, _ = moment_quotes(s, games, names)
        dist, hdist = NB.fit_distribution(games, s), DV.fit_half(games, half, s)
        gs = games[(games.season == s)].merge(half[["game_id", "home_h1", "away_h1"]], on="game_id", how="left").set_index("game_id")
        for kind, q in (("open", open_q), ("close", close_q)):
            df = PG.anchor_rows(q)
            if df.empty:
                continue
            shopped = DV.shop(df, dist, hdist, q, RETAIL, source="line")
            for (gid, market, side), quotes in shopped.items():
                if market not in KEEP or gid not in gs.index or pd.isna(gs.loc[gid].result):
                    continue
                ok = [x for x in quotes if NB.FLAG_ODDS[0] <= x["odds"] <= NB.FLAG_ODDS[1] and x["ev"] >= S.PRICE_MIN]
                if not ok:
                    continue
                b = max(ok, key=lambda x: x["ev"])
                res = deriv_result(market, side, b["line"], gs.loc[gid])
                if res is None:
                    continue
                bets.append({"season": s, "kind": kind, "game_id": gid, "market": market, "side": side, "book": b["book"],
                             "line": b["line"], "odds": b["odds"], "claimed": b["ev"], "lined": b["ev_line"] is not None,
                             "res": res, "profit": PG._profit(res, b["odds"]),
                             "clv": close_ev(market, side, b, gid, close_q, dist, hdist) if kind == "open" else np.nan})
        print(f"T8 {s}: {len(open_q)} games at the open, {len(close_q)} at the close", flush=True)
    B = pd.DataFrame(bets)
    rep = {}
    for kind, x in B.groupby("kind"):
        rep[kind] = {}
        for name, y in [("all", x), *x.groupby("market")]:
            r = PG.record(y)
            r["by_season"] = {int(s): PG.record(z) for s, z in y.groupby("season")}
            r["pinnacle_quotes_it"] = PG.record(y[y.lined]); r["curve_only"] = PG.record(y[~y.lined])
            r["by_book"] = {bk: PG.record(z) for bk, z in y.groupby("book")}
            if kind == "open":
                r["passes_bar"] = bool(r["n"] >= 30 and r["return"] - 2 * r["return_se"] > 0 and r.get("clv") is not None
                                       and r["clv"] - 2 * (r["clv_se"] or np.inf) > 0)
            rep[kind][name] = r
    return rep, B


def t9(games):
    legs = []
    for s in SEASONS:
        names = PG.League("nfl").team_names(s)
        _, close_q, close_rows = moment_quotes(s, games, names)
        alts = close_rows[(close_rows.market == "alternate_spreads") & close_rows.book.isin(RETAIL)]
        alts = alts.sort_values("snapshot").groupby(["game_id", "book", "side", "line"]).tail(1)
        gs = games[games.season == s].set_index("game_id")
        for gid, books in close_q.items():
            c = books.get(M.SHARP) or {}
            if "spread_line" not in c or gid not in gs.index or pd.isna(gs.loc[gid].result):
                continue
            g = gs.loc[gid]
            for side in ("home", "away"):
                own = T._own(c["spread_line"], side)
                kind = T.kind_of(own)
                if kind is None:
                    continue
                teased = own + T.TEASE
                margin = g.result if side == "home" else -g.result
                res = int(np.sign(margin + teased))
                a = alts[(alts.game_id == gid) & (alts.side == side) & (np.isclose(alts.line, teased))]
                price = float(a.loc[a.price.map(lambda p: O.american_to_decimal(p)).idxmax(), "price"]) if len(a) else np.nan
                legs.append({"season": s, "week": int(g.week), "game_id": gid, "side": side, "kind": kind, "own": own,
                             "total_ok": bool(c.get("total_line", 0) <= T.MAX_TOTAL), "res": res, "alt_price": price,
                             "profit": PG._profit(res, price) if pd.notna(price) else np.nan})
    L = pd.DataFrame(legs)
    def leg_rec(x):
        p = x.dropna(subset=["alt_price"])
        dec = p.alt_price.map(O.american_to_decimal)
        return {"legs": int(len(x)), "cleared": round(float((x.res > 0).mean()), 4) if len(x) else None,
                "priced": int(len(p)), "avg_alt_price_decimal": round(float(dec.mean()), 4) if len(p) else None,
                "alt_breakeven": round(float((1 / dec).mean()), 4) if len(p) else None,
                "cleared_priced": round(float((p.res > 0).mean()), 4) if len(p) else None,
                "single_return": round(float(p.profit.mean()), 4) if len(p) else None,
                "single_return_se": round(PG._se(p.profit, p.game_id), 4) if len(p) > 1 else None}
    def pairs(x):
        p = x.dropna(subset=["alt_price"]); rows = []
        for (s, w), y in p.groupby(["season", "week"]):
            for a, b in itertools.combinations(y.itertuples(), 2):
                if a.game_id == b.game_id:
                    continue
                win = a.res > 0 and b.res > 0
                push = (a.res == 0 or b.res == 0) and a.res >= 0 and b.res >= 0
                da, db = O.american_to_decimal(a.alt_price), O.american_to_decimal(b.alt_price)
                rows.append({"wk": f"{s}_{w}", "alt": (da * db - 1) if win else (0.0 if push else -1.0),
                             "teaser": (100 / 120) if win else (0.0 if push else -1.0), "alt_dec": da * db})
        P = pd.DataFrame(rows)
        if P.empty:
            return {"pairs": 0}
        return {"pairs": int(len(P)), "weeks": int(P.wk.nunique()), "avg_alt_parlay_decimal": round(float(P.alt_dec.mean()), 4),
                "teaser_decimal": round(1 + 100 / 120, 4),
                "alt_parlay_return": round(float(P.alt.mean()), 4), "alt_parlay_se": round(PG._se(P.alt, P.wk), 4),
                "teaser_minus120_return": round(float(P.teaser.mean()), 4), "teaser_se": round(PG._se(P.teaser, P.wk), 4)}
    rep = {}
    for name, x in (("all_in_range", L), ("qualifies_total_49.5_or_less", L[L.total_ok])):
        rep[name] = {"legs": leg_rec(x), "dogs": leg_rec(x[x.kind == "dog"]), "favs": leg_rec(x[x.kind == "fav"]),
                     "by_season": {int(s): leg_rec(y) for s, y in x.groupby("season")}, "pairs_same_week": pairs(x)}
    return rep, L


if __name__ == "__main__":
    games = PG.League("nfl").games()
    half = ND.load_half_scores(verbose=False)
    r8, B = t8(games, half)
    r9, L = t9(games)
    out = HERE.parent / "out"; out.mkdir(exist_ok=True)
    (out / "tier2_derivs_wong.json").write_text(json.dumps({"T8": r8, "T9": r9}, indent=1, default=float))
    B.to_csv(out / "tier2_deriv_bets.csv", index=False); L.to_csv(out / "tier2_wong_legs.csv", index=False)
    print(json.dumps({"T8": r8, "T9": r9}, indent=1, default=float))
