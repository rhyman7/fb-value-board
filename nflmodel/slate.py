"""The live slate: projections and priced bets for games not yet played."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import alts as ALT
from . import config as C
from . import bets as B
from . import derivs as DV
from . import market as MK
from . import odds as O
from . import sheet as SH

LINE_COLS = ["spread_line", "home_spread_odds", "away_spread_odds", "total_line", "over_odds", "under_odds",
             "home_moneyline", "away_moneyline"]


def _wet(g) -> dict | None:
    """The rain and snow forecast for the game window when it makes a wet game (weather.WET_RAIN):
    shown on the board and logged, never a bet until graded on forecasts (FEATURES.md, "Rain and snow")."""
    from .weather import WET_RAIN, WET_SNOW
    rain, snow = getattr(g, "precip_fc", None), getattr(g, "snow_fc", None)
    rain = None if rain is None or pd.isna(rain) else float(rain)
    snow = None if snow is None or pd.isna(snow) else float(snow)
    if (rain or 0) >= WET_RAIN or (snow or 0) > WET_SNOW:
        return {"rain_mm": round(rain or 0, 1), "snow_cm": round(snow or 0, 1)}
    return None


def apply_book_lines(df: pd.DataFrame, path=None) -> tuple[pd.DataFrame, int]:
    """Price bets at your own book's numbers, if lines.csv is present.

    The projection stays anchored to the consensus line; only the prices the
    bets are graded against change. This is how a soft or stale number at one
    book shows up as value.
    """
    path = path or C.ROOT / "lines.csv"
    if not path.exists():
        return df, 0
    book = pd.read_csv(path).set_index("game_id")
    df = df.copy()
    hit = df.game_id.isin(book.index)
    for col in LINE_COLS:
        if col in book:
            vals = df.game_id.map(book[col])
            df[col] = vals.where(vals.notna(), df[col])
    return df, int(hit.sum())


HISTORY_COLS = ["game_id", "seen", "spread_line", "total_line", "home_moneyline", "away_moneyline"]


def track_lines(up: pd.DataFrame, path=None) -> dict:
    """Record each game's line the first time it is seen and whenever it moves.

    The data source only carries the current line, so the history is built up by
    this file, one run at a time. Returns the first tracked line for each game.
    """
    path = path or C.DATA / "line_history.csv"
    hist = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=HISTORY_COLS)
    last = hist.groupby("game_id").tail(1).set_index("game_id") if len(hist) else hist.set_index("game_id")
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    new = []
    for g in up.itertuples(index=False):
        cur = [float(getattr(g, c)) if pd.notna(getattr(g, c)) else np.nan for c in HISTORY_COLS[2:]]
        if g.game_id in last.index:
            old = last.loc[g.game_id, HISTORY_COLS[2:]].astype(float).to_numpy()
            if np.allclose(old, cur, equal_nan=True):
                continue
        new.append([g.game_id, now] + cur)
    if new:
        hist = pd.concat([hist, pd.DataFrame(new, columns=HISTORY_COLS)], ignore_index=True)
        hist.to_csv(path, index=False)
    first = hist.groupby("game_id").head(1).set_index("game_id")
    moves = hist.groupby("game_id").size()
    return {gid: {"seen": str(r.seen)[:10], "spread": float(r.spread_line), "total": float(r.total_line), "moves": int(moves[gid]) - 1}
            for gid, r in first.iterrows()}


def _kick(gameday, gametime) -> str:
    """Kickoff as a UTC ISO stamp (archive.kickoff), for the page's countdown."""
    from .archive import kickoff
    return kickoff(gameday, gametime).strftime("%Y-%m-%dT%H:%MZ")


def fair_american(p: float) -> int | None:
    """The price at which a bet with win probability p breaks even."""
    if not 0 < p < 1:
        return None
    return int(round(-100 * p / (1 - p))) if p >= 0.5 else int(round(100 * (1 - p) / p))


WIND_LO, WIND_HI = 10.0, 20.0   # mph band where closing totals have run high (backtest.wind_report)


def _opt(v, nd: int = 1):
    """A number rounded to nd places, or None when blank (forecast gusts and direction)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else (int(round(f)) if nd == 0 else round(f, nd))


def with_market(up: pd.DataFrame, quotes: dict) -> pd.DataFrame:
    """Anchor each game to the sharp book's line and prices where it quotes the game, and
    re-blend the projection to that anchor: proj = anchor + w x (model - anchor). Games the
    sharp book does not quote keep their consensus line. Adds `anchor` (pinnacle/consensus)."""
    up, src = MK.anchor(up, quotes)
    up["anchor"] = src
    for what, line in (("margin", "spread_line"), ("total", "total_line")):
        ok = up[line].notna() & up[f"w_{what}"].notna()
        up.loc[ok, f"proj_{what}"] = up.loc[ok, line] + up.loc[ok, f"w_{what}"] * (up.loc[ok, f"model_{what}"] - up.loc[ok, line])
    # College market-residual margin (cfbmodel config.STACK_MARGIN): the stacked fit at the anchor's
    # line, not the single weight. Until Dec 3, 2026 this function re-blended every Pinnacle-anchored
    # college game with the weight, undoing the stack there. The NFL frame has no stack columns.
    if "stack_base" in up and "stack_c_line" in up:
        st = up["spread_line"].notna() & up["stack_base"].notna() & up["stack_c_line"].notna()
        up.loc[st, "proj_margin"] = (up.loc[st, "spread_line"] + up.loc[st, "stack_base"]
                                     + up.loc[st, "stack_c_line"] * up.loc[st, "spread_line"])
    return up


def bet_books(shopped: dict, gid, market: str, side: str) -> dict:
    """The per-book quotes for one side, with the best price and whether any beats the sharp line.

    Only Ryan's books (bets.BET_BOOKS: DraftKings, FanDuel, Kalshi) can be `best` or
    `beats_sharp` (H-D1, Dec 13, 2026). Every quote stays in `books`; when a book he does not
    bet (BetMGM) beats the sharp line and none of his does, it is kept as `other_beats`
    {book, ev_line} for the record (sheet.annotate marks the side tracked, untiered)."""
    q = shopped.get((gid, market, side)) or []
    if not q:
        return {}
    mine_now = B.bet_books()
    mine = [x for x in q if x.get("mine", x["book"] in mine_now)]
    top = mine[0] if mine else None
    lined = [x for x in mine if x.get("ev_line") is not None]
    by_line = max(lined, key=lambda x: x["ev_line"]) if lined else None
    beats = by_line["book"] if by_line and by_line["ev_line"] > 0 else None
    other = [x for x in q if x not in mine and x.get("ev_line") is not None and x["ev_line"] > 0]
    ob = max(other, key=lambda x: x["ev_line"]) if other and not beats else None
    return {"books": q, "best": top["book"] if top else None, "best_odds": top["odds"] if top else None,
            "best_line": top["line"] if top else None, "best_ev": top["ev"] if top else None,
            "beats_sharp": beats, "sharp_ev": by_line["ev_line"] if by_line else None,
            "other_beats": {"book": ob["book"], "ev_line": ob["ev_line"]} if ob else None}


def shown_stake(b: dict) -> float:
    """The stake the page shows for a side: the best book's when its EV beats the anchor's, else the anchor's."""
    if b.get("books") and b.get("best_ev") is not None and b["best_ev"] >= b["ev"]:
        q = next((x for x in b["books"] if x["book"] == b["best"]), None)
        return float(q["stake"]) if q else float(b["stake"])
    return float(b["stake"])


def cap_game(bets: list[dict], cap: float = C.MAX_GAME_STAKE) -> dict:
    """Not used by the boards since fix H8b (Dec 14, 2026): sheet.cap_games caps each game after the
    bucket stakes and the stake filters. Kept for its test. Scale a game's stakes down together when the sides it flags add up to more than `cap`
    of bankroll (what the props do per game, propmarket.flag). Every stake in the game, at
    the anchor and at each book, is multiplied by the same factor. Returns
    {"game_stake": the sum before the cap, "stake_scale": the factor (1 when under the cap)}."""
    total = sum(shown_stake(b) for b in bets)
    scale = 1.0 if total <= cap or total <= 0 else cap / total
    if scale < 1.0:
        for b in bets:
            b["stake"] = round(b["stake"] * scale, 4)
            for q in b.get("books") or []:
                q["stake"] = round(q["stake"] * scale, 4)
    return {"game_stake": round(total, 4), "stake_scale": round(scale, 4)}


def build(frame: pd.DataFrame, dist: dict, engine, builder=None, records: dict | None = None, openers: pd.DataFrame | None = None,
          quotes: dict | None = None, haircut: float = 1.0, hdist: dict | None = None) -> dict:
    """quotes: nflmodel/market.quotes_for(...) for this frame's unplayed games, or None.
    haircut: the share of claimed edge the stakes are sized from (backtest.edge_haircut; 1 = none).
    hdist: the first-half curve (derivs.fit_half), or None for team totals only."""
    quotes = quotes or {"latest": {}, "first": {}, "path": {}}
    cand = frame[~frame.played].copy()
    sharp = {gid for gid, q in quotes["latest"].items() if MK.SHARP in q and "spread_line" in q[MK.SHARP] and "total_line" in q[MK.SHARP]}
    # games with a consensus line, plus any the sharp book already quotes (the week's openers)
    up = cand[(cand.spread_line.notna() & cand.total_line.notna()) | cand.game_id.isin(sharp)].copy()
    if up.empty:
        return {"weeks": [], "games": [], "book_lines": 0}
    opened = track_lines(up[up.spread_line.notna() & up.total_line.notna()])
    up = with_market(up, quotes["latest"])
    true_open = dict(zip(openers.game_id, openers.open_spread)) if openers is not None and len(openers) else {}
    records = records or {}
    priced, n_book = apply_book_lines(up)
    adj = B.price_games(priced, dist, "proj", haircut=haircut)
    raw = B.price_games(priced, dist, "model")
    shopped = B.shop(priced, dist, quotes["latest"], MK.RETAIL, "proj", haircut=haircut)
    key = ["game_id", "market", "side"]
    b = adj.merge(raw[key + ["model_prob", "ev"]].rename(columns={"model_prob": "raw_prob", "ev": "raw_ev"}), on=key)
    priced_alts = ALT.price(priced, dist)          # alternate lines and teaser legs off the curve
    # derivatives: team totals and first-half lines at every book, off the same curves (derivs.py)
    derivs = DV.entries(priced, DV.shop(priced, dist, hdist, quotes["latest"], MK.RETAIL + [MK.SHARP], "proj", haircut=haircut))
    ladders = DV.ladder(priced, dist, hdist, quotes["latest"])     # the market's chance at every derivative line, for the boost pricer (I26)

    games = []
    for g in up.sort_values(["week", "gameday", "gametime", "game_id"]).itertuples(index=False):
        gb = b[b.game_id == g.game_id]
        ml = gb[gb.market == "Moneyline"].set_index("side")
        bets = []
        for r in gb.itertuples(index=False):
            bets.append({
                "market": r.market, "side": r.side, "pick": r.pick, "odds": int(r.odds),
                "prob": round(r.model_prob, 4), "raw_prob": round(r.raw_prob, 4), "market_prob": round(r.market_prob, 4),
                "breakeven": round(r.breakeven, 4), "edge": round(r.edge, 4), "ev": round(r.ev, 4), "raw_ev": round(r.raw_ev, 4),
                "ev_rec": None if pd.isna(getattr(r, "ev_rec", float("nan"))) else round(float(r.ev_rec), 4),   # record-adjusted EV (bets.price_games)
                "fair": fair_american(r.model_prob), "stake": round(r.stake, 4),
                **bet_books(shopped, g.game_id, r.market, r.side),
            })
        dv = derivs.get(g.game_id, [])
        lad = ladders.get(g.game_id)
        # the game cap runs later, on the final stakes (sheet.cap_games, fix H8b): written there
        capped = {"game_stake": 0.0, "stake_scale": 1.0}

        def qb(side):
            qid = getattr(g, f"{side}_qb_id")
            name = getattr(g, f"{side}_qb_name")
            if not isinstance(name, str):
                name = engine.q_name.get(qid, "Unknown")
            return {"name": name, "value": round(float(getattr(g, f"{side}_qb_val")), 3),
                    "delta": round(float(getattr(g, f"{side}_qb_delta")), 3)}

        when = pd.Timestamp(g.gameday)
        games.append({
            "id": g.game_id, "week": int(g.week), "final_week": bool(getattr(g, "final_week", False) or False), "date": when.strftime("%a %b %-d"),
            "time": g.gametime if isinstance(g.gametime, str) else "",
            "kickoff": _kick(g.gameday, g.gametime),
            "away": g.away_team, "home": g.home_team, "neutral": bool(g.neutral),
            "away_name": C.TEAM_NAMES.get(g.away_team, g.away_team), "home_name": C.TEAM_NAMES.get(g.home_team, g.home_team),
            "away_record": records.get(g.away_team, "0-0"), "home_record": records.get(g.home_team, "0-0"),
            "early": bool(getattr(g, "early", False)), "weight": round(float(g.w_margin), 3),
            "open": opened.get(g.game_id),
            "opening_spread": float(true_open[g.game_id]) if g.game_id in true_open else None,
            "anchor": getattr(g, "anchor", "consensus"),
            "sharp_open": quotes["first"].get(g.game_id),
            "sharp_path": (quotes.get("path") or {}).get(g.game_id),
            "books": {bk: {k: v for k, v in q.items() if k != "away_spread_point"} for bk, q in (quotes["latest"].get(g.game_id) or {}).items()},
            "detail": builder.detail(g) if builder is not None else None,
            "roof": g.roof if isinstance(g.roof, str) else "unknown",
            "wet": _wet(g),
            "wind": ({"mph": round(float(g.wind), 1), "source": g.wind_source,
                      "under_angle": bool(WIND_LO <= g.wind < WIND_HI),
                      "gust": _opt(getattr(g, "wind_gust", None)), "dir": _opt(getattr(g, "wind_dir", None), 0)}
                     if getattr(g, "wind_known", 0) and getattr(g, "wind_source", "") else None),
            "away_qb": qb("away"), "home_qb": qb("home"),
            "market": {"spread": float(g.spread_line), "total": float(g.total_line)},
            "model": {"margin": round(float(g.model_margin), 2), "total": round(float(g.model_total), 2)},
            "proj": {"margin": round(float(g.proj_margin), 2), "total": round(float(g.proj_total), 2)},
            "win": {"adj": round(float(ml.loc["home", "model_prob"]), 4) if "home" in ml.index else None,
                    "raw": round(float(ml.loc["home", "raw_prob"]), 4) if "home" in ml.index else None,
                    "market": round(float(ml.loc["home", "market_prob"]), 4) if "home" in ml.index else None},
            "bets": bets, "dladder": lad, "derivs": dv, **capped, **priced_alts.get(g.game_id, {}),
        })
        SH.annotate(games[-1], "nfl")              # tier, gap, opener gap, line move and why, per bet (and derivative side)
    return {"weeks": sorted({g["week"] for g in games}), "games": games, "book_lines": n_book,
            "market_as_of": MK.as_of(quotes["latest"])}


def season_records(games: pd.DataFrame, season: int) -> dict:
    rec = {}
    for g in games[(games.season == season) & games.played].itertuples(index=False):
        for team, diff in ((g.home_team, g.result), (g.away_team, -g.result)):
            w, l, d = rec.get(team, (0, 0, 0))
            rec[team] = (w + (diff > 0), l + (diff < 0), d + (diff == 0))
    return {t: "-".join(str(int(v)) for v in (r if r[2] else r[:2])) for t, r in rec.items()}


def ratings_table(engine, r: dict, coefs: dict, games: pd.DataFrame, frame: pd.DataFrame, season: int) -> list[dict]:
    """Team ratings in points per game versus an average team, plus the pieces."""
    t = engine.table(r)
    pass_share = 0.58   # share of plays that are dropbacks, for a blended per-play number
    t["off_epa"] = pass_share * t.pass_off + (1 - pass_share) * t.rush_off
    t["def_epa"] = pass_share * t.pass_def + (1 - pass_share) * t.rush_def
    # the rated metrics the margin model uses (turnover-free pass and rush, success rate, points; Nov 2026)
    stats = sum(coefs[f"d_{m}"] * (t[f"{m}_off"] - t[f"{m}_def"]) for m in engine.metrics if f"d_{m}" in coefs)

    # Each team's quarterback for its next game (falls back to last week's starter).
    up = frame[~frame.played].sort_values("order")
    nxt = {}
    for g in up.itertuples(index=False):
        for side, team in (("home", g.home_team), ("away", g.away_team)):
            if team not in nxt:
                name = getattr(g, f"{side}_qb_name")
                qid = getattr(g, f"{side}_qb_id")
                nxt[team] = (name if isinstance(name, str) else engine.q_name.get(qid, "Unknown"),
                             float(getattr(g, f"{side}_qb_val")), float(getattr(g, f"{side}_qb_delta")))
    t["qb"] = [nxt.get(x, (q, np.nan, 0.0))[0] for x, q in zip(t.team, t.qb)]
    t["qb_val"] = [nxt.get(x, (None, r["qb"].get(i, C.QB_REPLACEMENT), 0.0))[1] for x, i in zip(t.team, t.qb_id)]
    t["qb_adj"] = [nxt.get(x, (None, None, 0.0))[2] for x in t.team] 
    t["qb_adj"] = t["qb_adj"] * coefs["d_qb"]
    t["stats"] = stats
    t["market"] = coefs["d_mkt"] * t["mkt"]
    t["rating"] = t["stats"] + t["market"] + t["qb_adj"]
    t["rating"] -= t["rating"].mean()

    rec = season_records(games, season)
    t = t.sort_values("rating", ascending=False).reset_index(drop=True)
    return [{
        "rank": i + 1, "team": x.team,
        "name": C.TEAM_NAMES.get(x.team, x.team), "record": rec.get(x.team, "0-0"),
        "rating": round(x.rating, 2), "market_rating": round(x.mkt, 2),
        "off_epa": round(x.off_epa, 3), "def_epa": round(x.def_epa, 3),
        "pass_off": round(x.pass_off, 3), "rush_off": round(x.rush_off, 3),
        "pass_def": round(x.pass_def, 3), "rush_def": round(x.rush_def, 3),
        "pts_off": round(x.pts_off, 2), "pts_def": round(x.pts_def, 2),
        "qb": x.qb, "qb_val": None if pd.isna(x.qb_val) else round(x.qb_val, 3),
    } for i, x in enumerate(t.itertuples(index=False))]
