"""Blind replay, program 2 of 3: the picker. BACKTEST, never the live record.

Reads one bundle and nothing else (blind_replay_lib.lock_files stops any other data file), rates the
teams, and writes every pick the Picks record tracks would have published at that Monday's prices.

    python experiments/blind_replay_pick.py <nfl|cfb> <season> [--mode real]
"""
from __future__ import annotations

import argparse
import json
import pickle
import warnings

import blind_replay_lib as B
from blind_replay_lib import WORK, RETAIL, ERR, ERR_ML, HOLD, np, pd

warnings.filterwarnings("ignore")
from nflmodel import bets as NB, config as NC, odds as O, recommended as R, sheet as SH  # noqa: E402

SIDES = (("Spread", "home", "spread_line", "home_spread_odds"), ("Spread", "away", "spread_line", "away_spread_odds"),
         ("Total", "over", "total_line", "over_odds"), ("Total", "under", "total_line", "under_odds"),
         ("Moneyline", "home", None, "home_moneyline"), ("Moneyline", "away", None, "away_moneyline"))
OTHER = {"home_spread_odds": "away_spread_odds", "away_spread_odds": "home_spread_odds", "over_odds": "under_odds", "under_odds": "over_odds",
         "home_moneyline": "away_moneyline", "away_moneyline": "home_moneyline"}


class Cached:
    """The engine for one snapshot: past seasons' rows from the season-start run, new rows from now."""

    def __init__(self, engine, past_rows):
        self.e, self.past = engine, past_rows

    def features(self, g, verbose=False):
        new = self.e.features(g[~g.game_id.isin(self.past.game_id)])
        return pd.concat([self.past[self.past.game_id.isin(g.game_id)], new], ignore_index=True)


def blind(g):
    return g.assign(home_qb_id=np.nan, away_qb_id=np.nan, wind=np.nan)


def engine(lg, x, prior):
    if lg == "nfl":
        from nflmodel.features_ext import PRODUCTION_METRICS, ExtRatingEngine
        return ExtRatingEngine(x["tg"], x["qb"], x["te"], x["qe"], extra_metrics=PRODUCTION_METRICS, games=x["games"], qb_prior_model=prior)
    from cfbmodel import extra
    from cfbmodel.ratings import CFBRatingEngine
    return CFBRatingEngine(x["tg"], x["qb"], games=x["games"], extra=extra.rated_inputs(x["plays"], x["drives"]))


def pffret(f, tv):
    h = f[["season", "home_team"]].merge(tv.rename(columns={"team": "home_team", "ret": "v"}), on=["season", "home_team"], how="left")["v"].to_numpy()
    a = f[["season", "away_team"]].merge(tv.rename(columns={"team": "away_team", "ret": "v"}), on=["season", "away_team"], how="left")["v"].to_numpy()
    fill = float(np.nanmedian(np.concatenate([h, a])))
    return f.assign(d_pffret=np.nan_to_num(h, nan=fill) - np.nan_to_num(a, nan=fill))


def quote_ok(lg, q, book, market, price_key, line_key):
    """(kept, checked): the clear-error filter of the plan."""
    b, ref = q[book], None
    for r in ("pinnacle", *[x for x in RETAIL if x != book]):
        if r in q and q[r].get(line_key or price_key) is not None:
            ref = q[r]; break
    a, o = b.get(price_key), b.get(OTHER[price_key])
    if a is not None and o is not None:
        h = float(O.implied_prob(a) + O.implied_prob(o))
        if not HOLD[0] <= h <= HOLD[1]:
            return False, True
    if ref is None:
        return True, False
    if line_key:
        return abs(b[line_key] - ref[line_key]) <= ERR[lg][0 if market == "Spread" else 1], True
    return abs(float(O.implied_prob(a)) - float(O.implied_prob(ref[price_key]))) <= ERR_ML, True


def board(lg, wk, frame, dist, shop, use_filter, drops):
    """Each game in the shape nflmodel.recommended reads, so the live rule code makes the picks."""
    f = frame.set_index("game_id")
    q0 = wk["quotes"]
    anchors = []
    for gid in wk["target"].game_id:
        p = q0.get(gid, {}).get("pinnacle") or {}
        if all(k in p for k in ("spread_line", "total_line", "home_spread_odds", "away_spread_odds", "over_odds", "under_odds")):
            anchors.append({"game_id": gid, **{k: p.get(k, np.nan) for k in ("spread_line", "total_line", "home_spread_odds", "away_spread_odds",
                                                                          "over_odds", "under_odds", "home_moneyline", "away_moneyline")}})
    evl = {}
    if anchors:
        for key, qs in shop(pd.DataFrame(anchors), dist, q0).items():
            for x in qs:
                evl[(*key, x["book"])] = x["ev_line"]
    games = []
    for t in wk["target"].itertuples():
        q = q0.get(t.game_id) or {}
        if t.game_id not in f.index or not any(b in q for b in RETAIL):
            continue
        m = {"margin": float(f.at[t.game_id, "model_margin"]), "total": float(f.at[t.game_id, "model_total"])}
        if not np.isfinite(m["margin"]):
            continue
        pin = q.get("pinnacle") or {}
        avg = lambda k: (lambda v: float(np.mean(v)) if v else None)([q[b][k] for b in RETAIL if b in q and k in q[b]])
        mk = {"spread": pin.get("spread_line", avg("spread_line")), "total": pin.get("total_line", avg("total_line"))}
        g = {"id": t.game_id, "game_id": t.game_id, "home": t.home_team, "away": t.away_team, "week": 20 if lg == "cfb" and getattr(t, "postseason", 0) == 1 else int(t.week), "model": m, "market": mk,
             "anchor": "pinnacle" if any(a["game_id"] == t.game_id for a in anchors) else "consensus",
             "final_week": bool(f.at[t.game_id, "final_week"]) if "final_week" in f else False, "bets": [], "pending": bool(t.pending),
             "kickoff": t.kickoff, "season": int(t.season)}
        op, src = {}, {}
        for k, c in (("spread", "open_spread"), ("total", "open_total")):
            v = getattr(t, c, np.nan)
            if v is not None and np.isfinite(v):
                op[k], src[k] = float(v), "data"
            elif f"{k}_line" in pin:
                op[k], src[k] = float(pin[f"{k}_line"]), "pinnacle_monday"
            else:
                op[k], src[k] = mk[k], "books_monday"
        g["op"], g["op_src"] = op, src
        g["opening_spread"], g["opening_total"] = op["spread"], op["total"]
        for market, side, lk, pk in SIDES:
            s = SH._sgn(side)
            key = "total" if market == "Total" else "spread"
            num = m["total" if market == "Total" else "margin"]
            books = []
            for b in RETAIL:
                d = q.get(b) or {}
                if d.get(pk) is None or (lk and d.get(lk) is None):
                    continue
                ok, chk = quote_ok(lg, q, b, market, pk, lk)
                drops["prices"] += 1; drops["unchecked"] += not chk; drops["error"] += not ok
                if use_filter and not ok:
                    continue
                line = None if not lk else (-d[lk] if side == "home" else d[lk]) if market == "Spread" else d[lk]
                books.append({"book": b, "line": None if line is None else float(line), "odds": float(d[pk]), "odds_net": float(d[pk]),
                              "ev_line": evl.get((t.game_id, market, side, b))})
            if not books:
                continue
            g["bets"].append({"market": market, "side": side, "books": books, "pick": side,
                              "gap": round(s * (num - mk[key]), 2) if mk[key] is not None else None,
                              "opener_gap": round(s * (num - op[key]), 2) if op[key] is not None and market != "Moneyline" else None})
        games.append(g)
    return games


def best_price(bk):
    return max(bk, key=lambda q: (q["line"] if q["line"] is not None else 0, R._dec(q["odds"])))


def picks_for(lg, games, T):
    out = []

    def add(variant, track, g, b, q, model=None):
        out.append({"variant": variant, "track": track, "league": lg, "season": g["season"], "week": g["week"], "at": str(T), "game_id": str(g["id"]),
                    "kickoff": str(g["kickoff"]), "label": f"{g['away']} at {g['home']}", "market": b["market"], "side": b["side"], "book": q["book"],
                    "line": q["line"], "odds": q["odds"], "ev_line": q.get("ev_line"), "gap": b.get("gap"), "opener_gap": b.get("opener_gap"),
                    "opener_src": g["op_src"]["total" if b["market"] == "Total" else "spread"], "model": None if model is None else round(model, 3),
                    "pending": g["pending"], "legs": None})
    for g in games:
        def one(found, variant):                       # one pick per game and market per track, the first found
            seen = set()
            for tr, b, q, m in found:
                if (tr, b["market"]) not in seen:
                    seen.add((tr, b["market"])); add(variant, tr, g, b, q, m)
        one(R.opener_picks(g, lg), "rule")
        if lg == "nfl":
            one(R.price_picks(g), "rule")
        gb = {**g, "bets": [{**b, "opener_gap": 99.0 if b["market"] != "Moneyline" else None} for b in g["bets"]]}
        one(R.opener_picks(gb, lg), "monday_only")      # the opener condition off: the Monday price alone
        # without the model
        if lg == "nfl" and SH.sharp_anchored(g):
            c = [(b, q) for b in g["bets"] for q in b["books"] if q["ev_line"] is not None and q["ev_line"] >= SH.PRICE_MIN]
            for mk in ("Spread", "Total", "Moneyline"):
                x = [z for z in c if z[0]["market"] == mk]
                if x:
                    b, q = max(x, key=lambda z: z[1]["ev_line"]); add("no_model", "nfl_price_agree", g, b, q)
        for mk, key, tr in (("Spread", "spread", f"{lg}_spread_open"), ("Total", "total", "cfb_total_open")):
            if (mk == "Total" and lg == "nfl") or g["op_src"][key] != "data" or g["market"][key] is None:
                continue
            if mk == "Spread" and ((lg == "cfb" and g["week"] < R.CFB_FROM_WEEK) or (lg == "nfl" and g["final_week"])):
                continue
            mv = g["market"][key] - g["op"][key]
            if abs(mv) < 0.5:
                continue
            side = (("home" if mv > 0 else "away") if mk == "Spread" else ("over" if mv > 0 else "under"))
            b = next((b for b in g["bets"] if b["market"] == mk and b["side"] == side), None)
            bk = [q for q in (b["books"] if b else []) if R._dec(q["odds"]) >= R._dec(R.OPEN_PRICE_MIN)]
            if bk:
                sgn = -1 if side == "over" else 1
                add("no_model", tr, g, b, max(bk, key=lambda q: (sgn * q["line"], R._dec(q["odds"]))))
    if lg == "nfl":
        live = [(pd.Timestamp(g["kickoff"]), g) for g in games]
        for r in R._teasers(live, pd.DataFrame(columns=R.COLS), games[0]["season"] if games else 0, str(T), "replay"):
            legs = json.loads(r["legs"]); by = {g["id"]: g for g in games}
            out.append({"variant": "rule", "track": "nfl_wong_teaser", "league": lg, "season": r["season"], "week": r["week"], "at": str(T),
                        "game_id": r["game_id"], "kickoff": r["kickoff"], "label": r["label"], "market": "Teaser", "side": "pair", "book": r["book"],
                        "line": None, "odds": r["odds"], "ev_line": None, "gap": None, "opener_gap": None, "opener_src": None, "model": None,
                        "pending": any(by[x["game_id"]]["pending"] for x in legs), "legs": r["legs"]})
    return out


def run(b: dict) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    lg, season = b["league"], b["season"]
    if lg == "nfl":
        from nflmodel import model
        shop = lambda df, d, q: NB.shop(df, d, q, list(RETAIL), source="line")
        dist = NB.fit_distribution(b["past"]["games"], season)
        arms = ("on", "off")
    else:
        from cfbmodel import bets as CB, model
        shop = lambda df, d, q: CB.shop(df, d, q, list(RETAIL), source="line")
        dist = CB.fit_distribution(b["past"]["games"], season)
        arms = ("on", "off")
    past = b["past"]
    first = (model.C.FIRST_MODEL_SEASON)
    pg = past["games"][past["games"].season >= first]
    if lg == "cfb":
        pg = pg[pg.fbs_game == 1]
    past_rows = {}
    for arm in (arms if lg == "nfl" else ("on",)):
        past_rows[arm] = engine(lg, past, b.get("prior_past") if arm == "on" else None).features(blind(pg))
    rows, numbers, drops = [], [], {"prices": 0, "unchecked": 0, "error": 0, "stale_rows": 0, "price_rows": 0}
    keep = {"game_id"}
    for wk in b["weeks"]:
        drops["stale_rows"] += wk["info"]["stale_rows"]; drops["price_rows"] += wk["info"]["rows"]
        x = {k: pd.concat([past[k], wk["done"][k]], ignore_index=True) for k in past if k != "defenders"}
        allg = pd.concat([x["games"], wk["target"].drop(columns=["pending"])], ignore_index=True)
        allg["played"] = allg["played"].astype(bool)
        cur = allg[(allg.season < season) | allg.game_id.isin(set(wk["target"].game_id))]
        base = None
        for arm in arms:
            if lg == "nfl":
                e = Cached(engine(lg, x, wk["prior"] if arm == "on" else None), past_rows[arm])
                fr = model.build_frame(blind(cur), e)
            else:
                if base is None:
                    e = Cached(engine(lg, x, None), past_rows["on"])
                    base = model.build_frame(blind(cur), e, inputs={"defenders": pd.concat([past["defenders"], wk["defenders"]], ignore_index=True),
                                                                    "coach": pd.concat([b["coach_past"], wk["coach"]]).drop_duplicates("game_id", keep="last")})
                fr = pffret(base, b["pffret"]) if arm == "on" else base.assign(d_pffret=0.0)
            fr = fr[(fr.season == season) | fr.played]
            fr, _ = model.walk_forward(fr[(fr.season < season) | fr.game_id.isin(set(wk["target"].game_id))])
            fr = fr[fr.game_id.isin(set(wk["target"].game_id))]
            numbers.append(fr[["game_id", "season", "week", "model_margin", "model_total"]].assign(pff=arm))
            for filt in (True, False):
                d = drops if (filt and arm == "on") else {"prices": 0, "unchecked": 0, "error": 0}
                gs = board(lg, wk, fr, dist, shop, filt, d)
                for p in picks_for(lg, gs, wk["T"]):
                    rows.append({"pff": arm, "filter": "on" if filt else "off", **p})
    p = pd.DataFrame(rows).sort_values(["pff", "filter", "variant", "track", "kickoff", "game_id", "market"], kind="stable").reset_index(drop=True)
    return p, drops, pd.concat(numbers, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("league"); ap.add_argument("season", type=int); ap.add_argument("--mode", default="real"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    with open(WORK / "bundles" / f"{a.league}_{a.season}_{a.mode}.pkl", "rb") as f:
        b = pickle.load(f)
    if a.league == "cfb":
        import cfbmodel.bets, cfbmodel.model, cfbmodel.extra, cfbmodel.ratings  # noqa: F401,E401
    else:
        import nflmodel.model, nflmodel.features_ext, nflmodel.injuries  # noqa: F401,E401
    B.lock_files()
    p, d, n = run(b)
    out = WORK / "picks"; out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.league}_{a.season}_{a.mode}{a.tag}"
    p.to_csv(out / f"{stem}.csv", index=False, float_format="%.6g")
    n.to_csv(out / f"{stem}_numbers.csv", index=False, float_format="%.6f")
    json.dump(d, open(out / f"{stem}_drops.json", "w"))
    x = p[(p.pff == "on") & (p["filter"] == "on") & (p.variant == "rule")]
    print(stem, x.groupby("track").size().to_dict(), d)
