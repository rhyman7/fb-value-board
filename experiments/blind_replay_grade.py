"""Blind replay, program 3 of 3: the grader. BACKTEST, never the live record.

Reads the locked pick files (their SHA-256 must match picks/LOCK.txt), then the scores and Pinnacle's
closing prices. Never writes a pick file. Rules: plan section 5 and 7.

    python experiments/blind_replay_grade.py
"""
from __future__ import annotations

import hashlib
import json
import warnings

import blind_replay_lib as B  # noqa: F401
from blind_replay_lib import WORK, SEASONS, np, pd

warnings.filterwarnings("ignore")
import pinnacle_grade as PG  # noqa: E402
from nflmodel import bets as NB, market as M, odds as O, recommended as R  # noqa: E402

TRACKS = ["nfl_spread_open", "nfl_price_agree", "nfl_wong_teaser", "cfb_spread_open", "cfb_total_open"]
SEED, SIMS, UNIT = 20261229, 10_000, 10.0


def check_lock() -> list[str]:
    names = []
    for line in (WORK / "picks" / "LOCK.txt").read_text().splitlines():
        h, name = line.split()
        if hashlib.sha256((WORK / "picks" / name).read_bytes()).hexdigest() != h:
            raise SystemExit(f"{name} is not the locked file")
        names.append(name)
    return names


def dec(a):
    a = np.asarray(a, float)
    return np.where(a > 0, 1 + a / 100, 1 + 100 / np.abs(a))


def worse(a: float, cents: int) -> float:
    """An American price `cents` worse (+102 less 5 is -103)."""
    x = (a - 100 if a > 0 else a + 100) - cents
    return x + 100 if x >= 0 else x - 100


class League:
    def __init__(self, lg):
        self.lg = PG.League(lg)
        g = self.lg.games()
        g = g[g.season.isin(list(SEASONS[lg]))]
        self.g = g.assign(gid=g.game_id.astype(str)).set_index("gid")
        self.allg = self.lg.games()
        self.close, self.open, self.dist = {}, {}, {}
        for s in SEASONS[lg]:
            o, c = PG.quotes(lg, s, self.allg, self.lg.team_names(s))
            key = (lambda k: k) if lg == "nfl" else (lambda k: str(int(k)))          # college ids come back as 401282646.0
            self.open.update({key(k): v for k, v in o.items()}); self.close.update({key(k): v for k, v in c.items()})
            base = self.allg if lg == "nfl" else self.allg[self.allg.fbs_game == 1]     # as each board fits it
            self.dist[s] = self.lg.bets.fit_distribution(base, s)

    def curve(self, s):
        return lambda df: self.lg.curve(df, self.dist[s])

    def at_close(self, gid, s, market, side, line):
        """(win chance, push chance, closing line for the side) at Pinnacle's close."""
        c = (self.close.get(gid) or {}).get(M.SHARP) or {}
        need = {"Moneyline": ("home_moneyline", "away_moneyline"), "Spread": PG.SPREAD_KEYS, "Total": PG.TOTAL_KEYS}[market]
        if not all(k in c for k in need):
            return np.nan, np.nan, np.nan
        row = {"game_id": gid, **{k: c.get(k, np.nan) for k in PG.PRICE_COLS}}
        if market != "Moneyline" and not all(k in c for k in PG.NEED):
            return np.nan, np.nan, np.nan
        p, push = NB._side_prob(self.curve(s)(pd.DataFrame([row])), 0, market, side, PG.board_line(market, side, line))
        own = np.nan if market == "Moneyline" else (-c["spread_line"] if side == "home" else c["spread_line"]) if market == "Spread" else c["total_line"]
        return float(p), float(push), own


def settle(L, r, line_shift=0.0):
    """+1, 0, -1. line_shift is points taken off the bettor."""
    if r.market == "Teaser":
        out = []
        for x in json.loads(r.legs):
            g = L.g.loc[str(x["game_id"])]
            if pd.isna(g.result):
                return None
            out.append(np.sign((g.result if x["side"] == "home" else -g.result) + x["teased"] - line_shift))
        return -1 if -1 in out else 0 if 0 in out else 1
    g = L.g.loc[r.game_id]
    if pd.isna(g.result):
        return None                                      # never played to a result: void
    line = r.line
    if line_shift and r.market != "Moneyline":
        line = line + line_shift if r.side == "over" else line - line_shift
    return PG.outcome(r.market, r.side, line, g.result, g.total)


def grade(p: pd.DataFrame, LG: dict) -> pd.DataFrame:
    p = p.copy(); p["game_id"] = p.game_id.astype(str)
    rows = []
    for r in p.itertuples():
        L = LG[r.league]
        res = settle(L, r)
        if res is None:
            rows.append({"void": True}); continue
        half = settle(L, r, 0.5)
        if r.market == "Teaser":
            tc = R.teaser_close([{**x, "game_id": str(x["game_id"])} for x in json.loads(r.legs)], r.odds,
                                {str(x["game_id"]): {**((L.close.get(str(x["game_id"])) or {}).get(M.SHARP) or {}), "close_book": "pinnacle"} for x in json.loads(r.legs)},
                                L.curve(r.season))
            pw, push, own = (tc[0]["close_prob"], 0.0, np.nan) if tc else (np.nan,) * 3
            pts = np.nan
        else:
            pw, push, own = L.at_close(r.game_id, r.season, r.market, r.side, r.line)
            pts = np.nan if r.market == "Moneyline" else (r.line - own if r.market == "Spread" or r.side == "under" else own - r.line)
        d = float(dec(r.odds))
        rows.append({"res": res, "res_half": half, "p_win": pw, "p_push": push, "clv": pw * (d - 1) - (1 - pw - push) if pw == pw else np.nan,
                     "clv_pts": pts, "close_line": own, "profit": d - 1 if res > 0 else -1.0 if res < 0 else 0.0})
    y = pd.concat([p.reset_index(drop=True), pd.DataFrame(rows).assign(void=lambda d: d["void"].fillna(False).astype(bool) if "void" in d else False)], axis=1)
    y.loc[y.void].to_csv(WORK / "out" / "void.csv", index=False)
    return y[~y.void].reset_index(drop=True)


def swap_vig():
    O.no_vig, O.no_vig_power = O.no_vig_power, O.no_vig


def se(v, *groups) -> float:
    """The larger of the errors clustered by each grouping, about the mean."""
    v = pd.Series(np.asarray(v, float)); m = v.mean(); out = []
    if len(v) < 2:
        return np.nan
    for g in groups:
        s = (v - m).groupby(np.asarray(g)).sum(); k = len(s)
        if k > 1:
            out.append(np.sqrt((s ** 2).sum() * k / (k - 1)) / len(v))
    return float(max(out)) if out else np.nan


def summary(x: pd.DataFrame) -> dict:
    if not len(x):
        return {"n": 0}
    wk = x.league + x["at"].astype(str)
    c = x[x.clv.notna()]
    w, l, pu = int((x.res > 0).sum()), int((x.res < 0).sum()), int((x.res == 0).sum())
    exp = c.p_win.sum()
    return {"n": len(x), "w": w, "l": l, "p": pu, "win": w / (w + l) if w + l else None, "dollars": UNIT * x.profit.sum(), "ret": x.profit.mean(),
            "ret_se": se(x.profit, x.game_id, wk), "breakeven": float((1 / dec(x.odds)).mean()), "clv_n": len(c), "clv": c.clv.mean(),
            "clv_se": se(c.clv, c.game_id, wk[c.index]), "beat": float((c.clv > 0).mean()), "clv_pts": x.clv_pts.mean(),
            "clv_pts_se": se(x.clv_pts.dropna(), x.game_id[x.clv_pts.notna()], wk[x.clv_pts.notna()]),
            "beat_line": float((x.clv_pts > 0).mean()), "wins_on_close": int((c.res > 0).sum()), "expected_wins": float(exp),
            "expected_se": float(np.sqrt((c.p_win * (1 - c.p_win)).sum()))}


def dedupe(x):
    """The combined total: a bet on two tracks once, on the track the site's tie-break gives it to."""
    y = x.assign(rid=x.track + "|" + x.game_id + "|" + x.market + "|" + x.side).sort_values(["at", "rid"], kind="stable")
    t = y.market == "Teaser"
    return pd.concat([y[t], y[~t].drop_duplicates(["league", "game_id", "market", "side"])]).sort_values(["kickoff", "at", "rid"], kind="stable")


def risk(x):
    x = x.sort_values(["kickoff", "game_id"], kind="stable"); c = UNIT * x.profit.cumsum().to_numpy(); peak = np.maximum.accumulate(np.r_[0, c])[1:]
    run = best = 0
    for r in x.res:
        run = run + 1 if r < 0 else 0 if r > 0 else run; best = max(best, run)
    k = pd.to_datetime(x.kickoff, utc=True)
    wk = UNIT * x.groupby("at").profit.sum(); mo = UNIT * x.groupby(k.dt.strftime("%Y-%m")).profit.sum(); se_ = UNIT * x.groupby("season").profit.sum()
    return {"losing_streak": best, "drawdown": float((peak - c).max()), "worst_week": float(wk.min()), "worst_month": [mo.idxmin(), float(mo.min())],
            "losing_seasons": [int((se_ < 0).sum()), int(len(se_))]}


def luck(x):
    c = x[x.clv.notna()]; rng = np.random.default_rng(SEED)
    u = rng.random((SIMS, len(c))); pw, pp, d = (c[k].to_numpy(float) if k != "d" else dec(c.odds) for k in ("p_win", "p_push", "d"))
    sim = np.where(u < pw, d - 1, np.where(u < pw + pp, 0.0, -1.0)).sum(1)
    return {"actual": UNIT * float(c.profit.sum()), "typical": UNIT * float(np.median(sim)), "p5": UNIT * float(np.quantile(sim, .05)), "p95": UNIT * float(np.quantile(sim, .95)),
            "luck_does_as_well": float((sim >= c.profit.sum()).mean())}


def comparisons(x, LG):
    """The same games, markets and books: a random side, the favourite, the underdog."""
    from types import SimpleNamespace as NS
    col = {("Spread", "home"): "home_spread_odds", ("Spread", "away"): "away_spread_odds", ("Total", "over"): "over_odds", ("Total", "under"): "under_odds",
           ("Moneyline", "home"): "home_moneyline", ("Moneyline", "away"): "away_moneyline"}
    flip = {"home": "away", "away": "home", "over": "under", "under": "over"}
    A = []
    for r in x[x.market != "Teaser"].itertuples():
        o = flip[r.side]; q = LG[r.league].open[r.game_id][r.book]; a = q.get(col[(r.market, o)])
        if a is None:
            continue
        ln = None if r.market == "Moneyline" else (-r.line if r.market == "Spread" else r.line)
        res = settle(LG[r.league], NS(market=r.market, side=o, line=ln, game_id=r.game_id, legs=None))
        po = float(dec(a)) - 1 if res > 0 else -1.0 if res < 0 else 0.0
        fav = None if r.market == "Total" else (r.line < 0 if r.market == "Spread" else r.odds < a)
        if r.market == "Spread" and r.line == 0:
            fav = None
        A.append((r.profit, po, fav))
    a = pd.DataFrame(A, columns=["own", "opp", "fav"]); rng = np.random.default_rng(SEED)
    if not len(a):
        return {}
    pick = rng.random((SIMS, len(a))) < .5
    sim = np.where(pick, a.own.to_numpy(), a.opp.to_numpy()).mean(1); f = a[a.fav.notna()]; fv = f.fav.astype(bool)
    return {"n": len(a), "own": a.own.mean(), "random": float(sim.mean()), "random_does_as_well": float((sim >= a.own.mean()).mean()),
            "favorite": float(np.where(fv, f.own, f.opp).mean()) if len(f) else None, "underdog": float(np.where(fv, f.opp, f.own).mean()) if len(f) else None}


def sensitivity(x):
    f = lambda od, res: float(np.where(res > 0, dec(od) - 1, np.where(res < 0, -1.0, 0.0)).mean())
    return {"as_priced": f(x.odds, x.res), "5c": f([worse(a, 5) for a in x.odds], x.res), "10c": f([worse(a, 10) for a in x.odds], x.res), "half_point": f(x.odds, x.res_half)}


def verdicts(S: dict, S2: dict) -> dict:
    from scipy.stats import norm
    pv = {t: float(norm.sf(S[t]["clv"] / S[t]["clv_se"])) if S[t]["n"] > 1 else 1.0 for t in TRACKS}
    pv2 = {t: float(norm.sf(S2[t]["clv"] / S2[t]["clv_se"])) if S2[t]["n"] > 1 else 1.0 for t in TRACKS}

    def holm(p):
        o, out, run = sorted(p, key=p.get), {}, 0.0
        for i, t in enumerate(o):
            run = max(run, min(1.0, p[t] * (len(o) - i))); out[t] = run
        return out
    h, h2, out = holm(pv), holm(pv2), {}

    def label(s, p):
        if s["n"] < 100:
            return "too small to tell"
        if s["clv"] <= 0:
            return "doesn't support"
        return "supports" if p < .05 and s["ret"] >= -s["ret_se"] else "too small to tell"
    for t in TRACKS:
        a, b = label(S[t], h[t]), label({**S2[t]}, h2[t])
        out[t] = {"verdict": a if a == b else "too small to tell", "site_method": a, "other_method": b, "p_holm": h[t], "p_holm_other": h2[t]}
    return out


def main():
    names = check_lock()
    P = pd.concat([pd.read_csv(WORK / "picks" / n, dtype={"game_id": str}) for n in names if n.endswith("_real.csv")], ignore_index=True)
    LG = {lg: League(lg) for lg in SEASONS}
    P["kickoff"] = pd.to_datetime(P["kickoff"], utc=True, format="mixed")          # teasers are written in another style
    G = grade(P, LG)
    swap_vig(); G2 = grade(P[(P["filter"] == "on") & (P.variant == "rule")], LG); swap_vig()
    out = WORK / "out"; out.mkdir(exist_ok=True)
    G.to_csv(out / "graded.csv", index=False); G2.to_csv(out / "graded_other_vig.csv", index=False)
    rep = {}
    sel = lambda X, arm="on", filt="on", var="rule": X[(X.pff == arm) & (X["filter"] == filt) & (X.variant == var)]
    for arm in ("on", "off"):
        x, y = sel(G, arm), sel(G2, arm); a = {}
        S = {t: summary(x[x.track == t]) for t in TRACKS}; S2 = {t: summary(y[y.track == t]) for t in TRACKS}
        a["tracks"], a["tracks_other_vig"], a["verdicts"] = S, S2, verdicts(S, S2)
        c = dedupe(x); a["combined"] = summary(c); a["combined_by_season"] = {int(s): summary(z) for s, z in c.groupby("season")}
        a["combined_risk"], a["combined_luck"] = risk(c), luck(c)
        a["by_season"] = {t: {int(s): summary(z) for s, z in x[x.track == t].groupby("season")} for t in TRACKS}
        a["by_book"] = {t: {s: summary(z) for s, z in x[x.track == t].groupby("book")} for t in TRACKS}
        side = np.where(x.market == "Total", x.side, np.where(x.market == "Spread", np.where(x.line < 0, "favorite", np.where(x.line > 0, "underdog", "pick'em")),
                        np.where(x.market == "Moneyline", np.where(x.odds < 0, "ML favorite", "ML underdog"), "pair")))
        a["by_side"] = {t: {s: summary(z) for s, z in x[x.track == t].groupby(side[x.track == t])} for t in TRACKS}
        a["by_market"] = {t: {s: summary(z) for s, z in x[x.track == t].groupby("market")} for t in TRACKS}
        mon = pd.to_datetime(x.kickoff, utc=True).dt.strftime("%m"); a["by_month"] = {t: {s: summary(z) for s, z in x[x.track == t].groupby(mon)} for t in TRACKS}
        a["pending"] = {t: {str(s): summary(z) for s, z in x[x.track == t].groupby("pending")} for t in TRACKS}
        a["risk"] = {t: risk(x[x.track == t]) for t in TRACKS}; a["luck"] = {t: luck(x[x.track == t]) for t in TRACKS}
        a["comparisons"] = {t: comparisons(x[x.track == t], LG) for t in TRACKS}; a["sensitivity"] = {t: sensitivity(x[x.track == t]) for t in TRACKS}
        cal = {}
        for t in TRACKS:
            z = x[x.track == t]; e = z.ev_line if t == "nfl_price_agree" else z.opener_gap
            if t != "nfl_wong_teaser":
                q = pd.qcut(e.rank(method="first"), 3, labels=["smallest", "middle", "largest"]); cal[t] = {k: {**summary(v), "edge": float(e[v.index].mean())} for k, v in z.groupby(q, observed=True)}
        a["calibration"] = cal
        a["monday_only"] = {t: summary(sel(G, arm, "on", "monday_only").query("track == @t")) for t in TRACKS if t.endswith("open")}
        a["no_model"] = {t: summary(sel(G, arm, "on", "no_model").query("track == @t")) for t in TRACKS if t != "nfl_wong_teaser"}
        a["filter_off"] = {t: summary(sel(G, arm, "off").query("track == @t")) for t in TRACKS}
        z = x[x.track == "nfl_wong_teaser"]; a["teaser_130"] = float(np.where(z.res > 0, 100 / 130, np.where(z.res < 0, -1.0, 0.0)).mean())
        legs = [np.sign((LG["nfl"].g.loc[l["game_id"]].result * (1 if l["side"] == "home" else -1)) + l["teased"]) for k in z.legs for l in json.loads(k)]
        a["teaser_legs"] = {"n": len(legs), "clear": float(np.mean([v > 0 for v in legs if v != 0])), "push": int(sum(v == 0 for v in legs))}
        a["opener_src"] = x[x.track.str.endswith("open")].groupby(["track", "opener_src"]).size().rename("n").reset_index().to_dict("records")
        if arm == "on":
            c.to_csv(out / "combined.csv", index=False)
        rep[arm] = a
    k = ["track", "game_id", "market", "side"]; on, off = (sel(G, v).set_index(k) for v in ("on", "off")); K = ["track", "game_id", "market"]
    io, jo = set(map(tuple, sel(G, "on")[K].values)), set(map(tuple, sel(G, "off")[K].values))
    rep["pff_diff"] = {t: {"both": len([1 for v in io & jo if v[0] == t]), "only_on": len([1 for v in io - jo if v[0] == t]), "only_off": len([1 for v in jo - io if v[0] == t]),
                           "side_changed": len([1 for v in io & jo if v[0] == t]) - len([1 for v in set(on.index) & set(off.index) if v[0] == t])} for t in TRACKS}
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("graded", len(G), "missing close on rule picks", int(sel(G).clv.isna().sum()))


if __name__ == "__main__":
    main()
