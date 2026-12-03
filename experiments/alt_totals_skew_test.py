"""P3 (Dec 3, 2026): a skewed curve for football totals, for the alternate totals.

Plan: Project doc claude/plan-football-alternate-totals-skew-test-2026-12-03.md and its amendments,
both written before any scoring.

The boards price totals off a bell curve with key-number bumps (distributions.pmf). The outside review
found it low on overs well below the closing total. Versions, each fitted walk-forward on the seasons
before the one scored and centred so the closing total is a coin flip:

  current   the board's curve (bets.fit_distribution)
  A         skew-normal base (width and skew by maximum likelihood), the board's key-number bumps refitted
  B         log scale: a normal curve on log(total), same bumps
  A0        reference only: a plain normal curve with its width fitted the same way as A and B

Measures over the offsets -17.5 ... +17.5 from the closing total (candidate minus current): Brier
pooled, log loss pooled, Brier below the total, Brier above it, and the largest calibration gap of the
ten offsets. NFL tuning 2015-19, holdout 2020-25; college tuning 2018-20, holdout 2021-25; each league
on its own. A version goes to the holdout only if better on all five tuning measures; kept only if
better on all five holdout measures by at least one standard error each. Tie-break: lower tuning log loss.

    python experiments/alt_totals_skew_test.py        # writes experiments/out/alt_totals_skew_test.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import ndtr
from scipy.stats import skewnorm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import distributions as D, scoring  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "out" / "alt_totals_skew_test.json"
OFFSETS = (-17.5, -14.0, -10.5, -7.0, -3.5, 3.5, 7.0, 10.5, 14.0, 17.5)
SEASONS = {"nfl": ((2015, 2016, 2017, 2018, 2019), (2020, 2021, 2022, 2023, 2024, 2025)),
           "cfb": ((2018, 2019, 2020), (2021, 2022, 2023, 2024, 2025))}
SHRINK = 40


# ---------------------------------------------------------------- curves

def cdf(kind, x, loc, par):
    """P(total <= x) for a curve centred by `loc` (one per game), shape `par`."""
    x = np.asarray(x, float)
    if kind == "normal":
        return ndtr((x - loc) / par[0])
    if kind == "skew":
        return skewnorm.cdf(x, par[1], loc=loc, scale=par[0])
    return ndtr((np.log(np.maximum(x, 1e-9)) - np.log(loc)) / par[0])       # log scale


def pmf(kind, loc, par, support, mult=None):
    loc = np.atleast_1d(np.asarray(loc, float))[:, None]
    p = cdf(kind, support[None, :] + 0.5, loc, par) - cdf(kind, support[None, :] - 0.5, loc, par)
    p = np.clip(p, 0, None)
    if mult is not None:
        p = p * mult[None, :]
    return p / p.sum(axis=1, keepdims=True)


def anchor(kind, line, par, support, mult=None):
    """Centre each game's curve so P(over the line | no push) is one half. Solved once per distinct
    line (a few dozen), not once per game."""
    line = np.atleast_1d(np.asarray(line, float))
    u, inv = np.unique(line, return_inverse=True)
    if len(u) < len(line):
        return anchor(kind, u, par, support, mult)[inv]
    lo, hi = np.maximum(line - 14.0, 2.0), line + 14.0
    for _ in range(18):
        mid = (lo + hi) / 2
        over, push, _ = D.over_push_under(pmf(kind, mid, par, support, mult), support, line)
        low = over / (1 - push) < 0.5
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return (lo + hi) / 2


def fit(kind, line, actual, support):
    """Shape by maximum likelihood of the actual total, then the key-number multipliers on it."""
    line, actual = np.asarray(line, float), np.asarray(actual, float)
    idx = np.clip(np.round(actual).astype(int) - support[0], 0, len(support) - 1)

    u, inv = np.unique(line, return_inverse=True)

    def nll(par):
        p = pmf(kind, anchor(kind, u, par, support), par, support)        # one row per distinct line
        return -np.sum(np.log(np.clip(p[inv, idx], 1e-12, None)))

    if kind == "skew":
        r = minimize(lambda v: nll((abs(v[0]) + 1.0, v[1])), x0=[15.0, 0.5], method="Nelder-Mead", options={"xatol": 0.02, "fatol": 0.05, "maxiter": 200})
        par = (abs(r.x[0]) + 1.0, float(r.x[1]))
    elif kind == "normal":
        par = (float(minimize_scalar(lambda s: nll((s,)), bounds=(8.0, 26.0), method="bounded", options={"xatol": 0.02}).x),)
    else:
        par = (float(minimize_scalar(lambda s: nll((s,)), bounds=(0.1, 0.6), method="bounded", options={"xatol": 0.0005}).x),)
    exp = pmf(kind, anchor(kind, u, par, support), par, support)[inv].sum(axis=0)
    obs = np.zeros(len(support))
    np.add.at(obs, idx, 1.0)
    return par, (obs + SHRINK) / (exp + SHRINK)


# ---------------------------------------------------------------- data

def load(league):
    if league == "nfl":
        from nflmodel import bets, data
        g = data.load_games()
        g = g[g.home_score.notna() & g.total_line.notna()].copy()
        g["total"] = g.home_score + g.away_score
        g["played"] = True
        g["line"] = g.total_line.astype(float)
        return g, bets.fit_distribution, D.TOTALS, 10
    from cfbmodel import bets, data
    g = data.load_all(refresh=False, verbose=False)[0]
    g = g[g.played & g.total_line.notna() & g.spread_line.notna()].copy()
    g["line"] = bets.half(g.total_line)
    return g, bets.fit_distribution, bets.TOTALS, 8


def offsets_table(p, support, line, total):
    """Long table: one row per game and offset, the chance of going over and whether it did."""
    rows = []
    for d in OFFSETS:
        over, push, _ = D.over_push_under(p, support, line + d)
        ok = np.abs(total - (line + d)) > 1e-9
        rows.append(pd.DataFrame({"g": np.arange(len(line))[ok], "d": d, "p": np.clip((over / (1 - push))[ok], 1e-6, 1 - 1e-6),
                                  "y": (total > line + d)[ok].astype(float)}))
    return pd.concat(rows, ignore_index=True)


def score(cand, cur):
    """Five measures, candidate minus current (same rows)."""
    y = cur.y.to_numpy()
    pc, p0 = cand.p.to_numpy(), cur.p.to_numpy()
    gid = cur.gid.to_numpy()

    def cl(d, mask=None):
        s = pd.DataFrame({"d": d if mask is None else d[mask], "g": gid if mask is None else gid[mask]})
        t = s.groupby("g").d.agg(["sum", "count"])
        n, m = len(s), len(t)
        r = t["sum"] - s.d.mean() * t["count"]
        return float(s.d.mean()), float(np.sqrt((r ** 2).sum() * m / (m - 1)) / n)

    db = (pc - y) ** 2 - (p0 - y) ** 2
    ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    low = (cur.d < 0).to_numpy()
    out = {"rows": int(len(y)), "games": int(len(np.unique(gid)))}
    for name, (m, se) in (("brier", cl(db)), ("log_loss", cl(ll(pc) - ll(p0))), ("brier_low", cl(db, low)), ("brier_high", cl(db, ~low))):
        out[name] = {"diff": m, "se": se}
    out["brier"]["current"], out["brier"]["cand"] = float(((p0 - y) ** 2).mean()), float(((pc - y) ** 2).mean())
    out["brier"]["murphy"] = scoring.murphy_pair(p0, pc, y)

    def gaps(p, yy, dd):
        t = pd.DataFrame({"p": p, "y": yy, "d": dd}).groupby("d").agg(p=("p", "mean"), y=("y", "mean"))
        return (t.p - t.y)

    dd = cur.d.to_numpy()
    gc, g0 = gaps(pc, y, dd), gaps(p0, y, dd)
    rng = np.random.default_rng(20261203)
    games = np.unique(gid)
    pos = {g: np.where(gid == g)[0] for g in games}
    boots = []
    for _ in range(300):
        ix = np.concatenate([pos[g] for g in rng.choice(games, len(games))])
        boots.append(gaps(pc[ix], y[ix], dd[ix]).abs().max() - gaps(p0[ix], y[ix], dd[ix]).abs().max())
    out["max_gap"] = {"current": float(g0.abs().max()), "cand": float(gc.abs().max()), "diff": float(gc.abs().max() - g0.abs().max()),
                      "se": float(np.std(boots, ddof=1))}
    out["by_offset"] = {str(k): {"over_rate": round(float(pd.Series(y)[dd == k].mean()), 4), "current": round(float(p0[dd == k].mean()), 4),
                                 "cand": round(float(pc[dd == k].mean()), 4)} for k in OFFSETS}
    return out


def better(m, by_se):
    k = 1.0 if by_se else 0.0
    return {x: bool(m[x]["diff"] < -k * m[x]["se"]) for x in ("brier", "log_loss", "brier_low", "brier_high", "max_gap")}


def main():
    res = {"plan": "claude/plan-football-alternate-totals-skew-test-2026-12-03.md", "offsets": OFFSETS, "leagues": {}}
    for league, (tune, hold) in SEASONS.items():
        g, fit_board, support, look = load(league)
        tabs = {k: [] for k in ("current", "A", "B", "A0")}
        pars, acct = {}, []
        for s in tune + hold:
            h = g[(g.season < s) & (g.season >= s - look)]
            x = g[g.season == s]
            line, total = x.line.to_numpy(float), x.total.to_numpy(float)
            dist = fit_board(g, s)
            cur = D.pmf(D.anchor(line, 0.5, dist["sd_total"], support, dist["total"]), dist["sd_total"], support, dist["total"])
            season_p = {"current": cur}
            pars[s] = {"board_sd": round(float(dist["sd_total"]), 2), "fit_games": int(len(h)), "fit_seasons": int(h.season.nunique())}
            for name, kind in (("A", "skew"), ("B", "log"), ("A0", "normal")):
                par, mult = fit(kind, h.line.to_numpy(float), h.total.to_numpy(float), support)
                ul, li = np.unique(line, return_inverse=True)
                season_p[name] = pmf(kind, anchor(kind, ul, par, support, mult), par, support, mult)[li]
                pars[s][name] = [round(float(v), 4) for v in par]
            for name, p in season_p.items():
                t = offsets_table(p, support, line, total)
                t["gid"] = x.game_id.to_numpy()[t.g.to_numpy()]
                t["season"] = s
                tabs[name].append(t)
            acct.append({"season": s, "games_played_with_closing_total": int(len(x)), "rows_scored": int(len(tabs["current"][-1])),
                         "rows_left_out_landing_on_the_offset": int(len(x) * len(OFFSETS) - len(tabs["current"][-1]))})
            print(league, s, pars[s], flush=True)
        tabs = {k: pd.concat(v, ignore_index=True) for k, v in tabs.items()}
        lg = {"tuning": tune, "holdout": hold, "fits": pars, "accounting": acct, "versions": {}}
        for name in ("A", "B", "A0"):
            T = lambda t: t[t.season.isin(tune)].reset_index(drop=True)
            H = lambda t: t[t.season.isin(hold)].reset_index(drop=True)
            mt = score(T(tabs[name]), T(tabs["current"]))
            v = {"tuning": mt, "tuning_better": better(mt, False)}
            v["to_holdout"] = bool(all(v["tuning_better"].values()))
            if v["to_holdout"] or name == "A0":          # the reference is always shown; it cannot be kept
                mh = score(H(tabs[name]), H(tabs["current"]))
                v["holdout"], v["holdout_better_by_1se"] = mh, better(mh, True)
            v["passes"] = bool(name != "A0" and v["to_holdout"] and all(v["holdout_better_by_1se"].values()))
            lg["versions"][name] = v
            print(f"{league} {name}: tuning " + " ".join(f"{k} {mt[k]['diff']:+.5f}" for k in ("brier", "log_loss", "brier_low", "brier_high", "max_gap"))
                  + f" -> {'holdout' if v['to_holdout'] else 'stops'}")
            if "holdout" in v:
                mh = v["holdout"]
                print("      holdout " + " ".join(f"{k} {mh[k]['diff']:+.5f} ({mh[k]['se']:.5f})" for k in ("brier", "log_loss", "brier_low", "brier_high", "max_gap"))
                      + f" passes {v['passes']}")
        passed = [n for n in ("A", "B") if lg["versions"][n]["passes"]]
        lg["kept"] = min(passed, key=lambda n: lg["versions"][n]["tuning"]["log_loss"]["diff"]) if passed else None
        res["leagues"][league] = lg
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
