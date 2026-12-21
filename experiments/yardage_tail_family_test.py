"""The rushing and receiving low tail, and our yardage curve against three simple ones (NFL).

    PFF_DATA_DIR=<pff-data clone> python experiments/yardage_tail_family_test.py --stage tuning
    PFF_DATA_DIR=<pff-data clone> python experiments/yardage_tail_family_test.py --stage holdout
    PFF_DATA_DIR=<pff-data clone> python experiments/yardage_tail_family_test.py --stage holdout --dry-run 2025

Plan written before any run: Project doc claude/plan-yardage-low-tail-and-family-test-2026-12-02.md
(Ryan, Dec 2, 2026: both tests, judged separately; tuning on real lines from 2023 only).

Pieces (each judged on its own): R = RB rushing yards; C = receiving yards, WR, TE and RB.
Only the yards curve of the piece changes; carries and receptions props keep today's fits.

Fitting: walk-forward on player rows from 2019 (props_calibration.FIT_FROM). Tuning season S is scored
with fits on 2019..S-1. One fit per season on the game-day table, used for both game-day and bet-time
scoring, as the board uses one set of widths. The saved correction (isotonic, fitted 2013-18) is applied
to every version alike, as the board applies it.

Versions. Current = today's compound with exit, refitted on the same rows (role-change refit on the applied
receiving keys, rolechange.APPLIED["nfl"]).
  Test 1, fitted by maximum likelihood on the yards outcome:
    1A own exit for yards: the volume under the yards uses its own exit chance and fraction
       (q_y <= 0.3, f_y), fitted jointly with the per-play shape; count props keep theirs.
    1B exit by usage: as 1A with q_y = 0.3 sigmoid(g + h share).
    1C no exit in the yards: q_y = 0, per-play shape refitted.
  Test 2, mean held at the projection:
    2A plain gamma, shape exp(d + e log proj + c share).
    2B lognormal: log(max(y,0)+1) normal, sigma exp(d + e log proj + c share), mean matched.
    2C hurdle gamma (propdist.fit_hurdle).

Measures per version per piece (candidate minus current, lower is better), tuning 2023-25 pooled:
  1 Brier, DK/FD main lines, close, game-day projections
  2 Brier, main lines, pricing snapshot, bet-time projections
  3 Brier, floor rungs (over-only alternates the books read 65-95% via parlays.RUNG_CAL), pricing, bet-time
  4 log loss, floor rungs, same
  Holdout (2026 week 14 on, fits on 2019-2025) is the same four, read once after the Super Bowl
  (--stage holdout); this file never reads 2026 rows in the tuning stage.
Rule: a version goes to the holdout only if better on all four tuning measures for that piece; if several,
the lowest tuning floor-rung Brier (one per test per piece). Kept only if better on all eight, each holdout
gain >= 1 SE. Pushes left out. One row per game x player x line (DK and FD at the same line pooled; the
books' number is their average). SEs paired, clustered by game. Murphy decomposition reported beside each
Brier (descriptive only).

Holdout stage (--stage holdout; added Dec 16, 2026, open item A10, to the January row in Project doc
claude/january-recheck-additions-nov20.md; the rule below is that row's, unchanged):
  * Unseen stretch: NFL games kicked off after Dec 7, 2026 (week 14 through the Super Bowl; moved from
    "after Dec 2" by Ryan on Dec 9, before any of it was looked at for this question).
  * Fits on 2019-2025 only, no refit on 2026; the six versions (1A-1C, 2A-2C) exactly as in tuning, every
    one scored (the tuning verdict stands, so there is no tuning gate to pass).
  * Lines: data/props/prop_log.csv (the history files for 2026 stop at week 8): the pricing snapshot is
    each line's first `flag` row at each book, the close its last `close` row; DK and FD prices from the
    `books` column ([over, under] per book). Same measures 5-8 as tuning's 1-4, same pooling, SE
    clustered by game, with sample accounting.
  * Verdict per piece: the tuning verdict stands, so 2026 alone cannot put anything on the board. Only if
    a version is better on all four 2026 measures, each by 1+ SE, does it go to Ryan as a proposal for a
    fresh pre-set test on 2027; otherwise the idea is closed. A piece with under 800 floor rungs is
    reported, not judged. Floor rungs' said against cleared for every version and the books is reported.
  * Read once: the run writes experiments/out/yardage_tail_family_holdout.json and refuses to run again
    while that file exists (pass --again only on Ryan's say-so).
  * --dry-run SEASON runs the same code on a tuning season (fits on 2019..SEASON-1, lines from the
    history files, games kicked off after Dec 7 of that year) to check the path without opening 2026; it
    writes yardage_tail_family_holdout_dryrun_<SEASON>.json. --check-log converts the live log for games
    before the window and prints counts only (no outcome is read).

Writes experiments/out/yardage_tail_family_<stage>.json.
"""
from __future__ import annotations
def _prop_log(path):
    """The NFL prop log became weekly files under data/props/prop_log/ on Dec 19, 2026 (review item B1).
    Given the old prop_log.csv path, hand pandas the weekly files joined, header once (same rows,
    same order as nflmodel.proplog.read_log). The old file is used if it still exists."""
    import glob as _g, io as _io, os as _os
    path = str(path)
    if _os.path.exists(path):
        return path
    files = sorted(_g.glob(_os.path.join(path[:-len(".csv")], "*.csv")))
    if not files:
        return path
    parts = []
    for i, f in enumerate(files):
        with open(f, newline="") as fh:
            t = fh.read()
        parts.append(t if i == 0 else t.split("\n", 1)[1] if "\n" in t else "")
    return _io.StringIO("".join(parts))


import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats as sps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from nflmodel import config as C, odds as O, parlays, propbackfill as B, propdist as D, propmarket as PM, props as P, rolechange, scoring  # noqa: E402

OUT = HERE / "out"
FIT_FROM = 2019
TUNING = (2023, 2024, 2025)
PIECES = {"R": ("rush_yds", ("RB",)), "C": ("rec_yds", ("WR", "TE", "RB"))}
MAIN = {"rush_yds": "player_rush_yds", "rec_yds": "player_reception_yds"}
ALT = {"rush_yds": "player_rush_yds_alternate", "rec_yds": "player_reception_yds_alternate"}
VERSIONS = ["1A", "1B", "1C", "2A", "2B", "2C"]
XS, YS = zip(*parlays.RUNG_CAL)
EPS = 1e-10


# --------------------------------------------------------------------------
# Projections (the board's chain, as floor_rung_diagnosis.projections)
# --------------------------------------------------------------------------

def tables(through: int = 2025) -> dict:
    import air_yards_wopr_test as AW
    import wopr_standing_test as W
    cur = W.current()
    T = AW.tables()
    out = {}
    for k in ("gameday", "bettime"):
        rc = rolechange.add(T[k], "targets").drop_duplicates(["game_id", "player_id"])
        p = cur[k].merge(rc[["game_id", "player_id", *rolechange.COLS]], on=["game_id", "player_id"], how="left")
        p = p.fillna({c: 0.0 for c in rolechange.COLS})
        out[k] = p[p.season <= through].reset_index(drop=True)  # tuning: no 2026 row is kept
    return out


# --------------------------------------------------------------------------
# Fitting the versions
# --------------------------------------------------------------------------

def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.log(p / (1 - p)))


def fit_rows(df, stat, g, seed=0):
    """The rows the production fit uses for this yards prop: eligible, 20,000 sampled, first 8,000."""
    rng = np.random.default_rng(seed)
    d = df[P.eligible(df, stat, g)]
    if len(d) > 20000:
        d = d.iloc[rng.choice(len(d), 20000, replace=False)]
    return d.iloc[:min(len(d), 8000)]


class Curve:
    """A yards curve for one (stat, group): cdf(d, k) -> P(Y <= k), k (rows, m)."""

    def __init__(self, kind, params, base: P.PropModel, stat, g):
        self.kind, self.th, self.base, self.stat, self.g = kind, params, base, stat, g

    def vol(self, d, q=None, f=None):
        s = P.SPECS[self.stat]
        cf = self.base.counts[(s.vol, self.g)]
        mu_v = np.maximum(P.mean(d, s.vol), 0.05)
        r = P.role(d, s.vol, self.g)
        return D.count_pmf(mu_v, cf.alpha(mu_v, r), cf.q if q is None else q, cf.f if f is None else f, P.SPECS[s.vol].kmax), mu_v

    def cdf(self, d, k):
        k = np.asarray(k, float).reshape(len(d), -1)
        mu = np.maximum(P.mean(d, self.stat), 0.01)
        share = P.role(d, self.stat, self.g)
        sh = share[:, 0] if share.ndim == 2 else share
        if self.kind in ("1A", "1B", "1C"):
            yf, q, f = self.th
            vp, mu_v = self.vol(d, q(sh) if callable(q) else q, f)
            k1 = yf.k1(mu_v, share)
            return np.where(k < 0, 0.0, D.compound_cdf(vp, mu / mu_v, k1, k + 0.5))
        if self.kind == "2A":
            dd, e, c = self.th
            a = np.exp(np.clip(dd + e * np.log(mu) + c * sh, -6, 6))[:, None]
            return np.where(k < 0, 0.0, special.gammainc(a, np.maximum(k + 0.5, 0) / (mu[:, None] / a)))
        if self.kind == "2B":
            dd, e, c = self.th
            s = np.exp(np.clip(dd + e * np.log(mu) + c * sh, -6, 3))[:, None]
            m = np.log(mu + 1)[:, None] - s ** 2 / 2
            return np.where(k < 0, 0.0, sps.norm.cdf((np.log(np.maximum(k, 0) + 1.5) - m) / s))
        if self.kind == "2C":
            p0, kk = self.th.params(mu, sh)
            return np.where(k < 0, 0.0, D.hurdle_cdf(mu, p0, kk, k + 0.5))
        raise ValueError(self.kind)

    def describe(self):
        if self.kind in ("1A", "1B", "1C"):
            yf, q, f = self.th
            qd = q.desc if hasattr(q, "desc") else round(float(q), 4)
            return {"k1": [round(x, 4) for x in (yf.a, yf.b, yf.c, yf.e)], "q_y": qd, "f_y": round(float(f), 4)}
        if self.kind == "2C":
            t = self.th
            return {"hurdle": [round(x, 4) for x in (t.a, t.b, t.c, t.d, t.e)]}
        return {"params": [round(float(x), 4) for x in self.th]}


class QByShare:
    def __init__(self, g0, h):
        self.g0, self.h = g0, h
        self.desc = {"g": round(float(g0), 4), "h": round(float(h), 4)}

    def __call__(self, share):
        return 0.3 * D._sig(self.g0 + self.h * np.asarray(share, float))


def _ll_interval(cdf_hi, cdf_lo, y):
    return np.log(np.maximum(cdf_hi - np.where(y > 0, cdf_lo, 0.0), EPS))


def fit_version(kind, base: P.PropModel, train, stat, g) -> Curve:
    d = fit_rows(train, stat, g).reset_index(drop=True)
    y = np.maximum(P.actual(d, stat), 0)
    cur = base.yards[(stat, g)]
    cf = base.counts[(P.SPECS[stat].vol, g)]
    rc = stat == "rec_yds"                                     # receiving carries the role-change term
    share = P.role(d, stat, g)
    sh = share[:, 0] if share.ndim == 2 else share
    mu = np.maximum(P.mean(d, stat), 0.01)
    opt = dict(method="Nelder-Mead", options={"maxiter": 1500, "xatol": 1e-3, "fatol": 1e-6})

    if kind in ("1A", "1B", "1C"):
        s = P.SPECS[stat]
        mu_v = np.maximum(P.mean(d, s.vol), 0.05)
        r_v = P.role(d, s.vol, g)
        alpha = cf.alpha(mu_v, r_v)
        ypp = mu / mu_v

        def unpack(th):
            yf = D.YardsFit(th[0], th[1], th[2], len(d), th[3] if rc else 0.0)
            rest = th[4 if rc else 3:]
            if kind == "1A":
                return yf, 0.3 * D._sig(rest[0]), D._sig(rest[1])
            if kind == "1B":
                return yf, QByShare(rest[0], rest[1]), D._sig(rest[2])
            return yf, 0.0, cf.f

        def nll(th):
            yf, q, f = unpack(th)
            qq = q(sh) if callable(q) else q
            vp = D.count_pmf(mu_v, alpha, qq, f, P.SPECS[s.vol].kmax)
            return -D.compound_loglik(y, vp, ypp, yf.k1(mu_v, share)).mean()

        th0 = [cur.a, cur.b, cur.c] + ([cur.e] if rc else [])
        if kind == "1A":
            th0 += [_logit(max(cf.q, 1e-4) / 0.3), _logit(min(max(cf.f, 1e-4), 1 - 1e-4))]
        elif kind == "1B":
            th0 += [_logit(max(cf.q, 1e-4) / 0.3), 0.0, _logit(min(max(cf.f, 1e-4), 1 - 1e-4))]
        res = optimize.minimize(nll, np.array(th0, float), **opt)
        return Curve(kind, unpack(res.x), base, stat, g)

    if kind in ("2A", "2B"):
        def cdfk(th, k):
            dd, e, c = th
            if kind == "2A":
                a = np.exp(np.clip(dd + e * np.log(mu) + c * sh, -6, 6))
                return special.gammainc(a, np.maximum(k, 0) / (mu / a))
            sg = np.exp(np.clip(dd + e * np.log(mu) + c * sh, -6, 3))
            m = np.log(mu + 1) - sg ** 2 / 2
            return sps.norm.cdf((np.log(np.maximum(k, 0) + 1) - m) / sg)

        def nll(th):
            return -_ll_interval(cdfk(th, y + 0.5), cdfk(th, y - 0.5), y).mean()

        th0 = [0.0, 0.0, 0.0] if kind == "2A" else [-0.5, 0.0, 0.0]
        # three-parameter curves are cheap: fit to convergence (the first run's 1,500-step limit stopped
        # the WR lognormal short; fixed before any verdict, Dec 2, 2026)
        res = optimize.minimize(nll, np.array(th0, float), method="Nelder-Mead",
                                options={"maxiter": 6000, "xatol": 1e-5, "fatol": 1e-9})
        return Curve(kind, tuple(res.x), base, stat, g)

    if kind == "2C":
        return Curve(kind, D.fit_hurdle(y, mu, sh), base, stat, g)
    raise ValueError(kind)


def current_model(train) -> P.PropModel:
    from props_calibration import FAMILY
    m = P.PropModel(FAMILY).fit(train, stats=["carries", "receptions", "rush_yds", "rec_yds"])
    m.refit_role_change(train, rolechange.APPLIED["nfl"])
    saved = P.PropModel.load()
    m.iso = dict(saved.iso)
    return m


def chance(model: P.PropModel, curve: Curve | None, d, stat, g, lines) -> np.ndarray:
    """Calibrated P(over) excluding pushes, the way PropModel.probs applies the correction."""
    L = np.asarray(lines, float).reshape(len(d), -1)
    if curve is None:
        over, push, under = model.probs(d, stat, g, L)
        return (over / np.maximum(over + under, 1e-12)).reshape(-1)
    over, push, under = D.settle_probs(lambda k: curve.cdf(d, k), L)
    p = over / np.maximum(over + under, 1e-12)
    iso = model.iso.get(f"{stat}|{g}") or model.iso.get(stat)
    if iso is not None:
        p = iso(p)
    return np.asarray(p, float).reshape(-1)


# --------------------------------------------------------------------------
# Lines and rungs
# --------------------------------------------------------------------------

def _rows(proj, season):
    info = pd.read_csv(C.CACHE / f"player_info_{season}.csv", dtype={"player_id": str})
    rows = proj[(proj["season"] == season) & proj["played"].astype(bool)].merge(info[["player_id", "name"]], on="player_id", how="left")
    rows["nname"] = rows["name"].map(PM.norm_name)
    return rows[~rows.duplicated(["game_id", "nname"], keep=False)]


def main_lines(proj, snaps, season, stat, acc):
    s = snaps[snaps["market"] == MAIN[stat]].copy()
    acc["main_book_rows"] = int(len(s))
    s["nname"] = s["player"].map(PM.norm_name)
    s["side"] = s["side"].str.lower()
    w = s.pivot_table(index=["game_id", "nname", "line", "book"], columns="side", values="price", aggfunc="last").reset_index()
    w = w.dropna(subset=["over", "under"])
    acc["two_sided_book_lines"] = int(len(w))
    w["fair_over"], _ = O.no_vig_power(w["over"], w["under"])
    w = w.groupby(["game_id", "nname", "line"], as_index=False)["fair_over"].mean()
    acc["distinct_lines"] = int(len(w))
    x = w.merge(_rows(proj, season), on=["game_id", "nname"], how="inner")
    acc["matched_to_player"] = int(len(x))
    return x.rename(columns={"fair_over": "books"})


def floor_rungs(proj, snaps, season, stat, acc):
    s = snaps[(snaps["market"] == ALT[stat]) & (snaps["side"].str.lower() == "over")].copy()
    acc["rung_book_rows"] = int(len(s))
    s["nname"] = s["player"].map(PM.norm_name)
    s = s.groupby(["game_id", "nname", "line", "book"], as_index=False)["price"].last()
    s["books"] = np.interp(O.implied_prob(s["price"].to_numpy(float)), XS, YS)
    s = s[s["books"].between(0.65, 0.95)]
    acc["rung_book_rows_65_95"] = int(len(s))
    s = s.groupby(["game_id", "nname", "line"], as_index=False)["books"].mean()
    acc["distinct_rungs"] = int(len(s))
    x = s.merge(_rows(proj, season), on=["game_id", "nname"], how="inner")
    acc["rungs_matched_to_player"] = int(len(x))
    return x


def score_set(x, stat, groups, model, curves, acc, tag):
    """Every version's chance on the rows of one line set; pushes and ineligible rows dropped."""
    out = []
    for g in groups:
        d = x[x["group"] == g]
        n0 = len(d)
        d = d[P.eligible(d, stat, g)].reset_index(drop=True)
        acc[f"{tag}_{g}_not_eligible"] = int(n0 - len(d))
        if d.empty:
            continue
        y = P.actual(d, stat)
        keep = y != d["line"].to_numpy(float)
        acc[f"{tag}_{g}_push"] = int((~keep).sum())
        d = d[keep].reset_index(drop=True)
        r = pd.DataFrame({"game_id": d["game_id"], "group": g, "y": (P.actual(d, stat) > d["line"]).astype(float),
                          "books": d["books"].to_numpy(float), "line": d["line"].to_numpy(float),
                          "proj": P.mean(d, stat)})
        r["current"] = chance(model, None, d, stat, g, d["line"].to_numpy(float))
        for v in VERSIONS:
            r[v] = chance(model, curves[(v, g)], d, stat, g, d["line"].to_numpy(float))
        out.append(r)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# --------------------------------------------------------------------------
# Measures
# --------------------------------------------------------------------------

def _ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired(r, v, how):
    y = r["y"].to_numpy()
    a, b = r["current"].to_numpy(), r[v].to_numpy()
    f = (lambda p: (p - y) ** 2) if how == "brier" else (lambda p: _ll(p, y))
    dlt = f(b) - f(a)
    cl = pd.Series(dlt).groupby(r["game_id"].to_numpy()).sum()
    G = len(cl)
    se = float(np.sqrt((cl ** 2).sum() * G / (G - 1))) / len(dlt)
    return {"n": int(len(r)), "games": int(G), "current": round(float(f(a).mean()), 5), "candidate": round(float(f(b).mean()), 5),
            "diff": round(float(dlt.mean()), 6), "se": round(se, 6)}


def measures(sets):
    """sets: {'main_close': df, 'main_pricing': df, 'rungs': df} for one piece."""
    res = {}
    for v in VERSIONS:
        m = {"1_brier_main_close_gameday": paired(sets["main_close"], v, "brier"),
             "2_brier_main_pricing_bettime": paired(sets["main_pricing"], v, "brier"),
             "3_brier_rungs_pricing_bettime": paired(sets["rungs"], v, "brier"),
             "4_logloss_rungs_pricing_bettime": paired(sets["rungs"], v, "logloss")}
        m["better_on_all_four"] = all(x["diff"] < 0 for k, x in m.items())
        m["murphy"] = {k: scoring.murphy_pair(s["current"].to_numpy(), s[v].to_numpy(), s["y"].to_numpy())
                       for k, s in sets.items()}
        res[v] = m
    res["books"] = {k: {"brier_books": round(float(((s["books"] - s["y"]) ** 2).mean()), 5),
                        "brier_current": round(float(((s["current"] - s["y"]) ** 2).mean()), 5),
                        "cleared": round(float(s["y"].mean()), 4), "books_said": round(float(s["books"].mean()), 4),
                        "current_said": round(float(s["current"].mean()), 4)} for k, s in sets.items()}
    res["rungs_said_by_version"] = {v: round(float(sets["rungs"][v].mean()), 4) for v in VERSIONS}
    return res


def choose(res):
    picks = {}
    for test, vs in (("test1", ["1A", "1B", "1C"]), ("test2", ["2A", "2B", "2C"])):
        ok = [v for v in vs if res[v]["better_on_all_four"]]
        picks[test] = min(ok, key=lambda v: res[v]["3_brier_rungs_pricing_bettime"]["candidate"]) if ok else None
    return picks


def calib(r, cols=("current",)):
    bands = np.arange(0.65, 1.0001, 0.05)
    out = {}
    for c in cols:
        b = pd.cut(r[c], bands)
        out[c] = {str(k): {"n": int(len(g)), "said": round(float(g[c].mean()), 4), "cleared": round(float(g["y"].mean()), 4)}
                  for k, g in r.groupby(b) if len(g)}
    return out


# --------------------------------------------------------------------------

def run_tuning():
    t0 = time.time()
    T = tables()
    gd, bt = T["gameday"], T["bettime"]
    print(f"tables ready ({len(gd)}, {len(bt)}) {time.time() - t0:.0f}s", flush=True)
    sets = {pc: {"main_close": [], "main_pricing": [], "rungs": []} for pc in PIECES}
    acc, fits = {}, {}
    for season in TUNING:
        train = gd[(gd.season >= FIT_FROM) & (gd.season < season)]
        model = current_model(train)
        curves = {}
        for pc, (stat, groups) in PIECES.items():
            for g in groups:
                for v in VERSIONS:
                    curves[(v, g, stat)] = fit_version(v, model, train, stat, g)
                    fits[f"{season}|{stat}|{g}|{v}"] = curves[(v, g, stat)].describe()
                cfit = model.counts[(P.SPECS[stat].vol, g)]
                fits[f"{season}|{stat}|{g}|current_exit"] = {"q": round(cfit.q, 4), "f": round(cfit.f, 4)}
        print(f"{season}: fitted {time.time() - t0:.0f}s", flush=True)
        close, flag = B.load(season, "close"), B.load(season, "flag")
        for pc, (stat, groups) in PIECES.items():
            cv = {(v, g): curves[(v, g, stat)] for v in VERSIONS for g in groups}
            a = acc.setdefault(f"{pc}|{season}", {"main_close": {}, "main_pricing": {}, "rungs": {}})
            x = main_lines(gd, close, season, stat, a["main_close"])
            sets[pc]["main_close"].append(score_set(x, stat, groups, model, cv, a["main_close"], "close"))
            x = main_lines(bt, flag, season, stat, a["main_pricing"])
            sets[pc]["main_pricing"].append(score_set(x, stat, groups, model, cv, a["main_pricing"], "pricing"))
            x = floor_rungs(bt, flag, season, stat, a["rungs"])
            sets[pc]["rungs"].append(score_set(x, stat, groups, model, cv, a["rungs"], "rungs"))
            for k in ("main_close", "main_pricing", "rungs"):
                a[k]["scored"] = int(len(sets[pc][k][-1]))
                lost = sum(v for kk, v in a[k].items() if kk.endswith(("_not_eligible", "_push")))
                matched = a[k].get("matched_to_player", a[k].get("rungs_matched_to_player", 0))
                a[k]["other_positions"] = int(matched - lost - a[k]["scored"])   # e.g. QB rushing lines
        print(f"{season}: scored {time.time() - t0:.0f}s", flush=True)
    rep = {"stage": "tuning", "seasons": list(TUNING), "fit_from": FIT_FROM, "accounting": acc, "fits": fits, "pieces": {}}
    for pc in PIECES:
        S = {k: pd.concat(v, ignore_index=True) for k, v in sets[pc].items()}
        res = measures(S)
        res["chosen"] = choose(res)
        res["by_season"] = {str(s): {v: {k: paired(S[k][S[k]["game_id"].str[:4] == str(s)], v, "brier")["diff"]
                                         for k in S} for v in VERSIONS} for s in TUNING}
        res["rung_calibration"] = calib(S["rungs"], ("current", *VERSIONS))
        rep["pieces"][pc] = res
    OUT.mkdir(exist_ok=True)
    (OUT / "yardage_tail_family_tuning.json").write_text(json.dumps(rep, indent=1, default=float))
    for pc in PIECES:
        print(f"\n== piece {pc} ({PIECES[pc][0]}): candidate minus current (SE); chosen {rep['pieces'][pc]['chosen']}")
        for v in VERSIONS:
            m = rep["pieces"][pc][v]
            row = "  ".join(f"{m[k]['diff']:+.5f} ({m[k]['se']:.5f})" for k in m if k[0].isdigit())
            print(f"  {v}: {row}   all four: {m['better_on_all_four']}")
        print("  books/current:", rep["pieces"][pc]["books"])
    print(f"done {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------
# Holdout stage (open item A10, Dec 16, 2026)
# --------------------------------------------------------------------------

HOLDOUT_SEASON = 2026
HOLDOUT_AFTER = "2026-12-08T05:00:00Z"   # kicked off after Dec 7, 2026 (midnight Eastern, EST)
FLOOR_MIN = 800
LOG_BOOKS = ("draftkings", "fanduel")


def live_snaps(kind: str, after: str | None = None, before: str | None = None, acc: dict | None = None) -> pd.DataFrame:
    """The live prop log as history-file rows (game_id, player, market, side, line, price, book).

    kind 'flag' = each line's first pricing-snapshot row at each book; 'close' = its last close row.
    Only games whose kickoff (`commence`, UTC) is after `after` and/or before `before`.
    """
    log = pd.read_csv(_prop_log(C.DATA / "props" / "prop_log.csv"), low_memory=False)
    mk = set(MAIN.values()) | set(ALT.values())
    a = log[(log["snapshot"] == kind) & log["market"].isin(mk)].copy()
    t = pd.to_datetime(a["commence"], utc=True, errors="coerce")
    if after is not None:
        a = a[t > pd.Timestamp(after)]
    if before is not None:
        a = a[t <= pd.Timestamp(before)]
    rows = []
    for r in a[["time", "game_id", "player", "market", "line", "books"]].itertuples(index=False):
        bk = json.loads(r.books) if isinstance(r.books, str) else {}
        for b in LOG_BOOKS:
            v = bk.get(b)
            if not v:
                continue
            for side, price in zip(("over", "under"), v):
                if price is not None and np.isfinite(float(price)):
                    rows.append((r.time, r.game_id, r.player, r.market, float(r.line), side, float(price), b))
    x = pd.DataFrame(rows, columns=["time", "game_id", "player", "market", "line", "side", "price", "book"])
    key = ["game_id", "player", "market", "line", "side", "book"]
    x = x.sort_values("time").drop_duplicates(key, keep="first" if kind == "flag" else "last")
    if acc is not None:
        acc[f"log_{kind}_rows"] = int(len(a))
        acc[f"log_{kind}_book_prices"] = int(len(x))
        acc[f"log_{kind}_games"] = int(x["game_id"].nunique())
    return x.drop(columns="time").reset_index(drop=True)


def _hist_window(season: int, kind: str, after: str) -> pd.DataFrame:
    s = B.load(season, kind)
    t = pd.to_datetime(s["commence"], utc=True, errors="coerce")
    return s[t > pd.Timestamp(after)].reset_index(drop=True)


def holdout_verdict(res: dict, n_rungs: int) -> dict:
    out = {}
    for v in VERSIONS:
        m = {k: x for k, x in res[v].items() if k[0].isdigit()}
        by_se = all(x["diff"] <= -x["se"] for x in m.values())
        out[v] = "proposal for a fresh 2027 pre-set test" if by_se else "closed"
    judged = n_rungs >= FLOOR_MIN
    return {"judged": judged, "floor_rungs": int(n_rungs),
            "versions": out if judged else {v: "reported, not judged (under 800 floor rungs)" for v in VERSIONS}}


def run_holdout(dry_run: int | None = None, again: bool = False):
    t0 = time.time()
    season = dry_run or HOLDOUT_SEASON
    after = HOLDOUT_AFTER if dry_run is None else f"{dry_run}-12-08T05:00:00Z"
    name = "yardage_tail_family_holdout.json" if dry_run is None else f"yardage_tail_family_holdout_dryrun_{dry_run}.json"
    if dry_run is not None and dry_run >= HOLDOUT_SEASON:
        raise SystemExit("--dry-run takes a tuning season (2023-2025), never the holdout")
    if dry_run is None and (OUT / name).exists() and not again:
        raise SystemExit(f"{OUT / name} exists: the holdout is read once (pass --again only on Ryan's say-so)")
    T = tables(through=season)
    gd, bt = T["gameday"], T["bettime"]
    train = gd[(gd.season >= FIT_FROM) & (gd.season < season)]
    assert int(train["season"].max()) == season - 1, "fits must stop at the season before the one scored"
    print(f"tables ready ({len(gd)}, {len(bt)}); fitting on {FIT_FROM}-{season - 1} {time.time() - t0:.0f}s", flush=True)
    model = current_model(train)
    curves, fits = {}, {}
    for pc, (stat, groups) in PIECES.items():
        for g in groups:
            for v in VERSIONS:
                curves[(v, g, stat)] = fit_version(v, model, train, stat, g)
                fits[f"{stat}|{g}|{v}"] = curves[(v, g, stat)].describe()
            cfit = model.counts[(P.SPECS[stat].vol, g)]
            fits[f"{stat}|{g}|current_exit"] = {"q": round(cfit.q, 4), "f": round(cfit.f, 4)}
    print(f"fitted {time.time() - t0:.0f}s", flush=True)
    acc = {"source": {}}
    if dry_run is None:
        close = live_snaps("close", after=after, acc=acc["source"])
        flag = live_snaps("flag", after=after, acc=acc["source"])
    else:
        close, flag = _hist_window(season, "close", after), _hist_window(season, "flag", after)
        acc["source"] = {"history_close_book_prices": int(len(close)), "history_flag_book_prices": int(len(flag))}
    gids = sorted(set(flag["game_id"]) | set(close["game_id"]))
    acc["window"] = {"after": after, "games_with_lines": len(gids), "first": gids[0] if gids else None, "last": gids[-1] if gids else None}
    rep = {"stage": "holdout" if dry_run is None else f"holdout dry run on {season} (tuning data)",
           "season": season, "fit_from": FIT_FROM, "fit_through": season - 1, "accounting": acc, "fits": fits, "pieces": {}}
    for pc, (stat, groups) in PIECES.items():
        cv = {(v, g): curves[(v, g, stat)] for v in VERSIONS for g in groups}
        a = acc.setdefault(pc, {"main_close": {}, "main_pricing": {}, "rungs": {}})
        S = {"main_close": score_set(main_lines(gd, close, season, stat, a["main_close"]), stat, groups, model, cv, a["main_close"], "close"),
             "main_pricing": score_set(main_lines(bt, flag, season, stat, a["main_pricing"]), stat, groups, model, cv, a["main_pricing"], "pricing"),
             "rungs": score_set(floor_rungs(bt, flag, season, stat, a["rungs"]), stat, groups, model, cv, a["rungs"], "rungs")}
        for k in S:
            a[k]["scored"] = int(len(S[k]))
            a[k]["scored_games"] = int(S[k]["game_id"].nunique()) if len(S[k]) else 0
        if any(S[k].empty for k in S):
            rep["pieces"][pc] = {"error": "a line set is empty; nothing judged", "accounting": a}
            continue
        res = measures(S)
        res["verdict"] = holdout_verdict(res, len(S["rungs"]))
        res["rung_calibration"] = calib(S["rungs"], ("books", "current", *VERSIONS))
        res["playoffs_scored"] = {k: int((S[k]["game_id"].str[5:7].astype(int) > 18).sum()) for k in S}
        rep["pieces"][pc] = res
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(rep, indent=1, default=float))
    for pc in PIECES:
        r = rep["pieces"][pc]
        if "error" in r:
            print(f"\n== piece {pc}: {r['error']}")
            continue
        print(f"\n== piece {pc} ({PIECES[pc][0]}): candidate minus current (SE); verdict {r['verdict']}")
        for v in VERSIONS:
            m = r[v]
            print(f"  {v}: " + "  ".join(f"{m[k]['diff']:+.5f} ({m[k]['se']:.5f}) n={m[k]['n']}" for k in m if k[0].isdigit()))
    print(f"wrote {OUT / name}; done {time.time() - t0:.0f}s")


def check_log():
    """Convert the live log for games before the window; counts only, no outcome read."""
    acc = {}
    for kind in ("flag", "close"):
        x = live_snaps(kind, before=HOLDOUT_AFTER, acc=acc)
        acc[f"{kind}_by_market_book"] = {f"{m}|{b}": int(n) for (m, b), n in x.groupby(["market", "book"]).size().items()}
        acc[f"{kind}_sides"] = x["side"].value_counts().to_dict()
        assert set(x.columns) == {"game_id", "player", "market", "line", "side", "price", "book"}
    print(json.dumps(acc, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tuning", "holdout"], default="tuning")
    ap.add_argument("--dry-run", type=int, default=None, help="holdout code on a tuning season (2023-2025)")
    ap.add_argument("--again", action="store_true", help="re-read the holdout (only on Ryan's say-so)")
    ap.add_argument("--check-log", action="store_true", help="convert the live log before the window; counts only")
    a = ap.parse_args()
    if a.check_log:
        check_log()
    elif a.stage == "holdout":
        run_holdout(a.dry_run, a.again)
    else:
        run_tuning()


if __name__ == "__main__":
    main()
