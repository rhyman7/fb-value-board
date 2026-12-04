"""Pre-set test: a Benter-style log-odds second step for NFL moneylines.

    python experiments/nfl_ml_logodds_test.py

Plan (written before this run, Dec 3, 2026): Project doc
claude/plan-nfl-moneyline-logodds-step-test-2026-12-03.md. Research only: nothing here changes the
board, its bets, tiers or stakes.

Versions of the home team's win chance (ties set aside), each fitted walk-forward (season S uses
only seasons from 2010 to S-1):
  current  the board's h_win from bets.curves(source="proj")
  A        logit p = a + b*logit(fair_ml)                      (market correction only)
  B        logit p = a + b*logit(fair_ml) + c*logit(p_raw)     p_raw = curves(source="model") h_win
  C        logit p = a + b*logit(fair_ml) + c*logit(current)
fair_ml: the market's no-vig moneyline chance, power method (odds.no_vig_power), as the board uses.
Final-week games (config.FINAL_WEEK_MARKET) use the market-only number in every version.

Measures (tuning 2014-2018, holdout 2019-2025), candidate minus current, paired by game, SE
clustered by season-week: Brier, log loss, and the return of the EV>0 moneyline sides at the
closing moneyline, flat 1 unit (paired difference of per-game profit). Keep rule: better on all
three, both periods, holdout by at least 1 SE. Reported only: largest calibration gap by tenth,
number of bets, return by price band.

Writes experiments/out/nfl_ml_logodds/results.json.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import nfl_segments as S  # noqa: E402
from nflmodel import bets as B, config as C, odds as O  # noqa: E402

warnings.filterwarnings("ignore")
OUT = HERE / "out" / "nfl_ml_logodds" / "results.json"
TUNE = range(C.FIRST_TEST_SEASON, C.HOLDOUT_FROM)
HOLD = range(C.HOLDOUT_FROM, 2026)
FIT_FROM = 2010


def build() -> pd.DataFrame:
    R = S.build()
    games, frame = R["games"], R["frame"]
    rows = []
    for s in sorted(frame.season.unique()):
        s = int(s)
        if s < FIT_FROM or s > 2025:
            continue
        f = frame[(frame.season == s) & frame.played & frame.spread_line.notna()
                  & frame.home_moneyline.notna() & frame.away_moneyline.notna()].reset_index(drop=True)
        if f.empty:
            continue
        dist = dict(R["dists"].get(s) or B.fit_distribution(games, s))
        dist.pop("win_adj", None)        # "current" is the board before version C (config.NFL_WIN_ADJ)
        cur = B.curves(f, dist, "proj")
        raw = B.curves(f, dist, "model")
        tie = cur["tie"]
        fair, _ = O.no_vig_power(f.home_moneyline.to_numpy(float), f.away_moneyline.to_numpy(float))
        rows.append(pd.DataFrame({
            "game_id": f.game_id, "season": s, "week": f.week, "result": f.result.to_numpy(float),
            "hml": f.home_moneyline.to_numpy(float), "aml": f.away_moneyline.to_numpy(float),
            "final_week": f.get("final_week", pd.Series(False, index=f.index)).fillna(False).astype(bool).to_numpy(),
            "fair": fair, "cur": cur["h_win"] / (1 - tie), "raw": raw["h_win"] / (1 - raw["tie"]),
        }))
    d = pd.concat(rows, ignore_index=True)
    d = d[d.result != 0].reset_index(drop=True)          # ties set aside
    d["y"] = (d.result > 0).astype(float)
    return d


FEATS = {"A": ["fair"], "B": ["fair", "raw"], "C": ["fair", "cur"]}


def fit(x: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = np.c_[np.ones(len(x)), *[logit(np.clip(x[c], 1e-4, 1 - 1e-4)) for c in cols]]
    y = x.y.to_numpy()

    def nll(w):
        p = np.clip(expit(X @ w), 1e-9, 1 - 1e-9)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    w0 = np.zeros(X.shape[1]); w0[1] = 1.0
    return minimize(nll, w0, method="BFGS").x


def predict(x: pd.DataFrame, cols: list[str], w: np.ndarray) -> np.ndarray:
    X = np.c_[np.ones(len(x)), *[logit(np.clip(x[c], 1e-4, 1 - 1e-4)) for c in cols]]
    return expit(X @ w)


def walk(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    d = d.copy()
    weights = {}
    for v, cols in FEATS.items():
        d[v] = np.nan
        for s in range(C.FIRST_TEST_SEASON, 2026):
            tr = d[(d.season >= FIT_FROM) & (d.season < s) & ~d.final_week]
            w = fit(tr, cols)
            weights.setdefault(v, {})[s] = [round(float(z), 4) for z in w]
            m = d.season == s
            d.loc[m, v] = predict(d[m], cols, w)
        d.loc[d.final_week, v] = d.loc[d.final_week, "fair"]
    d.loc[d.final_week, "cur"] = d.loc[d.final_week, "fair"]   # the board's final week is market-only
    return d, weights


def ml_profit(d: pd.DataFrame, p: str) -> pd.Series:
    """Per game: profit of the EV>0 moneyline side(s) at the closing moneyline, flat 1 unit."""
    ph = d[p].to_numpy()
    hd, ad = O.american_to_decimal(d.hml.to_numpy()), O.american_to_decimal(d.aml.to_numpy())
    evh, eva = ph * hd - 1, (1 - ph) * ad - 1
    y = d.y.to_numpy()
    prof = np.where(evh > 0, np.where(y == 1, hd - 1, -1.0), 0.0) + np.where(eva > 0, np.where(y == 0, ad - 1, -1.0), 0.0)
    nb = (evh > 0).astype(int) + (eva > 0).astype(int)
    return pd.Series(prof, index=d.index), pd.Series(nb, index=d.index)


def clustered_se(diff: pd.Series, clusters: pd.Series) -> float:
    """SE of the mean of `diff`, clustered (sum of residuals within each cluster)."""
    m = diff.mean()
    g = (diff - m).groupby(clusters).sum()
    G, n = len(g), len(diff)
    return float(np.sqrt(G / (G - 1) * (g ** 2).sum()) / n) if G > 1 else float("nan")


def cal_gap(y, p) -> float:
    b = np.clip((p * 10).astype(int), 0, 9)
    df = pd.DataFrame({"y": y, "p": p, "b": b}).groupby("b").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    df = df[df.n >= 20]
    return float((df.y - df.p).abs().max())


def band(price):
    return pd.cut(price, [-1e9, -300, -151, 150, 299, 1e9], labels=["-300 or shorter", "-299 to -151", "-150 to +150", "+151 to +299", "+300 or longer"])


def period(d: pd.DataFrame, rng) -> dict:
    x = d[d.season.isin(rng)].copy()
    cl = x.season.astype(str) + "-" + x.week.astype(str)
    out = {"games": int(len(x))}
    base_prof, base_n = ml_profit(x, "cur")
    for v in ["cur", "A", "B", "C"]:
        p = x[v].to_numpy(); y = x.y.to_numpy()
        br = (p - y) ** 2
        ll = -(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))
        prof, nb = ml_profit(x, v)
        r = {"brier": round(float(br.mean()), 5), "logloss": round(float(ll.mean()), 5),
             "bets": int(nb.sum()), "ml_return_per_bet": round(float(prof.sum() / max(nb.sum(), 1)), 4),
             "cal_gap": round(cal_gap(y, p), 4)}
        if v != "cur":
            pc = x.cur.to_numpy()
            dbr = pd.Series(br - (pc - y) ** 2, index=x.index)
            dll = pd.Series(ll - (-(y * np.log(np.clip(pc, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - pc, 1e-9, 1)))), index=x.index)
            dpr = prof - base_prof                         # per-game profit difference (units per game)
            r["vs_current"] = {
                "brier": [round(float(dbr.mean()), 5), round(clustered_se(dbr, cl), 5)],
                "logloss": [round(float(dll.mean()), 5), round(clustered_se(dll, cl), 5)],
                "profit_per_game": [round(float(dpr.mean()), 4), round(clustered_se(dpr, cl), 4)],
            }
        # by price band of the side bet (EV>0 sides)
        pb = {}
        ph = x[v].to_numpy()
        hd, ad = O.american_to_decimal(x.hml.to_numpy()), O.american_to_decimal(x.aml.to_numpy())
        sides = pd.concat([
            pd.DataFrame({"price": x.hml, "ev": ph * hd - 1, "prof": np.where(y == 1, hd - 1, -1.0)}),
            pd.DataFrame({"price": x.aml, "ev": (1 - ph) * ad - 1, "prof": np.where(y == 0, ad - 1, -1.0)})])
        sides = sides[sides.ev > 0]
        for k, g in sides.groupby(band(sides.price), observed=True):
            pb[str(k)] = {"bets": int(len(g)), "return": round(float(g.prof.mean()), 4)}
        r["by_band"] = pb
        out[v] = r
    return out


def verdict(res: dict) -> dict:
    out = {}
    for v in ["A", "B", "C"]:
        ok = True
        for per in ("tuning", "holdout"):
            vc = res[per][v]["vs_current"]
            for m in ("brier", "logloss"):
                mean, se = vc[m]
                ok &= mean < 0 if per == "tuning" else mean < -se
            mean, se = vc["profit_per_game"]
            ok &= mean > 0 if per == "tuning" else mean > se
        out[v] = "keep" if ok else "not kept"
    return out


def main():
    d = build()
    d, weights = walk(d)
    res = {"tuning": period(d, TUNE), "holdout": period(d, HOLD), "weights": {v: {str(k): w for k, w in ws.items()} for v, ws in weights.items()}}
    res["verdict"] = verdict(res)
    res["counts"] = {"games_scored": int(d.season.between(C.FIRST_TEST_SEASON, 2025).sum()),
                     "final_week_games": int((d.final_week & d.season.between(C.FIRST_TEST_SEASON, 2025)).sum())}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("verdict", "counts")}, indent=1))
    for per in ("tuning", "holdout"):
        for v in ["cur", "A", "B", "C"]:
            r = res[per][v]
            print(per, v, {k: r[k] for k in ("brier", "logloss", "bets", "ml_return_per_bet", "cal_gap")}, r.get("vs_current", ""))


if __name__ == "__main__":
    main()
