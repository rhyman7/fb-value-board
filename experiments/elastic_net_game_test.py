"""Pre-set test: elastic net (ridge + Lasso) in place of ridge in the game model (Nov 29, 2026).

    PFF_DATA_DIR=<pff-data clone> python experiments/elastic_net_game_test.py

Plan, written before any run: Project doc claude/plan-elastic-net-game-model-test-2026-11-29.md.
This script was written before its first run. Expected result, said in the plan: nothing kept.

Candidates (each judged on its own; everything else as on the board):
  E1  NFL margin: step 1's ridge (result on MARGIN_FEATS, no intercept) becomes an elastic net.
  E2  NFL total: the total ridge becomes an elastic net (the 0.05 weight cap stays).
  E3  College margin: the market-residual stack (cfbmodel.model.market_residual) becomes an
      elastic net, with its recency weights.
  E4  College total: the total ridge becomes an elastic net (the college cap stays).

The elastic net minimises  sum w r^2 + lam*|b|^2 + 2*lam*rho/(1-rho)*|b|_1  on inputs standardised as
the board does, so rho = 0 is exactly the board's ridge at penalty lam (see ENet below).
Settings, fixed here before the run (the plan said "five values around the board's current one";
at the board's own penalties the Lasso part is too small to zero anything, so the grid runs upward):
  rho (share of Lasso)  {0.25, 0.5, 0.75}
  lam                   board penalty x {0.25, 1, 4, 16, 64}
Chosen on tuning alone: among the 15 settings better than the board on every tuning measure, the
lowest tuning average miss (totals: lowest tuning average total miss). None: nothing goes to the
holdout, nothing is kept.

Measures (against today's board on the same games, paired by game):
  margin  average miss, RMS miss, side win rate at the closing spread (pushes and ties out), and the
          bet-time average miss (last week's quarterbacks, no injury inputs; college also no wind)
  total   average miss, RMS miss, over/under win rate at the closing total
Periods: NFL tuning 2014-18, holdout 2019-25; college tuning 2017-19, holdout 2021-25 (FBS games).
2026 reported, not judged.
Rule (Project instructions): kept only if better on every measure on tuning and holdout and the
holdout average miss better by at least 1 paired SE. Mixed: a trade-off for Ryan. Kept = provisional.
Props check: only for a candidate that passes (the player projections take margin and total).
Reported, not judged: which inputs the chosen setting zeroes, by season.

Writes experiments/out/elastic_net_game_test.json.
"""
from __future__ import annotations

import contextlib
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

OUT = HERE / "out" / "elastic_net_game_test.json"
RHOS = (0.25, 0.5, 0.75)
MULTS = (0.25, 1.0, 4.0, 16.0, 64.0)
PERIODS = {"nfl": ((2014, 2018), (2019, 2025)), "cfb": ((2017, 2019), (2021, 2025))}


class ENet:
    """Drop-in for model.Linear: same standardising, elastic net in place of ridge."""

    def __init__(self, lam: float, rho: float, intercept: bool):
        self.lam, self.rho, self.intercept = lam, rho, intercept

    def fit(self, X, y, w=None):
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        self.mu = np.average(X, axis=0, weights=w) if self.intercept else np.zeros(X.shape[1])
        self.sd = np.sqrt(np.average((X - self.mu) ** 2, axis=0, weights=w))
        self.sd[self.sd == 0] = 1.0
        Z = (X - self.mu) / self.sd
        self.y0 = np.average(y, weights=w) if self.intercept else 0.0
        # sklearn: (1/(2 sum w')) sum w' r^2 + a*rho|b|_1 + a(1-rho)/2 |b|^2 with w' summing to n.
        # Times 2*sum(w): sum w r^2 + 2a*rho*sum(w)|b|_1 + a(1-rho)*sum(w)|b|^2, so the ridge part
        # equals lam|b|^2 when a = lam / (sum(w) (1 - rho)).
        a = self.lam / (w.sum() * (1 - self.rho))
        en = ElasticNet(alpha=a, l1_ratio=self.rho, fit_intercept=False, max_iter=20000, tol=1e-7)
        en.fit(Z, y - self.y0, sample_weight=w)
        self.beta = en.coef_.copy()
        return self

    def predict(self, X):
        return self.y0 + ((X - self.mu) / self.sd) @ self.beta

    def raw_coefs(self, names):
        return dict(zip(names, (self.beta / self.sd).round(4)))


@contextlib.contextmanager
def patched(module, real, role: str, lam_mult: float, rho: float):
    """Swap module.Linear for one role only. Roles: 'margin' (no intercept, not the stack),
    'total' (intercept), 'stack' (college market-residual, alpha == STACK_ALPHA)."""
    from cfbmodel import config as CC

    def factory(alpha=20.0, intercept=True):
        is_stack = module.__name__.startswith("cfbmodel") and not intercept and alpha == CC.STACK_ALPHA
        r = "total" if intercept else ("stack" if is_stack else "margin")
        if r == role:
            return ENet(alpha * lam_mult, rho, intercept)
        return real(alpha, intercept)

    module.Linear = factory
    try:
        yield
    finally:
        module.Linear = real


# ---------------------------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------------------------

def nfl_frames():
    cache = HERE.parent / "data" / "raw" / "elastic_net_nfl_frames.pkl"   # not committed
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    from nflmodel import data, extra, game_roles, injuries, model, overrides, pff_qb, players, players_data, roles, weather
    from nflmodel.features_ext import PRODUCTION_METRICS, ExtRatingEngine
    games, tg, qb, _ = data.load_all(refresh=False, verbose=False, with_stats=True)
    ov = overrides.load()
    games = overrides.apply_starters(games, ov, verbose=False)
    te, qe = extra.load_extra(refresh_current=False, verbose=False)
    games = weather.fill_wind(games, verbose=False)
    inj = injuries.load_injuries(games, refresh_current=False, verbose=False, overrides=ov)
    engine = ExtRatingEngine(tg, qb, te, qe, extra_metrics=PRODUCTION_METRICS, games=games,
                             qb_prior_model=pff_qb.load(qb, sorted(games.season.unique())))
    base = model.build_frame(games, engine, injuries=inj)
    f0, _ = model.walk_forward(base)
    pg, pinfo = players_data.load_player_games(refresh_current=False, verbose=False)
    avail = players.load_availability(refresh_current=False, verbose=False)
    R = roles.load_all(games, refresh_current=False, verbose=False)
    rows = players.player_rows(players.team_games(f0, pg), pg, avail, pinfo)
    rows = overrides.apply_out(rows, ov) if ov is not None else rows
    close = game_roles.attach(base, game_roles.team_features(rows, R, avail))
    blind = games.assign(home_qb_id=np.nan, away_qb_id=np.nan)
    early = model.build_frame(blind, engine)
    pickle.dump((close, early), open(cache, "wb"))
    return close, early


def cfb_frames():
    cache = HERE.parent / "data" / "raw" / "elastic_net_cfb_frames.pkl"   # not committed
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    import cfb_outside_ratings_test as T
    close, early = T.frames()
    pickle.dump((close, early), open(cache, "wb"))
    return close, early


# ---------------------------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------------------------

def keep_rows(wf: pd.DataFrame, league: str, kind: str) -> pd.Series:
    line = "spread_line" if kind == "margin" else "total_line"
    k = wf.played.astype(bool) & wf[line].notna()
    if league == "nfl" and "game_type" in wf:
        k &= wf.game_type == "REG"
    if league == "cfb":
        k &= wf.fbs_game == 1
    return k


def measures(board: pd.Series, cand: pd.Series, actual: pd.Series, line: pd.Series, games: pd.Series) -> dict:
    eb, ec = (board - actual).abs(), (cand - actual).abs()
    d = (ec - eb).groupby(games.to_numpy()).sum()
    res = actual - line
    sb, sc = np.sign(board - line), np.sign(cand - line)
    both = (sb != 0) & (sc != 0) & (res != 0)
    return {"n": int(len(eb)), "mae_board": float(eb.mean()), "mae_cand": float(ec.mean()), "d_mae": float((ec - eb).mean()),
            "se_d_mae": float(d.std(ddof=1) * np.sqrt(len(d)) / len(eb)),
            "rmse_board": float(np.sqrt(((board - actual) ** 2).mean())), "rmse_cand": float(np.sqrt(((cand - actual) ** 2).mean())),
            "n_side": int(both.sum()), "win_board": float((np.sign(res[both]) == sb[both]).mean()),
            "win_cand": float((np.sign(res[both]) == sc[both]).mean()), "sides_changed": int((sb[both] != sc[both]).sum())}


def run_wf(league: str, df: pd.DataFrame, role: str | None, mult: float = 1.0, rho: float = 0.0):
    if league == "nfl":
        from nflmodel import model as M
    else:
        from cfbmodel import model as M
    real = M.Linear
    if role is None:
        return M.walk_forward(df)
    with patched(M, real, role, mult, rho):
        return M.walk_forward(df)


def compare(league: str, kind: str, close_b, close_c, early_b=None, early_c=None) -> dict:
    proj = "proj_margin" if kind == "margin" else "proj_total"
    actual = "result" if kind == "margin" else "total"
    line = "spread_line" if kind == "margin" else "total_line"
    out = {}
    tune, hold = PERIODS[league]
    for name, (lo, hi) in (("tuning", tune), ("holdout", hold), ("2026", (2026, 2026))):
        k = keep_rows(close_b, league, kind) & close_b.season.between(lo, hi) & close_b[proj].notna() & close_c[proj].notna()
        m = measures(close_b.loc[k, proj], close_c.loc[k, proj], close_b.loc[k, actual], close_b.loc[k, line], close_b.loc[k, "game_id"])
        r = {"close": m}
        if early_b is not None:
            ke = keep_rows(early_b, league, kind) & early_b.season.between(lo, hi) & early_b[proj].notna() & early_c[proj].notna()
            r["bettime"] = measures(early_b.loc[ke, proj], early_c.loc[ke, proj], early_b.loc[ke, actual], early_b.loc[ke, line], early_b.loc[ke, "game_id"])
        out[name] = r
    return out


def better_flags(r: dict, kind: str) -> dict:
    c = r["close"]
    f = {"avg miss": c["mae_cand"] < c["mae_board"], "RMS miss": c["rmse_cand"] < c["rmse_board"],
         ("side win rate" if kind == "margin" else "over/under win rate"): c["win_cand"] > c["win_board"]}
    if "bettime" in r:
        f["bet-time avg miss"] = r["bettime"]["mae_cand"] < r["bettime"]["mae_board"]
    return f


def zeroed(info: dict, kind: str) -> dict:
    key = {"margin": "margin_coefs", "total": "total_coefs", "stack": "stack_coefs"}[kind]
    out = {}
    for s, v in info.items():
        c = v.get(key) or {}
        out[s] = sorted(n for n, x in c.items() if x == 0)
    return out


def candidate(league: str, role: str, kind: str, frames) -> dict:
    close, early = frames
    cb, _ = run_wf(league, close, None)
    eb = run_wf(league, early, None)[0] if kind == "margin" else None
    grid = {}
    for rho in RHOS:
        for mult in MULTS:
            cc, info = run_wf(league, close, role, mult, rho)
            ec = run_wf(league, early, role, mult, rho)[0] if kind == "margin" else None
            r = compare(league, kind, cb, cc, eb, ec)
            fl = better_flags(r["tuning"], kind)
            grid[f"rho={rho}, x{mult}"] = {"rho": rho, "mult": mult, "result": r, "tuning_better": fl,
                                           "zeroed": zeroed(info, "stack" if role == "stack" else kind)}
            print(league, role, rho, mult, "tuning d_mae %.4f" % r["tuning"]["close"]["d_mae"], fl, flush=True)
    ok = [k for k, g in grid.items() if all(g["tuning_better"].values())]
    out = {"grid": {k: {"tuning": g["result"]["tuning"], "tuning_better": g["tuning_better"]} for k, g in grid.items()},
           "better_on_all_tuning": ok}
    if not ok:
        out["verdict"] = "No setting better than the board on every tuning measure: nothing carried to the holdout, nothing kept."
        return out
    pick = min(ok, key=lambda k: grid[k]["result"]["tuning"]["close"]["mae_cand"])
    g = grid[pick]
    out["chosen"] = pick
    out["result"] = g["result"]
    out["zeroed_by_season"] = g["zeroed"]
    hf = better_flags(g["result"]["holdout"], kind)
    out["holdout_better"] = hf
    h = g["result"]["holdout"]["close"]
    one_se = -h["d_mae"] >= h["se_d_mae"]
    n_better = sum(hf.values()) + sum(g["tuning_better"].values())
    n_all = len(hf) + len(g["tuning_better"])
    if all(hf.values()) and one_se:
        out["verdict"] = "PASSES the rule (props check needed before anything is kept)"
    elif all(hf.values()):
        out["verdict"] = f"Trade-off: better on all {n_all}, holdout average miss gain under 1 SE"
    else:
        out["verdict"] = f"Trade-off: better on {n_better} of {n_all}"
    return out


def main():
    res = {"plan": "claude/plan-elastic-net-game-model-test-2026-11-29.md"}
    nf = nfl_frames()
    res["E1 NFL margin"] = candidate("nfl", "margin", "margin", nf)
    print("E1", res["E1 NFL margin"]["verdict"], flush=True)
    res["E2 NFL total"] = candidate("nfl", "total", "total", nf)
    print("E2", res["E2 NFL total"]["verdict"], flush=True)
    cf = cfb_frames()
    res["E3 college margin"] = candidate("cfb", "stack", "margin", cf)
    print("E3", res["E3 college margin"]["verdict"], flush=True)
    res["E4 college total"] = candidate("cfb", "total", "total", cf)
    print("E4", res["E4 college total"]["verdict"], flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
