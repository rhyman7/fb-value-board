"""College's own side-and-total correlation for the Parlays page (Dec 1, 2026).

The college Parlays page priced a side with the same game's total through the NFL values in
data/parlay_corr.json (gg|fav|over|0-3 / 3.5-7 / 7.5+). College big favorites are far more
linked to the over than NFL ones: at a 21+ point spread the favorite covers with the over, or
the underdog with the under, about 60% of the time at the closing numbers.

This fits one correlation per college spread bucket the same way experiments/parlay_corr.py
fits the NFL pairs (propsim.fit_rhos; each leg 0.5 at the closing line, pushes and pick'ems
left out):

  buckets   0-3, 3.5-7, 7.5-13, 13.5-20.5, 21+   (keys gg|fav|over|<bucket>)
  test      fitted on 2015-2020, scored on 2021 on against the NFL values: log loss and Brier
            of the four-way outcome (favorite/underdog x over/under), paired by game, and the
            predicted chance of favorite + over against what happened, per bucket
  board     refitted on every finished season (2015 through the last full one) and written to
            data/cfb/parlay_corr.json, which parlays.correlations() lays over the NFL game pairs
            for college legs

Plan and result (passed: holdout log loss -0.00395 +- 0.00120, every bucket within 2 SE):
claude/plan-cfb-parlay-side-total-correlation-2026-12-01.md and
claude/cfb-parlay-side-total-correlation-results-2026-12-01.md in the Project. PROPS.md,
"College side-and-total correlation".

    python experiments/cfb_parlay_corr.py
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfbmodel import data  # noqa: E402
from nflmodel import config as C, propsim as S  # noqa: E402

BOARD = C.ROOT / "data" / "cfb" / "parlay_corr.json"
NFL = C.ROOT / "data" / "parlay_corr.json"
OUT = Path(__file__).resolve().parent / "out" / "cfb_parlay_corr.json"
TUNE_LAST = 2020
BUCKETS = ["0-3", "3.5-7", "7.5-13", "13.5-20.5", "21+"]


def bucket(s):
    """College spread buckets (absolute closing spread). Same edges as bucket() for college legs in site/parlays.html."""
    s = np.abs(np.asarray(s, float))
    return np.select([s <= 3, s <= 7, s <= 13, s <= 20.5], BUCKETS[:4], BUCKETS[4])


def nfl_bucket(s):
    s = np.abs(np.asarray(s, float))
    return np.where(s <= 3, "0-3", np.where(s <= 7, "3.5-7", "7.5+"))


def pairs(games: pd.DataFrame) -> pd.DataFrame:
    """One pair per game: the favorite covers the closing spread, the game goes over the closing total."""
    g = games[games.home_score.notna() & games.spread_line.notna() & games.total_line.notna() & (games.spread_line != 0)]
    res = g.home_score - g.away_score
    tot = g.home_score + g.away_score
    fc = np.where(g.spread_line > 0, res - g.spread_line, g.spread_line - res)   # spread_line: home favoured by
    ov = (tot - g.total_line).to_numpy()
    ok = (fc != 0) & (ov != 0)
    return pd.DataFrame({"game_id": g.game_id.to_numpy()[ok], "season": g.season.to_numpy()[ok],
                         "spread": g.spread_line.abs().to_numpy()[ok],
                         "fc": (fc[ok] > 0).astype(float), "ov": (ov[ok] > 0).astype(float)})


def fit(x: pd.DataFrame) -> dict:
    pr = pd.DataFrame({"key": "gg|fav|over|" + pd.Series(bucket(x.spread), index=x.index),
                       "p_a": 0.5, "p_b": 0.5, "hit_a": x.fc, "hit_b": x.ov})
    return S.fit_rhos(pr)


def quad(rho: np.ndarray) -> np.ndarray:
    """Chances of favorite+over, favorite+under, underdog+over, underdog+under with both legs at 0.5."""
    p = S.joint_over(np.full(len(rho), 0.5), np.full(len(rho), 0.5), rho)
    return np.c_[p, 0.5 - p, 0.5 - p, p]


def score(x: pd.DataFrame, rho_new: np.ndarray, rho_old: np.ndarray) -> dict:
    y = np.c_[x.fc * x.ov, x.fc * (1 - x.ov), (1 - x.fc) * x.ov, (1 - x.fc) * (1 - x.ov)]
    out = {"games": int(len(x))}
    for name, f in (("log_loss", lambda P: -np.log((P * y).sum(1))), ("brier", lambda P: ((P - y) ** 2).sum(1))):
        a, b = f(quad(rho_old)), f(quad(rho_new))
        d = b - a
        out[name] = {"nfl_values": round(float(a.mean()), 5), "college": round(float(b.mean()), 5),
                     "diff": round(float(d.mean()), 5), "se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 5)}
    p_new, p_old = quad(rho_new)[:, 0], quad(rho_old)[:, 0]
    k = bucket(x.spread)
    out["buckets"] = []
    for b_ in BUCKETS:
        m = k == b_
        a = float((x.fc * x.ov)[m].mean())
        se = float(np.sqrt(a * (1 - a) / m.sum()))
        out["buckets"].append({"bucket": b_, "n": int(m.sum()), "actual": round(a, 4), "se": round(se, 4),
                               "nfl_values": round(float(p_old[m].mean()), 4), "college": round(float(p_new[m].mean()), 4)})
    return out


def main():
    games = data.load_all(refresh=False, verbose=False)[0]
    x = pairs(games)
    nfl = json.loads(NFL.read_text())["pairs"]
    old = np.array([nfl.get(f"gg|fav|over|{b}", [0.0])[0] for b in nfl_bucket(x.spread)])

    tune = fit(x[x.season <= TUNE_LAST])
    new = np.array([tune.get(f"gg|fav|over|{b}", [0.0])[0] for b in bucket(x.spread)])
    rep = {"fitted_on": [int(x.season.min()), TUNE_LAST], "rhos_tuning": tune,
           "tuning": score(x[x.season <= TUNE_LAST], new[(x.season <= TUNE_LAST).to_numpy()], old[(x.season <= TUNE_LAST).to_numpy()]),
           "holdout": score(x[x.season > TUNE_LAST], new[(x.season > TUNE_LAST).to_numpy()], old[(x.season > TUNE_LAST).to_numpy()])}

    # The board's values: every finished season. College seasons end in January, so the
    # current season counts once the calendar year has moved past it.
    today = dt.date.today()
    last_full = today.year - 1 if today.month >= 2 else today.year - 2
    every = fit(x[x.season <= last_full])
    BOARD.write_text(json.dumps({"fitted_on": [int(x.season.min()), last_full], "shrink": S.SHRINK,
                                 "min_pairs": S.MIN_PAIRS, "buckets": BUCKETS, "pairs": every}, indent=1) + "\n")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1) + "\n")
    for part in ("tuning", "holdout"):
        r = rep[part]
        print(f"{part}: {r['games']} games; log loss {r['log_loss']['diff']:+.5f} ± {r['log_loss']['se']:.5f}, "
              f"Brier {r['brier']['diff']:+.5f} ± {r['brier']['se']:.5f} (college values minus NFL values)")
        for b_ in r["buckets"]:
            print(f"  {b_['bucket']:<10}{b_['n']:>6}  happened {b_['actual']:.3f} ± {b_['se']:.3f}  NFL values {b_['nfl_values']:.3f}  college {b_['college']:.3f}")
    print("board values:", {k: v[0] for k, v in every.items()})
    print(f"wrote {BOARD} and {OUT}")


if __name__ == "__main__":
    main()
