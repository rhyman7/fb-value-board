"""Expected kneel-downs for the starting quarterback, for pricing his rush-attempts prop.

The books settle rush attempts on the official box score, which counts a kneel-down; the
projections are for his runs without them (players_data.SETTLE). Tested Nov 9, 2026
(experiments/qb_kneel_proj_test.py; PROPS.md "Quarterback rushing projections on the official
line"): adding the expected kneels made the rush-attempts projection better on every measure
(RMSE 2.25 -> 2.10 tuning, 2.64 -> 2.49 holdout; Brier at the 2025 lines -0.008 / -0.012), and
taking their yards off rushing yards made that worse on every measure. So only attempts move, and
only where the number meets a book's line (props.py); `carries_proj`, the Players tab and every
model input are untouched.

    k = a + b * wp, floored at 0      wp = Phi(projected margin / 13.5), his team's chance of winning

a and b are least squares on projected starters' starts in every earlier season (walk-forward).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

SD = 13.5            # points: turns the game model's margin into a chance of winning
MIN_STARTS = 200     # fewer earlier starts than this: no adjustment
# The board adds kneels_proj to the projected starter's rush-attempts prop. False: every
# kneels_proj is 0 (the whats_live row nfl-qb-rush-attempts-kneels flips this, so its reach check
# fails if kneels stop reaching the quarterbacks; fix H13, Dec 14, 2026).
APPLY = True


def attach(table: pd.DataFrame, pg: pd.DataFrame) -> pd.DataFrame:
    """The player table with each quarterback's kneel-downs in the game (0 for everyone else, and
    for box scores cached without the column)."""
    if "kneels" not in pg:
        return table.assign(kneels=0.0)
    k = pg[["game_id", "player_id", "kneels"]].drop_duplicates(["game_id", "player_id"])
    t = table.drop(columns=["kneels"], errors="ignore").merge(k, on=["game_id", "player_id"], how="left")
    t["kneels"] = t["kneels"].fillna(0.0).where(t["group"] == "QB", 0.0)
    return t


def fit(starts: pd.DataFrame) -> tuple[float, float]:
    """(a, b) from starts with columns wp and kneels."""
    X = np.c_[np.ones(len(starts)), starts["wp"].to_numpy(float)]
    a, b = np.linalg.lstsq(X, starts["kneels"].to_numpy(float), rcond=None)[0]
    return float(a), float(b)


def _wp(t: pd.DataFrame) -> pd.Series:
    return pd.Series(norm.cdf(t["margin"].fillna(0.0).to_numpy(float) / SD), index=t.index)


def project(table: pd.DataFrame, proj: pd.DataFrame | None = None) -> pd.DataFrame:
    """Adds kneels_proj: the projected starter's expected kneel-downs, each season from the seasons
    before it; 0 for everyone else. `table` needs kneels (attach), margin, att_share, started,
    played; the fit uses its starts (att_share > 0.5 and started, in played games).

    `proj`: the rows to add kneels_proj to, if not `table` itself. The board passes its projections
    (players.walk_forward), whose att_share is 1 for the projected starter. The player table's
    att_share is the actual share, blank for a game not yet played, so before fix H13 (Dec 14, 2026)
    no upcoming quarterback qualified and the board priced every rush-attempts prop with 0 kneels."""
    t = table.copy()
    wp = _wp(t)
    qb1 = (t["group"] == "QB") & (t["att_share"] > 0.5)
    starts = qb1 & (t["started"] == 1) & t["played"].astype(bool)
    out = t if proj is None else proj.copy()
    out["kneels_proj"] = 0.0
    if not APPLY:
        return out
    owp = wp if proj is None else _wp(out)
    oqb1 = qb1 if proj is None else (out["group"] == "QB") & (out["att_share"] > 0.5)
    for s in sorted(out["season"].unique()):
        tr = starts & (t["season"] < s)
        if tr.sum() < MIN_STARTS:
            continue
        a, b = fit(pd.DataFrame({"wp": wp[tr], "kneels": t.loc[tr, "kneels"]}))
        m = oqb1 & (out["season"] == s)
        out.loc[m, "kneels_proj"] = (a + b * owp[m]).clip(lower=0.0)
    return out
