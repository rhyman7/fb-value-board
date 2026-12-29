"""Scoring for experiments/steadier_new_projections_test.py (Dec 29, 2026). See that file for the rule."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from nflmodel import players_ml as ML, propbackfill as B  # noqa: E402
from nflmodel.scoring import murphy_pair  # noqa: E402
import steadier_new_projections_test as T  # noqa: E402

TD_POS = ("QB", "RB", "WR", "TE")


def cmp(e0, e1, gid, root=False) -> dict:
    """Candidate minus current with a paired standard error clustered by game. Negative diff is better."""
    e0, e1 = np.asarray(e0, float), np.asarray(e1, float)
    n = len(e0)
    if n == 0:
        return {"n": 0}
    d = e1 - e0
    cl = pd.Series(d).groupby(np.asarray(gid)).sum()
    scale = float(cl.std(ddof=1) * np.sqrt(len(cl)) / n)
    if root:
        r0, r1 = float(np.sqrt(e0.mean())), float(np.sqrt(e1.mean()))
        return {"n": n, "games": int(len(cl)), "now": r0, "candidate": r1, "diff": r1 - r0, "se": scale / (2 * r0)}
    return {"n": n, "games": int(len(cl)), "now": float(e0.mean()), "candidate": float(e1.mean()), "diff": float(d.mean()), "se": scale}


def aligned(base: pd.DataFrame, cand: pd.DataFrame) -> pd.DataFrame:
    """cand in base's row order (the two arms hold the same player-games)."""
    if (base[T.KEY].to_numpy() == cand[T.KEY].to_numpy()).all():
        return cand
    c = cand.drop_duplicates(T.KEY).set_index(T.KEY).reindex(pd.MultiIndex.from_frame(base[T.KEY])).reset_index()
    assert c[[k for k in ("season",) if k in c]].notna().all().all(), "arms hold different player-games"
    return c


def scored(base: pd.DataFrame, groups, per) -> np.ndarray:
    return (base["played"].astype(bool) & (base["active"] == 1) & base["group"].isin(groups) & base["season"].between(*per)).to_numpy()


def rmse(base, cand, stat, groups, per) -> dict:
    k = scored(base, groups, per) & base[stat].notna().to_numpy()
    y = base[stat].to_numpy(float)[k]
    return cmp((base[stat + "_proj"].to_numpy(float)[k] - y) ** 2, (cand[stat + "_proj"].to_numpy(float)[k] - y) ** 2,
               base["game_id"].to_numpy()[k], root=True)


def chance(x) -> np.ndarray:
    return 1 - np.exp(-(x["rec_td_proj"].fillna(0) + x["rush_td_proj"].fillna(0)).clip(lower=0).to_numpy(float))


def anytime(base, cand, per) -> dict:
    hit = ((base["rec_td"].fillna(0) + base["rush_td"].fillna(0)) > 0).to_numpy(float)
    c0, c1 = chance(base), chance(cand)
    k = scored(base, TD_POS, per) & (c0 >= 0.05)
    r = cmp((c0[k] - hit[k]) ** 2, (c1[k] - hit[k]) ** 2, base["game_id"].to_numpy()[k])
    if k.sum():
        r["murphy"] = murphy_pair(c0[k], c1[k], hit[k])
    return r


# ------------------------------------------------------------------ spread

def _te(x, stat, season, groups):
    tr, te = T.split(x, stat, season, groups)
    te = te[te["played"].astype(bool) & (te["active"] == 1)].sort_values(T.KEY)
    return tr, te


def rowdrop_moves(x: pd.DataFrame, form: str, season: int, stat: str, groups) -> pd.DataFrame:
    """Per scored row of the season: the average absolute move over DRAWS draws of DROP_N training rows left out.
    The rows left out are chosen by key from the sorted training keys, so both arms leave out the same rows."""
    cols = [f.format(s=stat) for f in ML.feats_for(x)]
    tr, te = _te(x, stat, season, groups)
    full = T.fit_predict(tr, te, cols, stat, form)
    keys = (tr["game_id"].astype(str) + "|" + tr["player_id"].astype(str))
    order = np.sort(keys.to_numpy())
    mv = np.zeros(len(te))
    for i in range(T.DRAWS):
        out = set(np.random.default_rng(5000 + season * 10 + i).choice(order, T.DROP_N, replace=False))
        mv += np.abs(T.fit_predict(tr[~keys.isin(out).to_numpy()], te, cols, stat, form) - full)
    return te[T.KEY].assign(move=mv / T.DRAWS).reset_index(drop=True)


def week_moves(x0: pd.DataFrame, x1: pd.DataFrame, form: str, season: int, stat: str, groups) -> pd.DataFrame:
    """Per scored row of the season: the absolute move when the fit is redone on the training rows as they
    read with the season's last regular-season week taken out (x1). The same rows are scored by both fits."""
    cols = [f.format(s=stat) for f in ML.feats_for(x0)]
    tr0, te = _te(x0, stat, season, groups)
    tr1 = T.split(x1, stat, season, groups)[0]
    return te[T.KEY].assign(move=np.abs(T.fit_predict(tr1, te, cols, stat, form) - T.fit_predict(tr0, te, cols, stat, form))).reset_index(drop=True)


def spread(m0: pd.DataFrame, m1: pd.DataFrame) -> dict:
    j = m0.merge(m1, on=T.KEY, suffixes=("_0", "_1"))
    assert len(j) == len(m0) == len(m1), "spread arms hold different rows"
    return cmp(j["move_0"], j["move_1"], j["game_id"])


# ------------------------------------------------------------------ props

def _models(base, cand, season):
    from air_yards_wopr_test import _models as mk
    return mk(base, cand, season)


def brier(base, cand, kind, stats, groups=None) -> dict:
    """Brier at the DraftKings/FanDuel main lines 2023-25 (two-sided lines), with the books' own and Murphy."""
    import props_real_lines as RL
    got = {"now": [], "cand": []}
    for season in (2023, 2024, 2025):
        snaps = B.load(season, kind)
        if snaps.empty:
            continue
        for k, t, m in zip(("now", "cand"), (base, cand), _models(base, cand, season)):
            x = RL.priced(t, m, snaps, season)
            x = x[x["stat"].isin(stats)].assign(season=season)
            got[k].append(x if groups is None else x[x["group"].isin(groups)])
    key = ["game_id", "nname", "market", "line", "book"]
    b0 = pd.concat(got["now"], ignore_index=True)
    x = pd.concat(got["cand"], ignore_index=True).merge(
        b0[key + ["our_over", "our_under"]].rename(columns={"our_over": "b_over", "our_under": "b_under"}), on=key, how="inner")
    lines = len(x)
    x = x[x["y"] != x["line"]]
    hit = (x["y"] > x["line"]).astype(float).to_numpy()
    ours, was, mkt = (x["our_over"] / (x["our_over"] + x["our_under"])).to_numpy(), (x["b_over"] / (x["b_over"] + x["b_under"])).to_numpy(), x["fair_over"].to_numpy()
    r = cmp((was - hit) ** 2, (ours - hit) ** 2, x["game_id"].to_numpy())
    r.update({"books": float(((mkt - hit) ** 2).mean()), "lines joined": int(lines), "pushes left out": int(lines - len(x)),
              "by_season": {int(s): int(n) for s, n in x.groupby("season").size().items()}, "murphy": murphy_pair(was, ours, hit)})
    return r


def floors(base, cand, kind, markets, groups=None) -> dict:
    """Brier on the alternate rungs the books read at 65-95% (over only), 2023-25."""
    from nfl_pff_prop_inputs_test import rungs
    key = ["game_id", "player_id", "stat", "line", "book"]
    got = {"now": [], "cand": []}
    for season in (2023, 2024, 2025):
        snaps = B.load(season, kind)
        if snaps.empty:
            continue
        for k, t, m in zip(("now", "cand"), (base, cand), _models(base, cand, season)):
            for market in markets:
                r = rungs(t, m, snaps, season, market)
                if not r.empty:
                    got[k].append((r if groups is None else r[r["group"].isin(groups)]).assign(season=season))
    a, b = pd.concat(got["now"], ignore_index=True), pd.concat(got["cand"], ignore_index=True)
    a, b = a[a["y"] != a["line"]].drop_duplicates(key), b[b["y"] != b["line"]].drop_duplicates(key)
    j = a[key + ["y", "our_over", "books", "season"]].merge(b[key + ["our_over"]], on=key, suffixes=("_c", "_n"))
    hit = (j["y"] > j["line"]).astype(float).to_numpy()
    r = cmp((j["our_over_c"].to_numpy() - hit) ** 2, (j["our_over_n"].to_numpy() - hit) ** 2, j["game_id"].to_numpy())
    r.update({"books": float(((j["books"].to_numpy() - hit) ** 2).mean()), "cleared": float(hit.mean()),
              "by_season": {int(s): int(n) for s, n in j.groupby("season").size().items()},
              "murphy": murphy_pair(j["our_over_c"].to_numpy(), j["our_over_n"].to_numpy(), hit)})
    return r


def verdict(m: dict, need_se: bool) -> str:
    """better / worse / flat, and for holdout-type measures whether the gain is 1 SE or more."""
    if not m.get("n"):
        return "no rows"
    if m["diff"] < 0:
        if not need_se:
            return "better"
        return "better, 1 SE+" if (m["se"] > 0 and -m["diff"] >= m["se"]) or (m["se"] == 0) else "better, under 1 SE"
    return "worse" if m["diff"] > 0 else "flat"
