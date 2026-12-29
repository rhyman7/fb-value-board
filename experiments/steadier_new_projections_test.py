"""Pre-set test: a steadier version of the NFL New projections (Dec 29, 2026; follows tracker W16).

    PFF_DATA_DIR=<pff-data clone> python experiments/steadier_new_projections_test.py <stage>

Rule written and saved before any scoring run: Project doc claude/plan-steadier-new-projections-test-2026-12-29.md
(Ryan: "go", Dec 29, 2026). Lead: W16 (claude/w16-new-projections-stability-results-2026-12-29.md): the boosted
step (nflmodel/players_ml.py) is one chain of 400 trees with no averaging, so any change to its training rows
gives a different fit, and a new week of games changes those rows because nflmodel/players.py takes its
position and league averages over every season at once.

A bundle (CONVENTIONS.md, "A bundled test lists each part on its own"), each part judged on its own:
  Part 1, a steadier fit (only the boosted stats change). Two forms, one chosen on tuning:
    1a  average of 8 fits with today's settings, each on a fixed 80% of the training rows. A row is in fit k
        when a hash of (game, player, k) falls under 0.8, so a row's place does not depend on the other rows.
    1b  one stiffer fit: 200 trees, 15 leaves, 400+ rows a leaf, learning rate 0.05, all rows.
  Part 2, old rows stay put (experiments/steadier_p2.py): every all-season average in players.py is taken
        from seasons before the row's own. Reaches every player projection.
  Bundle: the chosen form of Part 1 with Part 2.
Nothing is fitted to choose the 8, the 80% or the stiffer settings.

Projections are scored straight after the boosted step and the Questionable adjustment, as the Dec 28-29
tests were. Tuning 2015-18, holdout 2019-25, prices 2023-25; 2026 reported, not judged.

Spread: the average absolute move in a season's projections (active players who played, pre-Questionable)
when the training rows change in a way that should not matter.
  row-drop  35 random training rows left out of that season's fit, three fixed draws
  week      that season's last regular-season week taken out of the saved player games; the season's fit
            is redone on the changed training rows and scores the same rows

Part 1, 20 measures:
  1-6    RMSE, game-day, tuning: RB carries, RB rushing yards, WR receptions, WR receiving yards,
         RB receptions, RB receiving yards
  7-8    row-drop spread on 2018: RB rushing yards; WR and RB receiving yards
  9-14   the six RMSE measures on the holdout
  15-16  row-drop spread on 2025
  17-18  Brier at the DraftKings/FanDuel main lines 2023-25, rushing yards, receptions and receiving yards
         pooled: closing lines with game-day projections; pricing snapshot with bet-time projections
  19-20  Brier on the floor rungs (alternate rushing and receiving yards rungs the books read at 65-95%;
         receptions has no alternate market), close with game-day and pricing snapshot with bet-time
Part 2, 20 measures, on the projection the board shows:
  1-6    tuning, game-day: QB passing yards RMSE; RB carries RMSE; RB rushing yards RMSE; WR/TE/RB receptions
         RMSE; WR/TE/RB receiving yards RMSE; anytime-TD Brier (QB/RB/WR/TE, current chance 5%+)
  7-8    week spread on 2018: RB rushing yards; WR and RB receiving yards
  9-14   the same six on the holdout;  15-16 week spread on 2025
  17-20  as Part 1's 17-20 with passing yards added
Bundle, 24 measures: Part 2's 20 and Part 1's four row-drop spreads.
The books' Brier and the Murphy decomposition beside every Brier (descriptive only).

Rule, per part: a form is chosen on tuning alone (better than the board on all 8 of its tuning measures; for
  Part 1, if both forms are, the lower 2018 rushing-yards spread). Neither: Part 1's holdout and prices are
  not read. Kept only if better on every measure and each holdout, price and 2025-spread gain >= 1 paired SE
  (clustered by game). Mixed, flat or under 1 SE: a trade-off for Ryan; it does not go live.
  If more than one passes: the bundle; else the one part that passes; both parts but not the bundle: a
  trade-off. Anything kept is provisional (every season here has been used before) and is rechecked on 2027
  weeks 1-8. The sealed 2027 weeks (10 on) are not read.
Check that is not a measure: with a week taken out, every earlier-season row must keep identical inputs under
  Part 2 before Part 2 is scored.

Stages (each writes experiments/out/steadier/<stage>.json; scores and counts only, no PFF rows):
  tables  check  tune1  hold1  part2  bundle  report
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from nflmodel import config as C, players as PL, players_ml as ML, propbackfill as B, props as P  # noqa: E402
from nflmodel.scoring import murphy_pair  # noqa: E402
import steadier_p2  # noqa: E402

OUT = HERE / "out" / "steadier"
WORK = C.RAW / "steadier"                      # scratch tables (never committed: data/raw is ignored)
TUNE, HOLD, NOW = (2015, 2018), (2019, 2025), (2026, 2026)
SPREAD_SEASONS = {2018: 17, 2025: 18}          # season -> its last regular-season week
SPREAD_STATS = {"rush_yds": ("RB",), "rec_yds": ("WR", "RB")}
N_FITS, SHARE, DRAWS, DROP_N = 8, 0.8, 3, 35
P1_RMSE = [("carries", ("RB",)), ("rush_yds", ("RB",)), ("receptions", ("WR",)), ("rec_yds", ("WR",)),
           ("receptions", ("RB",)), ("rec_yds", ("RB",))]
P2_RMSE = [("pass_yds", ("QB",)), ("carries", ("RB",)), ("rush_yds", ("RB",)), ("receptions", ("WR", "TE", "RB")),
           ("rec_yds", ("WR", "TE", "RB"))]
KEY = ["game_id", "player_id"]


# ------------------------------------------------------------------ tables

def build_tables(part2: bool, drop_week: tuple | None = None, whens=("gameday", "bettime")) -> dict:
    """The board's player tables before projection (as experiments/air_yards_wopr_test.tables), with
    players.py as it is or the Part 2 copy, optionally with one (season, week) left out of the player games."""
    from nflmodel import data, extra, game_roles, injuries, model, pff_qb, players_data, roles, weather
    from nflmodel.features_ext import PRODUCTION_METRICS, ExtRatingEngine
    mod = steadier_p2.module() if part2 else PL
    games, tg, qb, _ = data.load_all(refresh=False, verbose=False, with_stats=True)
    te, qe = extra.load_extra(refresh_current=False, verbose=False)
    games = weather.fill_wind(games, verbose=False)
    inj = injuries.load_injuries(games, refresh_current=False, verbose=False)
    prior = pff_qb.load(qb, sorted(games.season.unique()))
    assert prior is not None, "PFF quarterback prior missing: not the production model"
    engine = ExtRatingEngine(tg, qb, te, qe, extra_metrics=PRODUCTION_METRICS, games=games, qb_prior_model=prior)
    base = model.build_frame(games, engine, injuries=inj)
    pg, pinfo = players_data.load_player_games(refresh_current=False, verbose=False)
    if drop_week:
        pg = pg[~((pg["season"] == drop_week[0]) & (pg["week"] == drop_week[1]))]
    avail = PL.load_availability(refresh_current=False, verbose=False)
    rush = injuries.load_pass_rush(games, refresh_current=False, verbose=False)
    R = roles.load_all(games, refresh_current=False, verbose=False)
    f0, _ = model.walk_forward(base)
    rows = mod.player_rows(mod.team_games(f0, pg), pg, avail, pinfo)
    frame, _ = model.walk_forward(game_roles.attach(base, game_roles.team_features(rows, R, avail)))
    out = {"R": R}
    for when in whens:
        out[when] = mod.build(frame, pg, pinfo, avail, inj, rush, games=games, overrides=None, pregame=(when == "bettime"))
    return out


def features(table: pd.DataFrame, R: dict) -> pd.DataFrame:
    """The frame the boosted step reads: the current chain's walk-forward projections plus the role inputs."""
    return ML.add_features(PL.walk_forward(table, first_test=C.FIRST_TEST_SEASON), R)


def cached(name: str, fn):
    WORK.mkdir(parents=True, exist_ok=True)
    p = WORK / f"{name}.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    t = time.time()
    x = fn()
    pickle.dump(x, open(p, "wb"))
    print(f"  built {name} in {time.time() - t:.0f}s", flush=True)
    return x


def feature_frames(arm: str) -> dict:
    """{"gameday": frame, "bettime": frame, "R": R} for arm "base" (players.py as it is) or "p2"."""
    def make():
        t = build_tables(arm == "p2")
        return {"R": t["R"], "gameday": features(t["gameday"], t["R"]), "bettime": features(t["bettime"], t["R"]),
                "savg": {w: PL.season_average(t[w]) for w in ("gameday", "bettime")}}
    return cached(f"features_{arm}", make)


def week_frame(arm: str, season: int) -> pd.DataFrame:
    """The game-day feature frame with the season's last regular-season week left out of the player games."""
    def make():
        t = build_tables(arm == "p2", (season, SPREAD_SEASONS[season]), whens=("gameday",))
        return features(t["gameday"], t["R"])
    return cached(f"week_{arm}_{season}", make)


# ------------------------------------------------------------------ the boosted step, three ways

def model_for(form: str):
    if form == "stiff":
        return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                             min_samples_leaf=400, l2_regularization=1.0, early_stopping=False, random_state=0)
    return ML._model()


def in_fit(tr: pd.DataFrame, k: int) -> np.ndarray:
    """Whether each training row is in fit k of the average: a fixed hash of (game, player, k) under SHARE."""
    h = pd.util.hash_pandas_object(tr["game_id"].astype(str) + "|" + tr["player_id"].astype(str) + f"|{k}", index=False).to_numpy()
    return (h % np.uint64(100000)) < np.uint64(int(SHARE * 100000))


def fit_predict(tr: pd.DataFrame, te: pd.DataFrame, cols: list, stat: str, form: str) -> np.ndarray:
    X, y, Xt = tr[cols].to_numpy(float), tr[stat].clip(lower=0).to_numpy(float), te[cols].to_numpy(float)
    if form != "avg":
        return model_for(form).fit(X, y).predict(Xt)
    out = np.zeros(len(te))
    for k in range(1, N_FITS + 1):
        m = in_fit(tr, k)
        out += model_for("now").fit(X[m], y[m]).predict(Xt)
    return out / N_FITS


def split(p: pd.DataFrame, stat: str, season: int, groups) -> tuple:
    played = p["played"].astype(bool) & (p["active"] == 1)
    return (p[played & (p["season"] < season) & p["group"].isin(ML.TRAIN_GROUPS[stat])], p[(p["season"] == season) & p["group"].isin(groups)])


def walk(x: pd.DataFrame, form: str, first: int = C.FIRST_TEST_SEASON) -> pd.DataFrame:
    """players_ml.walk_forward with the fit done one of three ways ("now" is the board's own)."""
    feats = ML.feats_for(x)
    p = x.copy()
    for stat, groups in ML.ADOPT.items():
        p[stat + "_proj_lin"] = p[stat + "_proj"]
        cols = [f.format(s=stat) for f in feats]
        new = p[stat + "_proj"].copy()
        for s in sorted(p["season"].unique()):
            if s < first:
                continue
            tr, te = split(p, stat, s, groups)
            if len(tr) < 1000 or te.empty:
                continue
            new.loc[te.index] = fit_predict(tr, te, cols, stat, form)
        p[stat + "_proj"] = new
    return p


def project(ff: dict, when: str, form: str) -> pd.DataFrame:
    """The projections as scored: boosted step, then the Questionable adjustment."""
    ml = ML.questionable(walk(ff[when], form), first=C.FIRST_TEST_SEASON, snaps=ff["R"].get("snaps"))
    return ml.merge(ff["savg"][when], on=KEY, how="left").reset_index(drop=True)


def projections(arm: str, form: str, when: str) -> pd.DataFrame:
    return cached(f"proj_{arm}_{form}_{when}", lambda: project(feature_frames(arm), when, form))


# ------------------------------------------------------------------ the check that is not a measure

def check() -> dict:
    """With a week taken out, do earlier-season rows keep identical boosted inputs? (reads no results)"""
    res = {}
    for arm in ("base", "p2"):
        x0 = feature_frames(arm)["gameday"]
        cols = list(dict.fromkeys(f.format(s=st) for st in ML.ADOPT for f in ML.feats_for(x0)))
        for season in SPREAD_SEASONS:
            x1 = week_frame(arm, season)
            a = x0[x0["season"] < season].set_index(KEY)[cols].apply(pd.to_numeric, errors="coerce").astype(float)
            b = x1[x1["season"] < season].set_index(KEY)[cols].apply(pd.to_numeric, errors="coerce").astype(float).reindex(a.index)
            d = (a - b).abs()
            same = ((d == 0) | (a.isna() & b.isna()))
            bad = (~same).sum().sort_values(ascending=False)
            res[f"{arm} {season}"] = {"earlier rows": int(len(a)), "identical in every input": int(same.all(axis=1).sum()),
                                      "inputs that changed": {k: int(v) for k, v in bad[bad > 0].items()},
                                      "largest change": float(np.nanmax(d.to_numpy())) if len(d) else 0.0}
            print(arm, season, res[f"{arm} {season}"]["identical in every input"], "of", len(a), "identical;", len(bad[bad > 0]), "inputs changed", flush=True)
    return res


def save(stage: str, res: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{stage}.json").write_text(json.dumps(res, indent=1, default=float))


# ------------------------------------------------------------------ cached pieces ("jobs")

_FF = {}


def ff(arm: str) -> dict:
    if arm not in _FF:
        _FF[arm] = feature_frames(arm)
    return _FF[arm]


def rowdrop(arm: str, form: str, season: int, stat: str) -> pd.DataFrame:
    import steadier_measures as M
    return cached(f"rowdrop_{arm}_{form}_{season}_{stat}", lambda: M.rowdrop_moves(ff(arm)["gameday"], form, season, stat, SPREAD_STATS[stat]))


def week(arm: str, form: str, season: int, stat: str) -> pd.DataFrame:
    import steadier_measures as M
    return cached(f"weekmove_{arm}_{form}_{season}_{stat}",
                  lambda: M.week_moves(ff(arm)["gameday"], week_frame(arm, season), form, season, stat, SPREAD_STATS[stat]))


def job(name: str):
    """proj:<arm>:<form>:<when> | rowdrop:<arm>:<form>:<season> | week:<arm>:<form>:<season>"""
    k = name.split(":")
    t = time.time()
    if k[0] == "proj":
        projections(k[1], k[2], k[3])
    else:
        for stat in SPREAD_STATS:
            (rowdrop if k[0] == "rowdrop" else week)(k[1], k[2], int(k[3]), stat)
    print(f"job {name} {time.time() - t:.0f}s", flush=True)


# ------------------------------------------------------------------ stages

def _all_better(ms: dict) -> bool:
    return all(m.get("n") and m["diff"] < 0 for m in ms.values())


def tune1() -> dict:
    """Part 1 on tuning: both forms, 6 RMSE (2015-18) and the 2018 row-drop spread. Chooses a form."""
    import steadier_measures as M
    base = projections("base", "now", "gameday")
    res = {"forms": {}}
    for form in ("avg", "stiff"):
        cand = projections("base", form, "gameday")
        ms = {f"RMSE {st} {'/'.join(g)}": M.rmse(base, cand, st, g, TUNE) for st, g in P1_RMSE}
        for st in SPREAD_STATS:
            ms[f"row-drop spread 2018 {st}"] = M.spread(rowdrop("base", "now", 2018, st), rowdrop("base", form, 2018, st))
        res["forms"][form] = {"measures": ms, "better on all 8": _all_better(ms)}
    ok = [f for f in ("avg", "stiff") if res["forms"][f]["better on all 8"]]
    res["chosen"] = min(ok, key=lambda f: res["forms"][f]["measures"]["row-drop spread 2018 rush_yds"]["candidate"]) if ok else None
    return res


def _props(base_g, cand_g, base_b, cand_b, stats, markets, groups) -> dict:
    import steadier_measures as M
    return {"main lines, close, game-day": M.brier(base_g, cand_g, "close", stats, groups),
            "main lines, pricing snapshot, bet-time": M.brier(base_b, cand_b, "flag", stats, groups),
            "floor rungs, close, game-day": M.floors(base_g, cand_g, "close", markets, groups),
            "floor rungs, pricing snapshot, bet-time": M.floors(base_b, cand_b, "flag", markets, groups)}


def hold1(form: str) -> dict:
    """Part 1 on the holdout and the prices, for the form chosen on tuning."""
    import steadier_measures as M
    base, cand = projections("base", "now", "gameday"), projections("base", form, "gameday")
    ms = {f"RMSE {st} {'/'.join(g)}": M.rmse(base, cand, st, g, HOLD) for st, g in P1_RMSE}
    for st in SPREAD_STATS:
        ms[f"row-drop spread 2025 {st}"] = M.spread(rowdrop("base", "now", 2025, st), rowdrop("base", form, 2025, st))
    bb, cb = projections("base", "now", "bettime"), projections("base", form, "bettime")
    ms.update(_props(base, cand, bb, cb, ("rush_yds", "receptions", "rec_yds"),
                     ("player_rush_yds_alternate", "player_reception_yds_alternate"), ("RB", "WR")))
    return {"form": form, "measures": ms,
            "2026, reported": {f"RMSE {st} {'/'.join(g)}": M.rmse(base, cand, st, g, NOW) for st, g in P1_RMSE}}


def _p2_block(base, cand, per) -> dict:
    import steadier_measures as M
    ms = {f"RMSE {st} {'/'.join(g)}": M.rmse(base, cand, st, g, per) for st, g in P2_RMSE}
    ms["anytime-TD Brier"] = M.anytime(base, cand, per)
    return ms


def whole(form: str, with_rowdrop: bool) -> dict:
    """Part 2 (form "now") or the bundle (Part 1's chosen form), against the board. Tuning first; the
    holdout and the prices are computed only if every tuning measure is better."""
    import steadier_measures as M
    base = projections("base", "now", "gameday")
    cand = M.aligned(base, projections("p2", form, "gameday"))
    tune = _p2_block(base, cand, TUNE)
    for st in SPREAD_STATS:
        tune[f"week spread 2018 {st}"] = M.spread(week("base", "now", 2018, st), week("p2", form, 2018, st))
        if with_rowdrop:
            tune[f"row-drop spread 2018 {st}"] = M.spread(rowdrop("base", "now", 2018, st), rowdrop("p2", form, 2018, st))
    res = {"form": form, "tuning": tune, "better on every tuning measure": _all_better(tune)}
    if not res["better on every tuning measure"]:
        return res
    ms = _p2_block(base, cand, HOLD)
    for st in SPREAD_STATS:
        ms[f"week spread 2025 {st}"] = M.spread(week("base", "now", 2025, st), week("p2", form, 2025, st))
        if with_rowdrop:
            ms[f"row-drop spread 2025 {st}"] = M.spread(rowdrop("base", "now", 2025, st), rowdrop("p2", form, 2025, st))
    bb = projections("base", "now", "bettime")
    cb = M.aligned(bb, projections("p2", form, "bettime"))
    ms.update(_props(base, cand, bb, cb, ("pass_yds", "rush_yds", "receptions", "rec_yds"),
                     ("player_pass_yds_alternate", "player_rush_yds_alternate", "player_reception_yds_alternate"), None))
    res["holdout and prices"] = ms
    res["2026, reported"] = _p2_block(base, cand, NOW)
    return res


def accounting() -> dict:
    """Rows going in and rows scored, per season (the prop joins are counted inside each Brier)."""
    base = projections("base", "now", "gameday")
    ok = base["played"].astype(bool) & (base["active"] == 1)
    out = {}
    for s, g in base.groupby("season"):
        k = ok.loc[g.index]
        out[int(s)] = {"player-games": int(len(g)), "active and played": int(k.sum()),
                       "RB scored": int((k & (g["group"] == "RB")).sum()), "WR scored": int((k & (g["group"] == "WR")).sum()),
                       "boosted step changed the projection": int((g["rush_yds_proj"] != g["rush_yds_proj_lin"]).sum()) if "rush_yds_proj_lin" in g else 0}
    return out


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "check"
    t0 = time.time()
    if stage == "tables":
        for arm in ("base", "p2"):
            f = feature_frames(arm)
            print(arm, {w: len(f[w]) for w in ("gameday", "bettime")}, "PFF route inputs:", ML.feats_for(f["gameday"]) != ML.FEATS, flush=True)
    elif stage == "check":
        save("check", check())
    elif stage == "jobs":
        for name in sys.argv[2:]:
            job(name)
    elif stage == "tune1":
        r = tune1()
        save("tune1", r)
        print("chosen:", r["chosen"], {f: v["better on all 8"] for f, v in r["forms"].items()})
    elif stage == "hold1":
        save("hold1", hold1(json.loads((OUT / "tune1.json").read_text())["chosen"]))
    elif stage == "part2":
        save("part2", whole("now", False))
    elif stage == "bundle":
        save("bundle", whole(json.loads((OUT / "tune1.json").read_text())["chosen"], True))
    elif stage == "accounting":
        save("accounting", accounting())
    print(f"{stage} done in {time.time() - t0:.0f}s", flush=True)
