"""Plan T1 (H-series tracker; review F-10): a college passing-TD correction, refit versions (Dec 15, 2026).

    PFF_DATA_DIR=<pff-data clone> python experiments/cfb_pass_td_refit_t1.py              # tuning (2025)
    PFF_DATA_DIR=<pff-data clone> python experiments/cfb_pass_td_refit_t1.py --holdout    # + holdout (Jan 2027)

Plan, written before any scoring: Project doc claude/plan-t1-cfb-pass-td-correction-refit-2026-12-15.md.
Fix H2 (Dec 13) switched off the Dec 1 map, which clipped raw chances <= 0.223 to 0.001 and >= 0.777 to 0.999.

Versions, all on the same chance p (the college pass_td map's output, the board since Dec 13):
  A  no pass_td|QB map (the board)
  B  isotonic of hit on p fitted on 2023-24 lines, no floor or ceiling, identity outside the fitted range of p
  C  logit shift sigmoid(logit p + c), c fitted by maximum likelihood on 2023-24
Measures (4 judged), candidate minus A, standard errors clustered by game: Brier and log loss (chances
clipped to [0.005, 0.995] for log loss only) on 2025 (tuning) and on games after Dec 1, 2026 (holdout).
A version goes to the holdout only if better than A on both tuning measures (tie-break: lower 2025 Brier).
Kept only if better on all 4, each holdout gain >= 1 SE. Mixed or under 1 SE: a trade-off for Ryan.
The holdout is read on Jan 10, 2027 (before the Jan 11 rechecks), on games kicking off Dec 1, 2026 - Jan 9, 2027, with at
least 100 lines (amended Dec 15, 2026 at Ryan's request, before any holdout line was scored; was: after the CFP final).
Amended Dec 15, 2026 (Ryan's call B, after the tuning results): the holdout version is C, not B. B passed tuning
but its map steps to 1.0 for raw chances 0.773-0.820 and is not monotone above it. Because C was picked after the
results were seen, it can come back at most as a trade-off for Ryan, never a clean keep (HOLDOUT_VERSION).
Reported, not judged: Murphy parts, the books' no-vig Brier, said vs happened, the maps, B's 0/1 share.

Writes experiments/out/cfb_pass_td_refit_t1.json (scores only).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import cfb_props_real_lines as R  # noqa: E402
from nflmodel import odds as O, parlays as X, propmarket as PM, props as P, scoring  # noqa: E402

OUT = HERE / "out" / "cfb_pass_td_refit_t1.json"
KEY = "pass_td|QB"
HOLD_FROM = pd.Timestamp("2026-12-01", tz="UTC")
HOLD_TO = pd.Timestamp("2027-01-10", tz="UTC")   # games kicking off before Jan 10, 2027 (amended Dec 15, before any holdout line was scored)
MIN_HOLD = 100
HOLDOUT_VERSION = "C"     # Ryan's call B, Dec 15, 2026 (see the docstring); the rule's own pick was B
EPS = 0.005


def base_model() -> P.PropModel:
    m = P.PropModel.load(X.prop_params_path("cfb"))
    m.iso.pop(KEY, None)                      # A: the board since Dec 13
    return m


def _wide(s: pd.DataFrame) -> pd.DataFrame:
    """One row per game, player, line and book with both prices; the books' no-vig (power) per line."""
    w = s.pivot_table(index=["game_id", "nname", "line", "book"], columns="side", values="price", aggfunc="last").reset_index()
    w = w.dropna(subset=["over", "under"])
    w["fair"], _ = O.no_vig_power(w["over"], w["under"])
    return w.groupby(["game_id", "nname", "line"], as_index=False).agg(fair=("fair", "mean"), books=("book", "nunique"))


def season_lines(season: int, model: P.PropModel, acct: dict) -> pd.DataFrame:
    R.set_season(season)
    pproj, pinfo, games = R.projections()
    s = R.snapshots()
    s = s[s["market"] == "player_pass_tds"]
    a = {"quotes": int(len(s)), "events": int(s["event_id"].nunique())}
    ev = R.match_events(s, games)
    s = s.merge(ev, left_on="event_id", right_index=True, how="inner")
    a["events_matched"] = int(s["event_id"].nunique())
    s["nname"] = s["player"].map(PM.norm_name)
    w = _wide(s)
    a["lines"] = int(len(w))
    return _score(w, pproj, pinfo, model, a, acct, season)


def holdout_lines(model: P.PropModel, acct: dict) -> pd.DataFrame:
    """Main passing-TD lines from the live log for games after Dec 1, 2026, the last logged quote per book."""
    R.set_season(2026)
    pproj, pinfo, games = R.projections()
    x = pd.read_csv(HERE.parent / "data" / "props" / "cfb_prop_log.csv")
    x = x[(x["stat"] == "pass_td") & ~x["alt"].astype(bool)]
    ko = pd.to_datetime(x["commence"], utc=True)
    x = x[(ko >= HOLD_FROM) & (ko < HOLD_TO)].sort_values("logged")
    rows = []
    for r in x.itertuples():
        for book, q in json.loads(r.books).items():
            if q and q[0] is not None and q[1] is not None:
                rows += [{"game_id": r.game_id, "player": r.player, "line": r.line, "book": book, "side": "over", "price": q[0]},
                         {"game_id": r.game_id, "player": r.player, "line": r.line, "book": book, "side": "under", "price": q[1]}]
    s = pd.DataFrame(rows)
    a = {"quotes": int(len(s)), "events": int(s["game_id"].nunique()) if len(s) else 0}
    if not len(s):
        acct["holdout"] = a
        return pd.DataFrame()
    s["game_id"] = s["game_id"].astype(games["game_id"].dtype)
    a["events_matched"] = int(s["game_id"].isin(set(games["game_id"])).sum() and s.loc[s["game_id"].isin(set(games["game_id"])), "game_id"].nunique())
    s["nname"] = s["player"].map(PM.norm_name)
    w = _wide(s)
    a["lines"] = int(len(w))
    return _score(w, pproj, pinfo, model, a, acct, "holdout")


def _score(w, pproj, pinfo, model, a, acct, label) -> pd.DataFrame:
    pf = R.player_frame(pproj, pinfo)
    d = w.merge(pf, on=["game_id", "nname"], how="inner")
    a["matched_player"] = int(len(d))
    d["stat"] = "pass_td"
    d = d[d["group"] == "QB"]
    a["qb"] = int(len(d))
    x = R.model_chances(d, model)
    a["priced"] = int(len(x))
    x = x[x["y"].notna()]
    a["with_result"] = int(len(x))
    pushes = int((x["y"] == x["line"]).sum())
    x = x[x["y"] != x["line"]].copy()
    a["pushes"], a["scored"], a["games"] = pushes, int(len(x)), int(x["game_id"].nunique())
    a["matched_share"] = round(a["scored"] / a["lines"], 4) if a["lines"] else None
    # who drops at the player join: the books' quoted names that no projected QB carries
    miss = w.merge(pf[["game_id", "nname"]].drop_duplicates(), on=["game_id", "nname"], how="left", indicator=True)
    a["unmatched_names_example"] = miss.loc[miss["_merge"] == "left_only", "nname"].head(8).tolist()
    acct[str(label)] = a
    x["p"] = x["our_over"] / (x["our_over"] + x["our_under"])
    x["hit"] = (x["y"] > x["line"]).astype(float)
    return x[["game_id", "line", "p", "hit", "fair"]].reset_index(drop=True)


# ---- the versions

def fit_b(fit: pd.DataFrame):
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip").fit(fit["p"], fit["hit"])
    lo, hi = float(fit["p"].min()), float(fit["p"].max())

    def f(p):
        p = np.asarray(p, float)
        return np.where((p < lo) | (p > hi), p, iso.predict(np.clip(p, lo, hi)))
    f.info = {"fit_range": [round(lo, 4), round(hi, 4)], "steps": [[round(float(u), 4), round(float(v), 4)]
                                                                   for u, v in zip(iso.X_thresholds_, iso.y_thresholds_)]}
    return f


def fit_c(fit: pd.DataFrame):
    from scipy.optimize import minimize_scalar
    z = np.log(np.clip(fit["p"], 1e-4, 1 - 1e-4) / (1 - np.clip(fit["p"], 1e-4, 1 - 1e-4))).to_numpy()
    y = fit["hit"].to_numpy()

    def nll(c):
        q = 1 / (1 + np.exp(-(z + c)))
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))
    c = float(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x)
    q = 1 / (1 + np.exp(-(z + c)))
    se = float(1 / np.sqrt(np.sum(q * (1 - q))))              # observed information at the optimum

    def f(p):
        p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
        return 1 / (1 + np.exp(-(np.log(p / (1 - p)) + c)))
    f.info = {"c": round(c, 4), "se": round(se, 4)}
    return f


# ---- the measures

def _clustered(d, game) -> tuple[float, float]:
    d = np.asarray(d, float)
    cl = pd.Series(d - d.mean()).groupby(np.asarray(game)).sum()
    return float(d.mean()), float(np.sqrt((cl ** 2).sum()) / len(d))


def score(x: pd.DataFrame, versions: dict) -> dict:
    hit, game, pa = x["hit"].to_numpy(), x["game_id"].to_numpy(), x["p"].to_numpy()

    def ll(p):
        p = np.clip(p, EPS, 1 - EPS)
        return -(hit * np.log(p) + (1 - hit) * np.log(1 - p))
    out = {"n": int(len(x)), "games": int(len(set(game))), "said_A": round(float(pa.mean()), 4), "happened": round(float(hit.mean()), 4),
           "brier_A": round(float(((pa - hit) ** 2).mean()), 5), "logloss_A": round(float(ll(pa).mean()), 5),
           "brier_books": round(float(((x["fair"] - hit) ** 2).mean()), 5)}
    for k, f in versions.items():
        pb = f(pa)
        db, sb = _clustered((pb - hit) ** 2 - (pa - hit) ** 2, game)
        dl, sl = _clustered(ll(pb) - ll(pa), game)
        out[k] = {"said": round(float(pb.mean()), 4), "brier_diff": round(db, 6), "brier_se": round(sb, 6), "brier_z": round(db / sb, 2) if sb else 0.0,
                  "logloss_diff": round(dl, 6), "logloss_se": round(sl, 6), "logloss_z": round(dl / sl, 2) if sl else 0.0,
                  "share_0_or_1": round(float(((pb <= 0) | (pb >= 1)).mean()), 4),
                  "murphy": scoring.murphy_pair(pa, pb, hit)}
    return out


def main():
    holdout = "--holdout" in sys.argv[1:]
    model = base_model()
    acct = {}
    fit = pd.concat([season_lines(2023, model, acct), season_lines(2024, model, acct)], ignore_index=True)
    tune = season_lines(2025, model, acct)
    versions = {"B": fit_b(fit), "C": fit_c(fit)}
    res = {"accounting": acct, "fit_2023_24": {"n": int(len(fit)), "said_A": round(float(fit.p.mean()), 4), "happened": round(float(fit.hit.mean()), 4)},
           "maps": {k: f.info for k, f in versions.items()}, "tuning_2025": score(tune, versions)}
    t = res["tuning_2025"]
    passed = [k for k in versions if t[k]["brier_diff"] < 0 and t[k]["logloss_diff"] < 0]
    passed.sort(key=lambda k: t[k]["brier_diff"])
    res["tuning_pass"] = passed
    res["rule_pick"] = passed[0] if passed else None
    res["to_holdout"] = HOLDOUT_VERSION if HOLDOUT_VERSION in passed else None
    if holdout and res["to_holdout"]:
        h = holdout_lines(model, acct)
        if len(h) < MIN_HOLD:
            res["holdout"] = {"n": int(len(h)), "read": False, "why": f"fewer than {MIN_HOLD} lines"}
        else:
            k = res["to_holdout"]
            res["holdout"] = score(h, {k: versions[k]})
            hh = res["holdout"][k]
            res["passes_holdout"] = bool(hh["brier_diff"] <= -hh["brier_se"] and hh["logloss_diff"] <= -hh["logloss_se"])
            res["kept"] = False      # chosen after the tuning results were seen: at most a trade-off for Ryan
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "accounting"}, indent=1)[:6000])
    print(json.dumps(acct, indent=1))


if __name__ == "__main__":
    main()
