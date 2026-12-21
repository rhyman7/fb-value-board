"""Pre-set test (Fix E4, Dec 4, 2026): the NFL rung reading RUNG_CAL refit or a flat margin, and the
Parlays page's rung nudge W_RUNG at 0.

    python experiments/rung_cal_flat_margin_test.py tuning    # now
    python experiments/rung_cal_flat_margin_test.py holdout   # only after 2026 week 18 is graded

Rule written before running (Project doc claude/plan-rung-cal-flat-margin-2026-12-04.md):

Piece 1, the rung reading. Current parlays.RUNG_CAL. Versions:
  A refit: isotonic regression of cleared on raw implied chance (each DK/FD price a row) on 2025 +
    2026 weeks 1-13, read at RUNG_CAL's 11 x-points (ends held at the fitted ends), interpolated.
  B flat margin: implied / 1.10.
  Rows: over-only DK/FD alternate passing, rushing and receiving yards; each book's price a row.
  Measures (version minus current, Brier, SE clustered by game), on each of 2023, 2024 (tuning,
  stored `flag` snapshots) and 2026 weeks 14-18 (holdout, live prop log): all rungs; floor band
  (current reading 65-95%); long-shot band (current reading < 50%). 9 measures.
  A version goes to the holdout only if better on all 6 tuning measures (tie-break: lower pooled
  all-rungs Brier). Kept only if also better on all 3 holdout measures, each by at least 1 SE.
Piece 2, the nudge. N0 (W_RUNG = 0) against current (W_RUNG 0.25, PULL_MAX, CONFLICT), current
  RUNG_CAL under both; one row per rung (reading averaged over DK/FD), board's logged model chance.
  Tuning 2026 weeks 8-13 (seen), holdout 2026 weeks 14-18. Measures: all rungs, floor band. Same rule.
Reported, not judged: 2026 weeks 8-13 for piece 1, calibration by band, Murphy split, sample accounting.

Writes experiments/out/rung_cal_flat_margin_test.json (tuning) or ..._holdout.json. Changes nothing.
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


import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nflmodel import parlays as PA, propbackfill as B, propmarket as PM, scoring as S  # noqa: E402

OUT = ROOT / "experiments" / "out"
ALTS = {"player_pass_yds_alternate": "pass_yds", "player_rush_yds_alternate": "rush_yds",
        "player_reception_yds_alternate": "rec_yds"}
BOOKS = ("draftkings", "fanduel")
CUR_X, CUR_Y = (np.array(v) for v in zip(*PA.RUNG_CAL))
FLAT = 1.10
HOLDOUT_WEEKS = range(14, 19)
FIT_LIVE_WEEKS = range(8, 14)


def implied(price):
    p = np.asarray(price, float)
    return np.where(p > 0, 100 / (p + 100), -p / (-p + 100))


def current(imp):
    return np.interp(imp, CUR_X, CUR_Y)


# ---------------------------------------------------------------- loaders
def stored(season: int, max_week: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Stored `flag` snapshot rungs for a season, graded from player_games. One row per book price."""
    f = B.load(season, "flag")
    f = f[f["market"].isin(ALTS) & f["book"].isin(BOOKS) & (f["side"].str.lower() == "over")].copy()
    f["week"] = f["game_id"].str.split("_").str[1].astype(int)
    if max_week is not None:
        f = f[f["week"] <= max_week]
    f = f.sort_values("updated").groupby(["game_id", "player", "market", "line", "book"], as_index=False).last()
    acc = {"rungs_in": int(len(f))}
    f["stat"], f["nname"] = f["market"].map(ALTS), f["player"].map(PM.norm_name)
    g = pd.read_csv(ROOT / "data" / "cache" / f"player_games_{season}.csv", dtype={"player_id": str})
    info = pd.read_csv(ROOT / "data" / "cache" / f"player_info_{season}.csv", dtype={"player_id": str})
    g = g.merge(info[["player_id", "name", "position"]], on="player_id", how="left")
    g["nname"] = g["name"].fillna("").map(PM.norm_name)
    g = g[~g.duplicated(["game_id", "nname"], keep=False)]
    x = f.merge(g, on=["game_id", "nname"], how="left", suffixes=("", "_g"))
    acc["no_game_row"] = int(x["player_id"].isna().sum())
    acc["no_game_row_by_stat"] = x[x["player_id"].isna()].groupby("stat").size().to_dict()
    x = x[x["player_id"].notna()].copy()
    x["y"] = [r[s] for r, s in zip(x.to_dict("records"), x["stat"])]
    acc["push"] = int((x["y"] == x["line"]).sum())
    x = x[x["y"] != x["line"]]
    x["hit"] = (x["y"] > x["line"]).astype(float)
    x["imp"] = implied(x["price"])
    acc["graded"] = int(len(x))
    acc["matched_share"] = round(acc["graded"] / max(acc["rungs_in"], 1), 4)
    acc["games"] = int(x["game_id"].nunique())
    return x[["game_id", "week", "stat", "book", "line", "imp", "hit", "position"]].reset_index(drop=True), acc


def live(weeks) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """2026 live prop log: each rung's first `flag` row, graded. Returns (book-price rows, per-rung rows, accounting)."""
    a = pd.read_csv(_prop_log(ROOT / "data" / "props" / "prop_log.csv"), low_memory=False)
    r = pd.read_csv(ROOT / "data" / "props" / "prop_results.csv")
    a = a[(a["one_sided"] == 1) & a["market"].isin(ALTS) & (a["snapshot"] == "flag") & a["week"].isin(list(weeks))]
    a = a.sort_values("time").drop_duplicates(["game_id", "player_id", "stat", "line", "side"])
    acc = {"rungs_in": int(len(a))}
    a = a.merge(r[["row_id", "result"]], on="row_id", how="left")
    acc["result_counts"] = a["result"].fillna("ungraded").value_counts().to_dict()
    a = a[a["result"].isin(["win", "loss"])].copy()
    rows, per = [], []
    for t in a.itertuples():
        bk = json.loads(t.books) if isinstance(t.books, str) else {}
        ps = [float(v[0]) for b, v in bk.items() if b in BOOKS and v and v[0] is not None]
        y = 1.0 * (t.result == "win")
        for b, v in bk.items():
            if b in BOOKS and v and v[0] is not None:
                rows.append(dict(game_id=t.game_id, week=t.week, stat=t.stat, book=b, line=t.line, imp=float(implied(v[0])), hit=y, position=t.pos))
        if ps:
            per.append(dict(game_id=t.game_id, week=t.week, stat=t.stat, read=float(np.mean(current(implied(ps)))),
                            model=float(t.our_p) if pd.notna(t.our_p) else np.nan, hit=y))
    x, z = pd.DataFrame(rows), pd.DataFrame(per)
    acc["graded_rungs"] = int(len(a))
    acc["book_prices"] = int(len(x))
    acc["rungs_with_book_price"] = int(len(z))
    acc["rungs_with_model_chance"] = int(z["model"].notna().sum()) if len(z) else 0
    acc["games"] = int(x["game_id"].nunique()) if len(x) else 0
    return x, z, acc


# ---------------------------------------------------------------- versions and scoring
def fit_A(rows: pd.DataFrame) -> list[tuple[float, float]]:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(rows["imp"], rows["hit"])
    ys = iso.predict(CUR_X)
    return [(float(a), round(float(b), 4)) for a, b in zip(CUR_X, ys)]


def readings(x: pd.DataFrame, A) -> dict:
    ax, ay = (np.array(v) for v in zip(*A))
    return {"current": current(x["imp"]), "A": np.interp(x["imp"], ax, ay), "B": x["imp"].to_numpy() / FLAT}


def diff(new, old, y, games) -> dict:
    """new minus current Brier (negative = new better), SE clustered by game."""
    d = (new - y) ** 2 - (old - y) ** 2
    n = len(d)
    c = pd.Series(d - d.mean()).groupby(np.asarray(games)).sum()
    se = float(np.sqrt((c ** 2).sum()) / n)
    return {"n": int(n), "games": int(len(c)), "current": round(float(((old - y) ** 2).mean()), 5),
            "version": round(float(((new - y) ** 2).mean()), 5), "diff": round(float(d.mean()), 6), "se": round(se, 6)}


def score_reading(x: pd.DataFrame, A) -> dict:
    r = readings(x, A)
    y, g, cur = x["hit"].to_numpy(), x["game_id"].to_numpy(), r["current"]
    masks = {"all": np.ones(len(x), bool), "floor_65_95": (cur >= 0.65) & (cur <= 0.95), "longshot_lt50": cur < 0.5}
    out = {}
    for v in ("A", "B"):
        out[v] = {}
        for k, m in masks.items():
            out[v][k] = diff(r[v][m], cur[m], y[m], g[m])
            out[v][k]["murphy"] = S.murphy_pair(cur[m], r[v][m], y[m])
    bands = pd.cut(x["imp"], [0, .1, .2, .35, .5, .65, .8, .9, .95, 1])
    cal = pd.DataFrame({"band": bands, "implied": x["imp"], "current": cur, "A": r["A"], "B": r["B"], "hit": y})
    out["calibration"] = cal.groupby("band", observed=True).agg(n=("hit", "size"), implied=("implied", "mean"), current=("current", "mean"),
                                                                 A=("A", "mean"), B=("B", "mean"), cleared=("hit", "mean")).round(4).reset_index().astype({"band": str}).to_dict("records")
    return out


def score_nudge(z: pd.DataFrame) -> dict:
    z = z[z["model"].notna()].copy()
    f, m = z["read"].to_numpy(), z["model"].to_numpy()
    nud = np.where(np.abs(m - f) > PA.CONFLICT, f, f + np.clip(PA.W_RUNG * (m - f), -PA.PULL_MAX, PA.PULL_MAX))
    y, g = z["hit"].to_numpy(), z["game_id"].to_numpy()
    out = {}
    for k, msk in {"all": np.ones(len(z), bool), "floor_65_95": (f >= 0.65) & (f <= 0.95)}.items():
        out[k] = diff(f[msk], nud[msk], y[msk], g[msk])
        out[k]["murphy"] = S.murphy_pair(nud[msk], f[msk], y[msk])
        out[k]["model_alone_minus_current"] = diff(m[msk], nud[msk], y[msk], g[msk])
    out["share_moved"] = round(float((nud != f).mean()), 4)
    out["mean_move_pts"] = round(float(100 * np.abs(nud - f).mean()), 3)
    return out


def passes(d: dict) -> bool:
    return d["diff"] < 0


def main(stage: str):
    res = {"stage": stage, "plan": "claude/plan-rung-cal-flat-margin-2026-12-04.md", "flat_margin": FLAT}
    s25, a25 = stored(2025)
    s26, a26 = stored(2026, max_week=7)
    l26, z26, al26 = live(FIT_LIVE_WEEKS)
    fit_rows = pd.concat([s25, s26, l26], ignore_index=True)
    A = fit_A(fit_rows)
    res["A_map"] = A
    res["A_fit_rows"] = {"2025": len(s25), "2026_w1_7": len(s26), "2026_w8_13": len(l26)}
    res["accounting"] = {"2025": a25, "2026_w1_7": a26, "2026_w8_13": al26}
    if stage == "tuning":
        tune = {}
        for season in (2023, 2024):
            x, acc = stored(season)
            res["accounting"][str(season)] = acc
            tune[str(season)] = score_reading(x, A)
        res["piece1_tuning"] = tune
        res["piece1_reported_2026_w8_13"] = score_reading(l26, A)
        to_holdout = [v for v in ("A", "B") if all(passes(tune[s][v][k]) for s in tune for k in ("all", "floor_65_95", "longshot_lt50"))]
        if len(to_holdout) > 1:
            pooled = {v: sum(tune[s][v]["all"]["version"] * tune[s][v]["all"]["n"] for s in tune) for v in to_holdout}
            to_holdout = [min(pooled, key=pooled.get)]
        res["piece1_to_holdout"] = to_holdout
        n = score_nudge(z26)
        res["piece2_tuning_2026_w8_13"] = n
        res["piece2_to_holdout"] = all(passes(n[k]) for k in ("all", "floor_65_95"))
        out = OUT / "rung_cal_flat_margin_test.json"
    else:
        x, z, acc = live(HOLDOUT_WEEKS)
        res["accounting"]["2026_w14_18"] = acc
        res["piece1_holdout"] = score_reading(x, A)
        res["piece2_holdout"] = score_nudge(z)
        out = OUT / "rung_cal_flat_margin_test_holdout.json"
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("accounting",)}, indent=1, default=str)[:20000])
    print("\naccounting:", json.dumps(res["accounting"], indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tuning")
