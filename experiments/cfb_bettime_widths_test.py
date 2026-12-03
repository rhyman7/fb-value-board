"""P6 (Dec 3, 2026): college prop widths fitted on what the board knows at bet time.

    PFF_DATA_DIR=<pff-data clone> python experiments/cfb_bettime_widths_test.py

Plan: Project doc claude/plan-cfb-bet-time-prop-widths-test-2026-12-03.md and its amendments, both
written before any scoring. The board prices upcoming college props with widths fitted on the
game-day table (every past row knows who appeared). Versions, all scored on bet-time projections for
players the board expected who took the field:

  current   today's widths (data/cfb/prop_params.json)
  A         the same family refitted on bet-time rows, shut-outs included (2017-21)
  B         refitted without the shut-outs, plus a separate chance of recording nothing by position

Pieces (each on its own): passing yards, passing TDs, RB rushing yards, WR / TE / RB receiving yards.
Measures (6 a piece), candidate minus current: Brier at the player's own Typical line and pinball loss
at the 20th and 80th percentile lines, on 2017-21 and on 2022-25; Brier at the 2024 and at the 2025
DraftKings/FanDuel main lines. A version goes to the holdout only if better on the two tuning
measures; kept for a piece only if better on all six, the holdout ones and the 2024 lines by at least
one standard error (clustered by game). Tie-break A. Writes scores only, never PFF rows.
"""
from __future__ import annotations

import copy
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from nflmodel import odds as O, propmarket as PM, props as P  # noqa: E402
import cfb_props_real_lines as R  # noqa: E402
import cfb_shutout_pricing_test as SP  # noqa: E402
import cfb_shutout_test as X  # noqa: E402

OUT = HERE / "out" / "cfb_bettime_widths_test.json"
TUNE, HOLD = [2017, 2018, 2019, 2020, 2021], [2022, 2023, 2024, 2025]
PIECES = [("pass_yds", "QB"), ("pass_td", "QB"), ("rush_yds", "RB"), ("rec_yds", "WR"), ("rec_yds", "TE"), ("rec_yds", "RB")]
VOLUME = {"pass_yds": "pass_att_proj", "pass_td": "pass_att_proj", "rush_yds": "carries_proj", "rec_yds": "receptions_proj"}
REC_MIN = {"WR": 20.0, "TE": 15.0, "RB": 10.0}
GRID = np.linspace(0.05, 1.9, 75)


def rows_for(cur, stat, g):
    m = P.eligible(cur, stat, g) & (cur["took"] == 1) & (cur["active"] == 1)
    if stat == "rec_yds":
        m &= cur["rec_yds_proj"] > REC_MIN[g]
    return cur[m].reset_index(drop=True)


def dec(model, d, stat, g, L, p0=None):
    over, _, under = model.probs(d, stat, g, L)
    x = over / np.maximum(over + under, 1e-9)
    return x if p0 is None else x * (1 - np.asarray(p0)[:, None] if x.ndim == 2 else 1 - np.asarray(p0))


def chunks(n, k=4000):
    return [slice(i, min(i + k, n)) for i in range(0, n, k)]


def lines_grid(d, stat):
    mu = P.mean(d, stat)
    if stat == "pass_td":
        return np.tile(np.arange(0.5, 7.0, 1.0), (len(d), 1))
    return np.floor(mu[:, None] * GRID[None, :]) + 0.5


def profile(model, d, stat, g, p0=None):
    """For each row: the chance of the over on a grid of lines -> (grid, chances)."""
    Ls, Ds = [], []
    for sl in chunks(len(d)):
        x = d.iloc[sl].reset_index(drop=True)
        L = lines_grid(x, stat)
        Ls.append(L)
        Ds.append(dec(model, x, stat, g, L, None if p0 is None else p0[sl]))
    return np.vstack(Ls), np.vstack(Ds)


def at_level(L, Dc, level):
    """The line where the chance of the over equals `level` (chances fall as the line rises)."""
    return np.array([float(np.interp(level, Dc[k][::-1], L[k][::-1])) for k in range(len(L))])


def chance_at(L, Dc, line):
    return np.array([float(np.interp(line[k], L[k], Dc[k])) for k in range(len(L))])


def cl(d, game):
    s = pd.DataFrame({"d": np.asarray(d, float), "g": np.asarray(game)})
    t = s.groupby("g").d.agg(["sum", "count"])
    n, m = len(s), len(t)
    if m < 2:
        return float(s.d.mean()), float("nan")
    r = t["sum"] - s.d.mean() * t["count"]
    return float(s.d.mean()), float(np.sqrt((r ** 2).sum() * m / (m - 1)) / n)


def pinball(y, q, tau):
    e = y - q
    return np.maximum(tau * e, (tau - 1) * e)


def fit_versions(cur, base):
    """A: widths on bet-time rows with shut-outs. B: widths without them, plus p0 by piece."""
    # a yardage curve is built on its volume count (receptions, carries, completions), so those are refitted too
    stats = sorted({s for s, _ in PIECES} | {P.SPECS[s].vol for s, _ in PIECES if P.SPECS[s].vol})
    tr = cur[cur.season.isin(TUNE) & (cur["took"] == 1) & (cur["active"] == 1)].copy()
    tr["tgt_share"] = tr.get("rec_share", 0.0)
    out = {}
    for name, d in (("A", tr), ("B", tr[tr["appeared"] == 1])):
        f = P.PropModel(base.family).fit(d, stats=stats)
        m = copy.deepcopy(base)
        swapped = []
        for stat, g in PIECES:
            keys = [(stat, g)] + ([(P.SPECS[stat].vol, g)] if P.SPECS[stat].vol else [])
            if not all(k in f.counts or k in f.yards for k in keys):
                continue                                   # too few rows to refit: the piece keeps today's widths
            for k in keys:
                if k in f.counts:
                    m.counts[k] = f.counts[k]
                if k in f.yards:
                    m.yards[k] = f.yards[k]
            swapped.append(f"{stat} {g}")
        m.meta = dict(m.meta, refit=swapped)
        out[name] = m
    p0 = {}
    for stat, g in PIECES:
        d = rows_for(tr, stat, g)
        v = np.log(d[VOLUME[stat]].clip(lower=0.05).to_numpy(float))[:, None]
        y = (d["appeared"] == 0).to_numpy(int)
        p0[(stat, g)] = LogisticRegression(C=1e6).fit(v, y) if 0 < y.sum() < len(y) else None
    return out, p0


def p0_for(p0, d, stat, g):
    f = p0[(stat, g)]
    if f is None:
        return np.zeros(len(d))
    return f.predict_proba(np.log(d[VOLUME[stat]].clip(lower=0.05).to_numpy(float))[:, None])[:, 1]


def typical_measures(cur, base, versions, p0, stat, g, seasons):
    d = rows_for(cur[cur.season.isin(seasons)], stat, g)
    d["tgt_share"] = d.get("rec_share", 0.0)
    y = P.actual(d, stat)
    L, D0 = profile(base, d, stat, g)
    ty = (np.floor(P.mean(d, stat)) + 0.5) if stat == "pass_td" else at_level(L, D0, 0.5)
    hit = (y > ty).astype(float)
    game = d.game_id.to_numpy()
    res = {"n": int(len(d)), "shut_out_rate": round(float((d["appeared"] == 0).mean()), 4), "reach_line": round(float(hit.mean()), 4)}
    c0 = chance_at(L, D0, ty)
    q0 = pinball(y, at_level(L, D0, 0.8), 0.2) + pinball(y, at_level(L, D0, 0.2), 0.8)
    res["current"] = {"brier": round(float(((c0 - hit) ** 2).mean()), 5), "says": round(float(c0.mean()), 4), "pinball": round(float(q0.mean()), 4)}
    for name, m in versions.items():
        pz = p0_for(p0, d, stat, g) if name == "B" else None
        Lc, Dc = profile(m, d, stat, g, pz)
        cc = chance_at(Lc, Dc, ty)
        qc = pinball(y, at_level(Lc, Dc, 0.8), 0.2) + pinball(y, at_level(Lc, Dc, 0.2), 0.8)
        b, bse = cl((cc - hit) ** 2 - (c0 - hit) ** 2, game)
        q, qse = cl(qc - q0, game)
        res[name] = {"brier_diff": b, "brier_se": bse, "says": round(float(cc.mean()), 4), "pinball_diff": q, "pinball_se": qse}
    return res


def main_lines(season, games):
    R.set_season(season)
    s = R.snapshots()
    s = s.merge(R.match_events(s, games), left_on="event_id", right_index=True, how="inner")
    s["nname"] = s["player"].map(PM.norm_name)
    s["stat"] = s["market"].map(PM.MARKET_STAT)
    main = s[~s["market"].str.endswith("_alternate")]
    n_posted = int(main.drop_duplicates(["game_id", "nname", "stat"]).shape[0])
    w = main.pivot_table(index=["game_id", "nname", "stat", "line", "book"], columns="side", values="price", aggfunc="last").reset_index().dropna(subset=["over", "under"])
    w["fair_b"] = O.no_vig_power(w["over"], w["under"])[0]
    w = w.groupby(["game_id", "nname", "stat", "line"], as_index=False)["fair_b"].mean().rename(columns={"fair_b": "fair"})
    return w, n_posted


def line_measures(cur, pinfo, w, base, versions, p0, stat, g, season):
    R.set_season(season)                       # player_frame reads the module's season
    d0 = cur[(cur["took"] == 1) & (cur["active"] == 1)]
    fr = R.player_frame(d0, pinfo)
    x = w[w.stat == stat].merge(fr[fr["group"] == g], on=["game_id", "nname"], how="inner")
    x = x[P.eligible(x, stat, g)].reset_index(drop=True)
    if x.empty:
        return {"props": 0}
    x["tgt_share"] = x.get("rec_share", 0.0)
    y = P.actual(x, stat)
    keep = y != x["line"].to_numpy(float)
    x, y = x[keep].reset_index(drop=True), y[keep]
    hit = (y > x["line"].to_numpy(float)).astype(float)
    line = x["line"].to_numpy(float)
    c0 = dec(base, x, stat, g, line)
    res = {"props": int(len(x)), "games": int(x.game_id.nunique()), "current": round(float(((c0 - hit) ** 2).mean()), 5),
           "books": round(float(((x["fair"].to_numpy() - hit) ** 2).mean()), 5), "shut_outs_with_a_line": int((x["appeared"] == 0).sum())}
    for name, m in versions.items():
        pz = p0_for(p0, x, stat, g) if name == "B" else None
        cc = dec(m, x, stat, g, line, pz)
        b, se = cl((cc - hit) ** 2 - (c0 - hit) ** 2, x.game_id.to_numpy())
        res[name] = {"brier_diff": b, "brier_se": se}
    return res


def main():
    t, pinfo, games, _, _ = X.base()
    S, _ = X.snaps(t, pinfo)
    cur = SP.prepare(X.walk("cur", t, True), S)
    cur["tgt_share"] = cur.get("rec_share", 0.0)
    base = P.PropModel.load(X.PARAMS)
    versions, p0 = fit_versions(cur, base)
    print({n: m.meta.get("refit") for n, m in versions.items()}, flush=True)
    lines = {s: main_lines(s, games) for s in (2024, 2025)}
    res = {"plan": "claude/plan-cfb-bet-time-prop-widths-test-2026-12-03.md", "tuning": TUNE, "holdout": HOLD, "pieces": {},
           "accounting": {"rows_by_season": {int(s): {"expected_took_field": int(((x["took"] == 1) & (x["active"] == 1)).sum()),
                                                      "of_those_recorded_nothing": int(((x["took"] == 1) & (x["active"] == 1) & (x["appeared"] == 0)).sum()),
                                                      "took_field_not_expected": int(((x["took"] == 1) & (x["active"] == 0)).sum())}
                                             for s, x in cur[cur.season.isin(TUNE + HOLD)].groupby("season")},
                          "refit": {n: m.meta.get("refit") for n, m in versions.items()}, "lines": {str(s): {"posted_main_props": n, "two_sided_player_stat_lines": int(len(w))} for s, (w, n) in lines.items()}}}
    for stat, g in PIECES:
        key = f"{stat} {g}"
        tu = typical_measures(cur, base, versions, p0, stat, g, TUNE)
        pc = {"tuning": tu, "versions": {}}
        ho = ln = None
        for name in ("A", "B"):
            v = {"tuning_better": {"brier": bool(tu[name]["brier_diff"] < 0), "pinball": bool(tu[name]["pinball_diff"] < 0)}}
            v["to_holdout"] = bool(all(v["tuning_better"].values()))
            if v["to_holdout"]:
                if ho is None:
                    ho = typical_measures(cur, base, versions, p0, stat, g, HOLD)
                    ln = {str(s): line_measures(cur, pinfo, lines[s][0], base, versions, p0, stat, g, s) for s in (2024, 2025)}
                h = ho[name]
                l24, l25 = ln["2024"].get(name), ln["2025"].get(name)
                v["holdout_better_by_1se"] = {"brier": bool(h["brier_diff"] < -h["brier_se"]), "pinball": bool(h["pinball_diff"] < -h["pinball_se"])}
                v["lines_2024_better_by_1se"] = bool(l24 is not None and l24["brier_diff"] < -l24["brier_se"])
                v["lines_2025_better"] = bool(l25 is not None and l25["brier_diff"] < 0)
                v["measures_better"] = int(2 + sum(v["holdout_better_by_1se"].values()) + v["lines_2024_better_by_1se"] + v["lines_2025_better"])
                v["passes"] = bool(v["measures_better"] == 6)
            else:
                v["passes"] = False
            pc["versions"][name] = v
        if ho is not None:
            pc["holdout"], pc["lines"] = ho, ln
        passed = [n for n in ("A", "B") if pc["versions"][n]["passes"]]
        pc["kept"] = passed[0] if passed else None
        res["pieces"][key] = pc
        print(key, "tuning n", tu["n"], {n: (round(tu[n]["brier_diff"], 5), round(tu[n]["pinball_diff"], 4)) for n in ("A", "B")},
              {n: pc["versions"][n].get("measures_better", "stops") for n in ("A", "B")}, "kept", pc["kept"], flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def live_2026():
    """Reported only, for a piece that passed (amendment 9): the 2026 live college prop files
    (docs/cfb/props/2026_w*.json, from Nov 7), main two-sided lines, the first time each prop was
    priced. Current and candidate chances are recomputed from the bet-time table; the board's own
    logged chance and the books' are shown beside them. Writes cfb_bettime_widths_live_2026.json."""
    import glob
    res = json.loads(OUT.read_text())
    kept = {k: v["kept"] for k, v in res["pieces"].items() if v["kept"]}
    out = {}
    if kept:
        t, pinfo, games, _, _ = X.base()
        S, _ = X.snaps(t, pinfo)
        cur = SP.prepare(X.walk("cur", t, True), S)
        cur["tgt_share"] = cur.get("rec_share", 0.0)
        base = P.PropModel.load(X.PARAMS)
        versions, p0 = fit_versions(cur, base)
        rows = []
        for f in sorted(glob.glob(str(HERE.parent / "docs" / "cfb" / "props" / "2026_w*.json"))):
            for p in json.load(open(f))["props"]:
                if p.get("alt") or p.get("y") is None or p.get("po") is None or p.get("pu") is None or p.get("fo") is None or p.get("res") not in ("win", "loss"):
                    continue
                rows.append({"week": int(p["g"].split("_")[1]), "player_id": int(p["id"]), "stat": p["s"], "line": float(p["L"]), "y_log": float(p["y"]),
                             "fair": float(p["fo"]), "board": p["po"] / max(p["po"] + p["pu"], 1e-9), "at": p.get("at")})
        lg = pd.DataFrame(rows).sort_values("at").drop_duplicates(["week", "player_id", "stat"])
        for key, name in kept.items():
            stat, g = key.split()
            x = lg[lg.stat == stat].merge(cur[(cur.season == 2026) & (cur["group"] == g)], on=["week", "player_id"], how="inner", suffixes=("", "_t"))      # the files' game ids are the board's own; a player has one game a week
            n_log = int((lg.stat == stat).sum())
            x = x[P.eligible(x, stat, g) & (x["took"] == 1) & (x["active"] == 1)].reset_index(drop=True)
            x = x[x.y_log != x.line].reset_index(drop=True)
            hit = (x.y_log > x.line).to_numpy(float)
            line = x.line.to_numpy(float)
            c0 = dec(base, x, stat, g, line)
            cc = dec(versions[name], x, stat, g, line, p0_for(p0, x, stat, g) if name == "B" else None)
            b, se = cl((cc - hit) ** 2 - (c0 - hit) ** 2, x.game_id.to_numpy())
            out[key] = {"version": name, "logged_props_this_stat_all_positions": n_log, "props": int(len(x)), "games": int(x.game_id.nunique()),
                        "brier_current": round(float(((c0 - hit) ** 2).mean()), 5), "brier_candidate": round(float(((cc - hit) ** 2).mean()), 5),
                        "diff": round(b, 5), "se": round(se, 5), "brier_board_logged": round(float(((x.board.to_numpy() - hit) ** 2).mean()), 5),
                        "brier_books": round(float(((x.fair.to_numpy() - hit) ** 2).mean()), 5), "over_rate": round(float(hit.mean()), 4)}
    (OUT.with_name("cfb_bettime_widths_live_2026.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def floor_rungs():
    """Reported only, for a piece that passed (amendment 9): the alternate rungs the books read at
    65-95% (over-only, DraftKings/FanDuel, 2024 and 2025), bet-time projections. Implied chance =
    the average of the two books' raw implied chances (one-sided, so the vig is still in it)."""
    res = json.loads(OUT.read_text())
    kept = {k: v["kept"] for k, v in res["pieces"].items() if v["kept"]}
    out = {}
    if kept:
        t, pinfo, games, _, _ = X.base()
        S, _ = X.snaps(t, pinfo)
        cur = SP.prepare(X.walk("cur", t, True), S)
        cur["tgt_share"] = cur.get("rec_share", 0.0)
        base = P.PropModel.load(X.PARAMS)
        versions, p0 = fit_versions(cur, base)
        for key, name in kept.items():
            stat, g = key.split()
            out[key] = {"version": name}
            for season in (2024, 2025):
                R.set_season(season)
                s = R.snapshots()
                s = s.merge(R.match_events(s, games), left_on="event_id", right_index=True, how="inner")
                s["nname"] = s["player"].map(PM.norm_name)
                s["stat"] = s["market"].str.replace("_alternate", "", regex=False).map(PM.MARKET_STAT)
                a = s[s["market"].str.endswith("_alternate") & (s["stat"] == stat) & (s["side"] == "over")].copy()
                a["imp"] = 1 / O.american_to_decimal(a["price"])
                w = a.groupby(["game_id", "nname", "stat", "line"], as_index=False)["imp"].mean()
                n_rungs = int(len(w))
                w = w[(w.imp >= 0.65) & (w.imp <= 0.95)]
                fr = R.player_frame(cur[(cur["took"] == 1) & (cur["active"] == 1)], pinfo)
                x = w.merge(fr[fr["group"] == g], on=["game_id", "nname"], how="inner")
                x = x[P.eligible(x, stat, g)].reset_index(drop=True)
                if x.empty:
                    out[key][str(season)] = {"rungs": 0, "all_rungs_this_stat": n_rungs}
                    continue
                x["tgt_share"] = x.get("rec_share", 0.0)
                y = P.actual(x, stat)
                line = x["line"].to_numpy(float)
                ok = y != line
                x, y, line = x[ok].reset_index(drop=True), y[ok], line[ok]
                hit = (y > line).astype(float)
                c0 = dec(base, x, stat, g, line)
                cc = dec(versions[name], x, stat, g, line, p0_for(p0, x, stat, g) if name == "B" else None)
                b, se = cl((cc - hit) ** 2 - (c0 - hit) ** 2, x.game_id.to_numpy())
                out[key][str(season)] = {"all_rungs_this_stat": n_rungs, "rungs": int(len(x)), "games": int(x.game_id.nunique()), "cleared": round(float(hit.mean()), 4),
                                         "books_implied": round(float(x.imp.mean()), 4), "current_says": round(float(c0.mean()), 4), "candidate_says": round(float(cc.mean()), 4),
                                         "brier_current": round(float(((c0 - hit) ** 2).mean()), 5), "diff": round(b, 5), "se": round(se, 5)}
    OUT.with_name("cfb_bettime_widths_floor_rungs.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"live": live_2026, "rungs": floor_rungs}.get((sys.argv[1:] or ["main"])[0], main)()
