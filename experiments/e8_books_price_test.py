"""Pre-set test (Dec 5, 2026, fix E8): the books' no-vig chance, or a capped blend toward the model,
as the prop price, instead of what each surface shows today.

    python experiments/e8_books_price_test.py --nfl     # PFF route inputs from ../pff-data, as on the board
    python experiments/e8_books_price_test.py --cfb
    (NBA, piece P5: rhyman7/bb-value-board experiments/e8_books_price_nba.py)

Plan, written before any run: Project doc claude/plan-e8-books-price-props-2026-12-05.md.

Versions (fixed before the run):
  A  books' no-vig over chance, power method (football: DK/FD averaged per line, with the live
     over-lean shade, nflmodel/propshade.py; NBA: consensus median prices, as proppicks.no_vig_power)
  B  A + clip(0.2 x (model - A), +-3 points); legs more than 25 points apart stay at A
Pieces and their current price:
  P1 NFL Props section headline      model
  P2 NFL Parlays two-sided legs        A + clip(0.2 x gap, +-7.5 pts); legs 25+ pts apart left off the page
  P3 College Props section headline  model
  P4 College Parlays two-sided legs    = B (only A is tested)
  P5 NBA prop-pick chance              0.3 x model + 0.7 x A
Rule: a version goes to the holdout only if better than current on every tuning measure of its
piece; tie-break B if its pooled tuning Brier beats A's by >= 1 SE, else A. Kept only if better on
every measure on tuning and holdout, each holdout gain >= 1 SE. The holdout is forward (NFL from
Dec 10, 2026; college from Dec 5; NBA from Dec 6), read in January, NOT here. SEs paired,
clustered by game. Props check and Murphy decomposition reported, not in the rule.

Writes scores only (never PFF rows): experiments/out/e8_books_price_test_{nfl,cfb}.json. Changes nothing on the boards.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

W, CAP, CONFLICT = 0.2, 0.03, 0.25
NFL_CAP = 0.075
EV_MIN = 0.02            # props check: chance at least 2 points above the best price's break-even


# ---------------------------------------------------------------- shared scoring
def cl(d, game):
    s = pd.DataFrame({"d": np.asarray(d, float), "g": np.asarray(game)}).dropna()
    if len(s) < 2:
        return (float(s.d.mean()) if len(s) else float("nan")), float("nan"), int(len(s))
    t = s.groupby("g").d.agg(["sum", "count"])
    n, m = len(s), len(t)
    r = t["sum"] - s.d.mean() * t["count"]
    return float(s.d.mean()), (float(np.sqrt((r ** 2).sum() * m / (m - 1)) / n) if m > 1 else float("nan")), n


def capped(model, books, cap):
    gap = model - books
    return np.where(np.abs(gap) <= CONFLICT, books + np.clip(W * gap, -cap, cap), books)


def murphy(p_cur, p_new, y):
    from nflmodel.scoring import murphy_pair
    return murphy_pair(np.asarray(p_cur, float), np.asarray(p_new, float), np.asarray(y, float))


def compare(d, cur, new):
    """Brier of `new` minus `cur` on frame d (columns hit, game, and the two prices)."""
    if d is None or len(d) == 0:
        return {"props": 0}
    y = d.hit.to_numpy(float)
    pc, pn = d[cur].to_numpy(float), d[new].to_numpy(float)
    m, se, n = cl((pn - y) ** 2 - (pc - y) ** 2, d.game)
    return {"props": n, "games": int(d.game.nunique()), "diff": m, "se": se,
            "brier_current": float(((pc - y) ** 2).mean()), "brier_version": float(((pn - y) ** 2).mean()),
            "over_rate": float(y.mean()), "says_current": float(pc.mean()), "says_version": float(pn.mean()),
            "murphy": murphy(pc, pn, y)}


def judge(measures, cur, versions):
    """measures: {name: frame}. Returns per-version tuning results and which (if any) goes on."""
    out = {}
    for v in versions:
        t = {k: compare(f, cur, v) for k, f in measures.items()}
        better = {k: bool(x.get("props", 0) > 0 and x["diff"] < 0) for k, x in t.items()}
        out[v] = {"measures": t, "better": better, "passes_tuning": all(better.values())}
    pooled = pd.concat([f for f in measures.values() if f is not None and len(f)], ignore_index=True).drop_duplicates("rid")
    out["pooled"] = {v: compare(pooled, cur, v) for v in versions}
    if "A" in versions and "B" in versions:
        out["pooled"]["B_minus_A"] = compare(pooled, "A", "B")
    ok = [v for v in versions if out[v]["passes_tuning"]]
    if len(ok) == 2:
        ba = out["pooled"]["B_minus_A"]
        pick = "B" if ba["diff"] < 0 and -ba["diff"] >= ba["se"] else "A"
    else:
        pick = ok[0] if ok else None
    out["to_holdout"] = pick
    return out


def props_check(d, prices, cols):
    """Sides each price makes EV_MIN better than the best price's break-even: record, flat return,
    and closing value (closing no-vig for the side minus the bet's break-even) where posted."""
    res = {}
    for c in cols:
        p = d[c].to_numpy(float)
        be_o, be_u = 1 / d.best_over_dec.to_numpy(float), 1 / d.best_under_dec.to_numpy(float)
        eo, eu = p - be_o, (1 - p) - be_u
        side_over = eo >= eu
        e = np.where(side_over, eo, eu)
        m = (e >= EV_MIN) & np.isfinite(e)
        x = d[m].copy()
        so = side_over[m]
        dec = np.where(so, x.best_over_dec, x.best_under_dec)
        won = np.where(so, x.hit == 1, x.hit == 0)
        ret = np.where(won, dec - 1, -1.0)
        r = {"sides": int(m.sum())}
        if m.sum():
            mm, se, _ = cl(ret, x.game)
            r.update({"won": int(won.sum()), "lost": int((~won).sum()), "return": mm, "se": se})
            if "close_fair" in x.columns:
                cf = np.where(so, x.close_fair, 1 - x.close_fair)
                cv = cf - 1 / dec
                ok = np.isfinite(cv)
                if ok.sum():
                    mc, sc, nc = cl(cv[ok], x.game[ok])
                    r["clv"] = {"n": nc, "mean_prob_pts": mc, "se": sc}
        res[c] = r
    return res


# ---------------------------------------------------------------- NFL (P1, P2)
NFL_STATS = {"pass_yds": ("QB",), "rush_yds": ("RB", "QB"), "rec_yds": ("WR", "TE", "RB"),
             "receptions": ("WR", "TE", "RB"), "carries": ("RB", "QB")}
YARDS, VOLUME = ("pass_yds", "rush_yds", "rec_yds"), ("receptions", "carries")
TUNE = [2024, 2025]


def nfl_snap(season, kind):
    """Two-sided DK/FD main lines: no-vig over (power) averaged over the books, best decimal price
    each side, per (game, player, stat, line); plus the raw counts for the accounting."""
    from nflmodel import odds as O, propbackfill as B, propmarket as PM
    s = B.load(season, kind).copy()
    s["nname"] = s["player"].map(PM.norm_name)
    s["side"] = s["side"].str.lower()
    s["stat"] = s["market"].map(PM.MARKET_STAT)
    raw = int(len(s))
    if "book" in s.columns:
        s = s[s.book.isin(["draftkings", "fanduel"])]
    s = s[~s["market"].str.contains("alternate") & s.side.isin(["over", "under"]) & s.stat.isin(list(NFL_STATS))]
    w = s.pivot_table(index=["game_id", "nname", "stat", "line", "book"], columns="side", values="price",
                      aggfunc="last").reset_index().dropna(subset=["over", "under"])
    w["fair"] = O.no_vig_power(w["over"], w["under"])[0]
    w["dov"], w["dun"] = O.american_to_decimal(w["over"]), O.american_to_decimal(w["under"])
    g = w.groupby(["game_id", "nname", "stat", "line"], as_index=False).agg(
        fair=("fair", "mean"), best_over_dec=("dov", "max"), best_under_dec=("dun", "max"), n_books=("book", "nunique"))
    return g, {"rows_in_file": raw, "two_sided_lines": int(len(g))}


def nfl_frames():
    import nfl_live_calibration_test as L
    import nfl_posted_offset_test as E5
    from nflmodel import props as P, propshade
    cur, routes_on = E5.current_chain()
    model = P.PropModel.load()
    named = {s: L.named(cur, s) for s in TUNE}
    frames, acc = {}, {}
    for s in TUNE:
        for kind in ("flag", "close"):
            lines, a = nfl_snap(s, kind)
            parts = []
            a["by_stat"] = {}
            for stat, groups in NFL_STATS.items():
                x = lines[lines.stat == stat]
                st_acc = {"two_sided": int(len(x)), "matched": 0, "eligible": 0, "graded": 0}
                matched_keys = set()
                for g in groups:
                    if (stat, g) not in model.counts and (stat, g) not in model.yards:
                        continue
                    c = x.merge(named[s][named[s]["group"] == g], on=["game_id", "nname"], how="inner")
                    matched_keys |= set(zip(c.game_id, c.nname, c.line))
                    c = c[P.eligible(c, stat, g)].reset_index(drop=True)
                    st_acc["eligible"] += int(len(c))
                    if c.empty:
                        continue
                    y = P.actual(c, stat)
                    line = c["line"].to_numpy(float)
                    over, _, under = model.probs(c, stat, g, line)
                    pm = np.asarray(over) / np.maximum(np.asarray(over) + np.asarray(under), 1e-9)
                    sh = propshade.shade_for(stat, g)
                    d = pd.DataFrame({"game": c.game_id, "stat": stat, "group": g, "line": line, "y": y,
                                      "model": pm, "A": np.clip(c["fair"].to_numpy(float) + sh, 0.01, 0.99),
                                      "best_over_dec": c.best_over_dec, "best_under_dec": c.best_under_dec,
                                      "nname": c.nname})
                    d = d[d.y != d.line]
                    st_acc["graded"] += int(len(d))
                    parts.append(d)
                st_acc["matched"] = len(matched_keys)
                a["by_stat"][stat] = st_acc
            f = pd.concat(parts, ignore_index=True)
            f["hit"] = (f.y > f.line).astype(float)
            f["B"] = capped(f.model.to_numpy(), f.A.to_numpy(), CAP)
            f["P2cur"] = capped(f.model.to_numpy(), f.A.to_numpy(), NFL_CAP)
            f["shown_on_parlays"] = (np.abs(f.model - f.A) <= CONFLICT)
            f["rid"] = [f"nfl|{s}|{kind}|{i}" for i in range(len(f))]
            frames[(s, kind)] = f
            acc[f"{s}_{kind}"] = a
    # closing no-vig at the same line, for the pricing-snapshot props check
    for s in TUNE:
        fl, cz = frames[(s, "flag")], frames[(s, "close")]
        k = ["game", "nname", "stat", "line"]
        cf = cz[k + ["A"]].rename(columns={"A": "close_fair"}).drop_duplicates(k)
        frames[(s, "flag")] = fl.merge(cf, on=k, how="left")
    return frames, acc, bool(routes_on)


def nfl(res):
    frames, acc, routes_on = nfl_frames()
    sel = lambda s, kind, stats: frames[(s, kind)][frames[(s, kind)].stat.isin(stats)]
    pooled = lambda kind, stats: pd.concat([sel(s, kind, stats) for s in TUNE], ignore_index=True)
    meas = {"1_flag_yards_2024": sel(2024, "flag", YARDS), "2_flag_yards_2025": sel(2025, "flag", YARDS),
            "3_flag_volume_pooled": pooled("flag", VOLUME), "4_close_yards_pooled": pooled("close", YARDS),
            "5_close_volume_pooled": pooled("close", VOLUME)}
    p1 = judge(meas, "model", ["A", "B"])
    m2 = {k: v[v.shown_on_parlays] for k, v in meas.items()}
    p2 = judge(m2, "P2cur", ["A", "B"])
    flag_all = pd.concat([frames[(s, "flag")] for s in TUNE], ignore_index=True)
    by_stat = {st: {v: compare(flag_all[flag_all.stat == st], "model", v) for v in ("A", "B", "P2cur")}
               for st in NFL_STATS}
    res["nfl"] = {"pff_route_inputs": routes_on, "P1_props_section": p1, "P2_parlays_legs": p2,
                  "by_stat_flag_pooled_vs_model": by_stat,
                  "props_check_flag_pooled": props_check(flag_all, None, ["model", "A", "B", "P2cur"]),
                  "accounting": acc}


# ---------------------------------------------------------------- college (P3, P4)
CFB_STATS = ["pass_yds", "pass_td", "rush_yds", "rec_yds"]


def cfb_frames():
    import cfb_props_nudge_test as N
    import cfb_props_real_lines as R
    from cfbmodel import players
    from nflmodel import odds as O, props as P
    t, pinfo, games = N.table()
    model = P.PropModel.load(N.PARAMS)
    frames, acc = {}, {}
    for kind in ("game_day", "bet_time"):
        tk = t.copy()
        if kind == "bet_time":
            m = tk["played"].astype(bool)
            tk.loc[m, "active"] = tk.loc[m, "expected"].astype(int)
        for season in TUNE:
            pproj = players.walk_forward(tk, first_test=season)
            lines = N.main_lines(season, games)
            rows = R.player_frame(pproj, pinfo)
            j = lines.merge(rows, on=["game_id", "nname"], how="inner")
            x = R.model_chances(j, model)
            g = x[x["y"] != x["line"]]
            d = pd.DataFrame({"game": g.game_id.to_numpy(), "stat": g.stat.to_numpy(), "line": g.line.to_numpy(float),
                              "y": g.y.to_numpy(float),
                              "model": (g.our_over / (g.our_over + g.our_under)).to_numpy(float), "A": g.fair.to_numpy(float),
                              "best_over_dec": np.asarray(O.american_to_decimal(g.best_over), float),
                              "best_under_dec": np.asarray(O.american_to_decimal(g.best_under), float)})
            d["hit"] = (d.y > d.line).astype(float)
            d["B"] = capped(d.model.to_numpy(), d.A.to_numpy(), CAP)
            d["rid"] = [f"cfb|{season}|{kind}|{i}" for i in range(len(d))]
            frames[(season, kind)] = d
            acc[f"{season}_{kind}"] = {"two_sided_lines": int(len(lines)),
                                       "player_games_posted": int(lines[["game_id", "nname"]].drop_duplicates().shape[0]),
                                       "matched_to_projection": int(len(j)), "priced": int(len(x)), "graded_no_push": int(len(g)),
                                       "match_rate": round(len(j) / max(len(lines), 1), 4),
                                       "by_stat_lines": lines.stat.value_counts().to_dict(),
                                       "by_stat_graded": g.stat.value_counts().to_dict()}
            print("cfb", kind, season, acc[f"{season}_{kind}"]["graded_no_push"], flush=True)
    return frames, acc


def cfb(res):
    frames, acc = cfb_frames()
    meas = {f"{i + 1}_all_{s}_{k}": frames[(s, k)] for i, (s, k) in
            enumerate([(2024, "game_day"), (2024, "bet_time"), (2025, "game_day"), (2025, "bet_time")])}
    bt = pd.concat([frames[(s, "bet_time")] for s in TUNE], ignore_index=True)
    for i, st in enumerate(CFB_STATS):
        meas[f"{i + 5}_{st}_bet_time_pooled"] = bt[bt.stat == st]
    p3 = judge(meas, "model", ["A", "B"])
    p4 = judge(meas, "B", ["A"])
    allf = pd.concat(list(frames.values()), ignore_index=True)
    res["cfb"] = {"P3_props_section": p3, "P4_parlays_legs": p4,
                  "props_check_bet_time_pooled": props_check(bt, None, ["model", "A", "B"]),
                  "accounting": acc, "rows_total": int(len(allf))}


def main():
    res = {"plan": "claude/plan-e8-books-price-props-2026-12-05.md", "versions": {"A": "books no-vig (shaded where live)",
           "B": "A + clip(0.2 x gap, +-3 pts), 25-pt conflict at A"}, "holdout": "forward, read in January; not read here"}
    league = sys.argv[1] if len(sys.argv) > 1 else "--nfl"
    {"--nfl": nfl, "--cfb": cfb}[league](res)
    out = HERE / "out" / f"e8_books_price_test_{league[2:]}.json"
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("wrote", out)


if __name__ == "__main__":
    main()
