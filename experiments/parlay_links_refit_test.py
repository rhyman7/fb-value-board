"""Pre-set test (Dec 1, 2026): refit the Parlays page's same-game prop links.

Plan, written before the run: Project doc claude/plan-parlay-links-refit-test-2026-12-01.md.

Lead: the stored links (data/prop_params.json, meta.correlation.pairs, fitted 2013-18) are far above
history for pairs with a quarterback's passing TDs or rushing yards, and treat opposing lead backs as
unrelated. Cause found before the run: fit_rhos matches "both over" given each leg's chance, so a leg
chance that is a few points off is absorbed into the link.

Versions (the link table only; single-leg chances are never touched):
  current  the stored links
  A        the same method rerun today: fitted against the tuning-season model's leg chances
  B        fitted against the saved production model's leg chances (the ones the page prices with)
  C        as B, with each kind of leg (stat, role) first shifted on the log-odds scale so its average
           chance equals its hit rate over the fitting seasons
Scoring, the same for every version: chance both over = copula(production leg chances, the link).

Seasons: tuning 2013-2018, links for a tuning season fitted on the other five (leave one season out);
holdout 2019-2025, links fitted on 2013-18. 2026 reported, not judged.

Pieces, each judged on its own:
  qb     every pair with a quarterback's rushing yards or passing TDs as a leg
  other  every other pair
Measures, 4 per piece (8): Brier and log loss of "both over" on tuning and on the holdout, candidate
minus current (lower is better), over pairs whose kind has a link in current and in the version.
Standard errors paired and clustered by game.

RULE (fixed): per piece, a version goes to the holdout only if it beats current on both tuning measures
of that piece; if several do, the lowest tuning log loss on that piece; if none, the holdout is not read
for that piece. Kept only if better on all four, each holdout gain at least 1 standard error. Kept is
provisional (January recheck on the full 2026 season). Anything else: not kept, or a trade-off for Ryan.

Reported, not judged: Murphy decomposition, calibration of headline pairs, the three-leg stack, the
2023-25 closing-line checks, 2026 to date, sample accounting.

Usage: python experiments/parlay_links_refit_test.py     (no credits; writes experiments/out/parlay_links_refit_test.json)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from nflmodel import config as C, propbackfill as B, propmarket as PM, props as P, propsim as S  # noqa: E402
from nflmodel.scoring import murphy_pair  # noqa: E402
import props_calibration as PC  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "parlay_links_refit_test.json"
TUNE = list(range(2013, 2019))
HOLD = list(range(2019, 2026))
QB_LEGS = {"rush_yds", "pass_td"}
HEAD = [("Both QBs' passing TDs (1+)", "opp|pass_td@QB|pass_td@QB"), ("Both QBs' passing yards", "opp|pass_yds@QB|pass_yds@QB"),
        ("QB passing yards + top receiver's yards", "team|pass_yds@QB|rec_yds@R1"),
        ("Opposing lead backs' rushing yards", "opp|rush_yds@RB1|rush_yds@RB1"),
        ("QB's passing TDs + his rushing yards", "self|pass_td|rush_yds"),
        ("Both QBs' rushing yards", "opp|rush_yds@QB|rush_yds@QB")]


def pairs(lg):
    """propsim.pairs, a season at a time, keeping each leg's row id (lid) for centring."""
    out = []
    for _, g in lg.groupby("season"):
        j = S.pairs(g.drop(columns=["season"]).assign(season=g["season"].to_numpy()))
        out.append(j[["game_id", "season_a", "key", "lid_a", "lid_b", "p_a", "p_b", "hit_a", "hit_b", "role_a", "stat_a", "role_b", "stat_b"]])
    j = pd.concat(out, ignore_index=True).rename(columns={"season_a": "season"})
    qa = (j.role_a == "QB") & j.stat_a.isin(QB_LEGS)
    qb = (j.role_b == "QB") & j.stat_b.isin(QB_LEGS)
    j["piece"] = np.where(qa | qb, "qb", "other")
    return j.drop(columns=["role_a", "stat_a", "role_b", "stat_b"])


def centred(lg, seasons):
    """Each kind of leg shifted on the log-odds scale to its hit rate over `seasons`; array by lid."""
    cp = lg["p"].to_numpy(float).copy()
    fit = lg["season"].isin(seasons).to_numpy()
    for _, idx in lg.groupby(["stat", "role"]).indices.items():
        m = np.zeros(len(lg), bool)
        m[idx] = True
        f = m & fit
        if f.sum() < 50:
            continue
        lo = np.log(np.clip(cp[f], 1e-4, 1 - 1e-4) / (1 - np.clip(cp[f], 1e-4, 1 - 1e-4)))
        target = lg["hit"].to_numpy()[f].mean()
        c = optimize.brentq(lambda c: (1 / (1 + np.exp(-(lo + c)))).mean() - target, -3, 3)
        la = np.log(np.clip(cp[m], 1e-4, 1 - 1e-4) / (1 - np.clip(cp[m], 1e-4, 1 - 1e-4)))
        cp[m] = 1 / (1 + np.exp(-(la + c)))
    return cp


def fit(pr, seasons, cp=None):
    d = pr[pr.season.isin(seasons)]
    if cp is not None:
        d = d.assign(p_a=cp[d.lid_a.to_numpy()], p_b=cp[d.lid_b.to_numpy()])
    return {k: v[0] for k, v in S.fit_rhos(d).items()}


def score(d, col):
    """Candidate minus current on Brier and log loss, with the game-clustered standard error."""
    y = (d.hit_a * d.hit_b).to_numpy()
    out = {"pairs": int(len(d)), "games": int(d.game_id.nunique()), "happened": round(float(y.mean()), 5),
           "said_current": round(float(d.p_cur.mean()), 5), "said_candidate": round(float(d[col].mean()), 5)}
    for name, f in (("brier", lambda p: (p - y) ** 2),
                    ("log_loss", lambda p: -(y * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - y) * np.log(1 - np.clip(p, 1e-4, 1 - 1e-4))))):
        diff = f(d[col].to_numpy()) - f(d.p_cur.to_numpy())
        cl = pd.Series(diff).groupby(d.game_id.to_numpy()).sum()
        out[name] = {"current": round(float(f(d.p_cur.to_numpy()).mean()), 6), "candidate": round(float(f(d[col].to_numpy()).mean()), 6),
                     "diff": round(float(diff.mean()), 7), "se": round(float(np.sqrt((cl ** 2).sum()) / len(d)), 7)}
    return out


def real_line_pairs():
    """The Dec 1 closing-line checks: observed over rates and 'both over', DK/FD main lines 2023-25."""
    rows = []
    for season in (2023, 2024, 2025):
        s = B.load(season, "close")
        s = s[s.market.isin(["player_pass_yds", "player_reception_yds", "player_rush_yds"]) & s.book.isin(["draftkings", "fanduel"])].copy()
        s["side"] = s.side.str.lower()
        s["nname"] = s.player.map(PM.norm_name)
        two = s.groupby(["game_id", "nname", "market", "book", "line"]).side.nunique().reset_index()
        two = two[two.side == 2].sort_values("book").drop_duplicates(["game_id", "nname", "market"])
        pg = pd.read_csv(C.CACHE / f"player_games_{season}.csv", dtype={"player_id": str})
        info = pd.read_csv(C.CACHE / f"player_info_{season}.csv", dtype={"player_id": str})
        info["nname"] = info.name.map(PM.norm_name)
        info = info.drop_duplicates("nname", keep=False)
        rows.append(two.merge(pg.merge(info[["player_id", "nname", "position"]], on="player_id"), on=["game_id", "nname"]))
    m = pd.concat(rows)
    qb = m[(m.market == "player_pass_yds") & (m.pass_att >= 10)].sort_values("pass_att", ascending=False).drop_duplicates(["game_id", "posteam"])
    qb = qb[qb.pass_yds != qb.line].assign(over=lambda d: (d.pass_yds > d.line).astype(int))
    r1 = m[m.market == "player_reception_yds"].sort_values("line", ascending=False).drop_duplicates(["game_id", "posteam"])
    r1 = r1[r1.rec_yds != r1.line].assign(over=lambda d: (d.rec_yds > d.line).astype(int))
    rb = m[(m.market == "player_rush_yds") & (m.position != "QB") & (m.carries > 0)].sort_values("line", ascending=False).drop_duplicates(["game_id", "posteam"])
    rb = rb[rb.rush_yds != rb.line].assign(over=lambda d: (d.rush_yds > d.line).astype(int))
    K = ["game_id", "posteam", "defteam", "over"]
    opp = lambda a, b, once: (lambda j: j[j.posteam_a < j.posteam_b] if once else j)(
        a[K].merge(b[K], left_on=["game_id", "defteam"], right_on=["game_id", "posteam"], suffixes=("_a", "_b")))
    own = qb[K].merge(r1[K], on=["game_id", "posteam"], suffixes=("_a", "_b"))
    return [("QB passing yards + own top receiver", "team|pass_yds@QB|rec_yds@R1", own),
            ("Both QBs' passing yards", "opp|pass_yds@QB|pass_yds@QB", opp(qb, qb, True)),
            ("QB passing yards + opposing top receiver", "opp|pass_yds@QB|rec_yds@R1", opp(qb, r1, False)),
            ("Opposing lead backs' rushing yards", "opp|rush_yds@RB1|rush_yds@RB1", opp(rb, rb, True))]


def main():
    proj = PC.load_proj(None)
    proj = proj[proj.season <= 2026]
    prod = P.PropModel.load()
    stored = {k: v[0] for k, v in prod.meta["correlation"]["pairs"].items()}
    played = proj[proj.played.astype(bool)]
    lp = S.legs(played, prod).reset_index(drop=True)
    lp["lid"] = np.arange(len(lp))
    tr = proj[proj.season.isin(TUNE)]
    lt = S.legs(tr[tr.played.astype(bool)], P.PropModel(PC.FAMILY).fit(tr)).reset_index(drop=True)
    lt["lid"] = np.arange(len(lt))
    pp, pt = pairs(lp), pairs(lt)

    # ---- links: leave one tuning season out, and all of tuning for the holdout and 2026
    sets = {s: [t for t in TUNE if t != s] for s in TUNE}
    sets["all"] = TUNE
    links = {"A": {}, "B": {}, "C": {}}
    for tag, seasons in sets.items():
        links["A"][tag] = fit(pt, seasons)
        links["B"][tag] = fit(pp, seasons)
        links["C"][tag] = fit(pp, seasons, centred(lp, seasons))
    tag_of = pp.season.map(lambda s: s if s in TUNE else "all").to_numpy()
    pp["rho_cur"] = pp.key.map(stored)
    for v in links:
        pp["rho_" + v] = [links[v][t].get(k, np.nan) for t, k in zip(tag_of, pp.key)]
    pp["p_cur"] = S.joint_over(pp.p_a.to_numpy(), pp.p_b.to_numpy(), pp.rho_cur.fillna(0).to_numpy())
    for v in links:
        pp["p_" + v] = S.joint_over(pp.p_a.to_numpy(), pp.p_b.to_numpy(), pp["rho_" + v].fillna(0).to_numpy())
    pp["period"] = np.where(pp.season.isin(TUNE), "tuning", np.where(pp.season.isin(HOLD), "holdout", "2026"))

    rep = {"plan": "claude/plan-parlay-links-refit-test-2026-12-01.md", "tuning": [TUNE[0], TUNE[-1]], "holdout": [HOLD[0], HOLD[-1]],
           "pieces": {}, "links": {}}
    # ---- the rule, per piece
    for piece in ("qb", "other"):
        res = {"tuning": {}, "holdout": None, "y2026": None, "chosen": None, "verdict": None}
        ok = {}
        for v in links:
            d = pp[(pp.piece == piece) & (pp.period == "tuning") & pp.rho_cur.notna() & pp["rho_" + v].notna()]
            res["tuning"][v] = score(d, "p_" + v)
            if res["tuning"][v]["brier"]["diff"] < 0 and res["tuning"][v]["log_loss"]["diff"] < 0:
                ok[v] = res["tuning"][v]["log_loss"]["candidate"]
        if ok:
            v = min(ok, key=ok.get)
            res["chosen"] = v
            sel = lambda per: pp[(pp.piece == piece) & (pp.period == per) & pp.rho_cur.notna() & pp["rho_" + v].notna()]
            h = sel("holdout")
            res["holdout"] = score(h, "p_" + v)
            res["y2026"] = score(sel("2026"), "p_" + v)
            y = (h.hit_a * h.hit_b).to_numpy()
            res["murphy_holdout"] = {k: x for k, x in murphy_pair(h.p_cur.to_numpy(), h["p_" + v].to_numpy(), y).items()}
            t = sel("tuning")
            res["murphy_tuning"] = murphy_pair(t.p_cur.to_numpy(), t["p_" + v].to_numpy(), (t.hit_a * t.hit_b).to_numpy())
            for mm in ("murphy_holdout", "murphy_tuning"):
                for side in ("current", "candidate"):
                    res[mm][side].pop("bins", None)
            hb, hl = res["holdout"]["brier"], res["holdout"]["log_loss"]
            passed = all(x["diff"] < 0 and -x["diff"] >= x["se"] for x in (hb, hl))
            better = sum(x["diff"] < 0 for x in (hb, hl))
            res["verdict"] = "kept (provisional)" if passed else ("not kept" if better == 0 else "trade-off")
        else:
            res["verdict"] = "not kept (no version beat current on both tuning measures; holdout not read)"
        rep["pieces"][piece] = res

    # ---- reported, not judged
    head = []
    for label, key in HEAD:
        for per in ("tuning", "holdout", "2026"):
            d = pp[(pp.key == key) & (pp.period == per)]
            if d.empty:
                continue
            y = d.hit_a * d.hit_b
            row = {"pair": label, "period": per, "pairs": int(len(d)), "happened": round(float(y.mean()), 4),
                   "se": round(float(np.sqrt(y.mean() * (1 - y.mean()) / len(d))), 4), "independent": round(float((d.p_a * d.p_b).mean()), 4),
                   "current": round(float(d.p_cur.mean()), 4)}
            for v in links:
                row[v] = round(float(d["p_" + v].mean()), 4)
            head.append(row)
    rep["headline_pairs"] = head
    rep["links"] = {key: {"stored": stored.get(key), **{v: links[v]["all"].get(key) for v in links}} for _, key in HEAD}
    alls = pd.DataFrame({"stored": stored, **{v: links[v]["all"] for v in links}})
    rep["link_table_summary"] = {"kinds_stored": int(alls.stored.notna().sum()),
                                 **{f"kinds_{v}": int(alls[v].notna().sum()) for v in links},
                                 **{f"mean_abs_change_{v}": round(float((alls[v] - alls.stored).abs().mean()), 4) for v in links},
                                 "only_in_stored": sorted(alls.index[alls.stored.notna() & alls.C.isna()]),
                                 "only_in_refit": sorted(alls.index[alls.stored.isna() & alls.C.notna()])}
    rep["all_links"] = {k: {c: (None if pd.isna(x) else float(x)) for c, x in r.items()} for k, r in alls.round(4).iterrows()}

    # three-leg stack on the holdout: QB passing yards with his top two receivers' yards
    q = lp[(lp.role == "QB") & (lp.stat == "pass_yds") & lp.season.isin(HOLD)]
    r1 = lp[(lp.role == "R1") & (lp.stat == "rec_yds")]
    r2 = lp[(lp.role == "R2") & (lp.stat == "rec_yds")]
    t = q.merge(r1, on=["game_id", "team"], suffixes=("", "_1")).merge(r2, on=["game_id", "team"], suffixes=("", "_2"))
    from scipy import stats
    z0 = np.random.default_rng(0).standard_normal((20000, 3))
    trip = {"stacks": int(len(t)), "happened": round(float((t.hit * t.hit_1 * t.hit_2).mean()), 4), "independent": round(float((t.p * t.p_1 * t.p_2).mean()), 4)}
    for name, tab in [("current", stored)] + [(v, links[v]["all"]) for v in links]:
        R = np.eye(3)
        R[0, 1] = R[1, 0] = tab.get("team|pass_yds@QB|rec_yds@R1", 0)
        R[0, 2] = R[2, 0] = tab.get("team|pass_yds@QB|rec_yds@R2", 0)
        R[1, 2] = R[2, 1] = tab.get("team|rec_yds@R1|rec_yds@R2", 0)
        z = z0 @ np.linalg.cholesky(S.nearest_corr(R)).T
        th = stats.norm.isf(np.clip(t[["p", "p_1", "p_2"]].to_numpy(float), 1e-6, 1 - 1e-6))
        trip[name] = round(float(np.mean([(z > row).all(axis=1).mean() for row in th])), 4)
    rep["three_leg_holdout"] = trip

    # real lines 2023-25
    real = []
    for label, key, d in real_line_pairs():
        a, b, both = d.over_a.mean(), d.over_b.mean(), (d.over_a * d.over_b).mean()
        row = {"pair": label, "pairs": int(len(d)), "games": int(d.game_id.nunique()), "happened": round(float(both), 4),
               "se": round(float(np.sqrt(both * (1 - both) / d.game_id.nunique())), 4), "independent": round(float(a * b), 4),
               "current": round(float(S.joint_over(np.array([a]), np.array([b]), stored.get(key, 0))[0]), 4)}
        for v in links:
            row[v] = round(float(S.joint_over(np.array([a]), np.array([b]), links[v]["all"].get(key, 0))[0]), 4)
        real.append(row)
    rep["real_lines_2023_25"] = real

    # sample accounting
    acc = []
    for s in sorted(played.season.unique()):
        d = pp[pp.season == s]
        acc.append({"season": int(s), "player_games": int((played.season == s).sum()), "legs": int((lp.season == s).sum()),
                    "pairs": int(len(d)), "pairs_with_stored_link": int(d.rho_cur.notna().sum()),
                    **{f"scored_{v}": int((d.rho_cur.notna() & d["rho_" + v].notna()).sum()) for v in links}})
    rep["sample_accounting"] = acc

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1, default=float))
    for piece, r in rep["pieces"].items():
        print(f"\n== piece {piece}: {r['verdict']}  (chosen {r['chosen']})")
        for v, x in r["tuning"].items():
            print(f"   tuning  {v}: pairs {x['pairs']:8d}  Brier {x['brier']['diff']:+.6f} ± {x['brier']['se']:.6f}   log loss {x['log_loss']['diff']:+.6f} ± {x['log_loss']['se']:.6f}")
        for per in ("holdout", "y2026"):
            x = r[per]
            if x:
                print(f"   {per:7s} {r['chosen']}: pairs {x['pairs']:8d}  Brier {x['brier']['diff']:+.6f} ± {x['brier']['se']:.6f}   log loss {x['log_loss']['diff']:+.6f} ± {x['log_loss']['se']:.6f}"
                      f"   said {x['said_current']:.4f} -> {x['said_candidate']:.4f}, happened {x['happened']:.4f}")
    print(pd.DataFrame(head).to_string(index=False))
    print(pd.DataFrame(real).to_string(index=False))
    print(trip)
    print(pd.DataFrame(acc).to_string(index=False))
    print(json.dumps(rep["links"], indent=0))


if __name__ == "__main__":
    main()
