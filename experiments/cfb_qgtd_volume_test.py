"""Pre-set test (fix E9, Dec 5, 2026): a "smaller role when he plays" factor for college players the
official conference reports list Questionable or Game Time Decision.

Rule: Project doc claude/plan-cfb-qgtd-volume-shade-2026-12-05.md, written and saved before this script
was run. Fixed rules: a version is chosen on the tuning weeks alone and must beat the current board on
every tuning measure of its piece; kept only if better on every measure on tuning and an unseen holdout,
each holdout gain at least 1 paired SE (clustered by game); anything else is a trade-off for Ryan and
waits (decision 0.3). Pieces are judged on their own. Every 2026 week with results has been seen for this
question, so the holdout is forward (a shadow column); weeks 10-13 found the lead and are reported only.

    PFF_DATA_DIR=../pff-data python experiments/cfb_qgtd_volume_test.py [--out experiments/out/cfb_qgtd_volume_test.json]

Current: designations.PLAY_CHANCE (Q 0.66, GTD 0.64) x projection given he plays, the rest to undesignated
teammates (players.shade_for_availability); props price from the projection given he plays.
Versions (m_rec on receptions and receiving yards, m_rush on carries and rushing yards):
  m = [sum actual / sum projection-given-he-plays, listed RB/WR/TE who played]
      / [sum actual / sum projection, undesignated RB/WR/TE with a box line], same weeks, stat proj >= 1,
      fitted on rec_yds (m_rec) and rush_yds (m_rush), capped to [0.5, 1]; walk-forward on weeks < w
      (at least 15 listed-played rows in the family, else 1).
  A: the listed player's projection given he plays x m (piece 2), and his shown projection x m with the
     extra loss to undesignated teammates in proportion (piece 1).
  B: as A with 1 - (1 - m) / 2. Tie-break: B.
Played: PFF offense_summary snaps > 0; missing from PFF on a team PFF covers that week = no snap; other
teams: a box-score line = played, none = unknown (left out of piece 2, zero in piece 1).

Prints aggregates only (PFF stays private) and writes aggregate JSON. Writes nothing else.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from cfbmodel import config as C, designations as DES, pff_data  # noqa: E402
import availability_grade as AG  # noqa: E402

SEASON = 2026
STATS = ["receptions", "rec_yds", "carries", "rush_yds"]
FAM = {"receptions": "rec", "rec_yds": "rec", "carries": "rush", "rush_yds": "rush"}
FIT_STAT = {"rec": "rec_yds", "rush": "rush_yds"}
POS = {"rec_yds": ("WR", "TE", "RB"), "receptions": ("WR", "TE", "RB"), "rush_yds": ("RB",), "carries": ("RB",)}
LISTED = {"Questionable", "Game Time Decision"}
OUT = {"Out", "Doubtful"}
OTHER = {"Probable", "Out (1st Half)"}               # tagged on the board (not a free teammate), not shaded
TUNE_WEEKS, LEAD_WEEKS = range(1, 10), range(10, 14)
MIN_FIT, CAP = 15, (0.5, 1.0)


# ---- data ------------------------------------------------------------------------------------------
def archived() -> tuple[pd.DataFrame, dict]:
    teams = pd.read_csv(C.CACHE / f"teams_{SEASON}.csv")
    school = dict(zip(teams["abbr"], teams["school"]))
    rows, raw = [], {}
    for f in sorted((C.DOCS / "archive").glob(f"{SEASON}_w*.json")):
        a = json.loads(f.read_text())
        gs = a.get("games") or {}
        espn = {k: v.get("game_id") for k, v in gs.items()}
        res, acts = a.get("results") or {}, a.get("actuals") or {}
        for gid, plist in (a.get("players") or {}).items():
            if gid not in res:
                continue
            for p in plist:
                x = (acts.get(gid) or {}).get(str(p["id"]))
                pr = p.get("proj") or {}
                pp = p.get("proj_played") or pr
                raw[(gid, str(p["id"]))] = p
                rows.append({"bg": gid, "game_id": espn.get(gid), "week": int(p["week"]), "abbr": p["team"],
                             "team": school.get(p["team"], p["team"]), "pid": str(p["id"]), "name": p["name"],
                             "key": DES.norm(p["name"]), "pos": str(p.get("pos") or "").upper(),
                             "pc": p.get("play_chance"), "box": x is not None,
                             **{s + "_shown": float(pr.get(s) or 0.0) for s in STATS},
                             **{s + "_pp": float(pp.get(s) or 0.0) for s in STATS},
                             **{s: float((x or {}).get(s) or 0.0) for s in STATS}})
    d = pd.DataFrame(rows)
    d["game_id"] = pd.to_numeric(d["game_id"], errors="coerce")
    return d, raw


def pff_cover(box_names: pd.DataFrame):
    """(team, week) pairs PFF covers and (team, key, week) with offensive snaps > 0 (same
    franchise-to-school matching as availability_grade), or None without the data."""
    if not pff_data.available():
        return None
    off = pff_data.load("offense_summary", [SEASON])
    off["key"] = off["player"].map(DES.norm)
    nm = box_names[["team", "key"]].drop_duplicates()
    ov = off[["franchise_id", "key"]].drop_duplicates().merge(nm, on="key").groupby(["franchise_id", "team"]).size().rename("n").reset_index()
    best = ov.sort_values("n", ascending=False).drop_duplicates("franchise_id").drop_duplicates("team")
    best = best[best["n"] >= 5]
    off = off.drop(columns=[c for c in ("team",) if c in off.columns]).merge(best[["franchise_id", "team"]], on="franchise_id")
    off["snaps"] = pd.to_numeric(off["snap_counts_total"], errors="coerce").fillna(0)
    cov = off[["team", "week"]].drop_duplicates().assign(cov=1)
    snap = off[off["snaps"] > 0].groupby(["team", "key", "week"]).size().rename("pff_snap").reset_index()
    snap["pff_snap"] = 1
    return cov, snap


def build() -> tuple[pd.DataFrame, dict, dict]:
    d, raw = archived()
    acc = {"archived_player_games": len(d)}
    d = d[d["pos"].isin(["RB", "WR", "TE", "QB"])].copy()
    des = AG.outcomes(SEASON)
    des = des[des["last"] != ""].drop_duplicates(["game_id", "team", "key"])
    # designation join, from the report side: RB/WR/TE Q/GTD rows on archived games -> a board player of that school
    # (the reports carry no position: skill players = those with a 2026 box-score line as RB/WR/TE)
    q = des[des["last"].isin(LISTED) & des["game_id"].isin(d["game_id"]) & des["pos"].fillna("").str.upper().isin(["RB", "WR", "TE", "FB"])]
    hit = q.merge(d[["game_id", "team", "key"]].drop_duplicates(), on=["game_id", "team", "key"], how="inner")
    acc["report_qgtd_on_archived_games"] = int(len(q))
    acc["report_qgtd_matched_to_board_player"] = int(len(hit))
    acc["report_qgtd_unmatched_by_week"] = q[~q.set_index(["game_id", "team", "key"]).index.isin(
        hit.set_index(["game_id", "team", "key"]).index)].groupby("week").size().astype(int).to_dict()
    acc["report_qgtd_by_week"] = q.groupby("week").size().astype(int).to_dict()
    d = d.merge(des[["game_id", "team", "key", "last"]], on=["game_id", "team", "key"], how="left")
    games = pd.read_csv(C.CACHE / f"games_{SEASON}.csv")
    box = AG.played_box(SEASON, games.assign(gameday=pd.to_datetime(games["kickoff"], utc=True).dt.tz_convert("America/New_York").dt.date))
    pc = pff_cover(box)
    if pc is not None:
        d = d.merge(pc[0], on=["team", "week"], how="left").merge(pc[1], on=["team", "key", "week"], how="left")
    else:
        d["cov"], d["pff_snap"] = np.nan, np.nan
    d["cov"] = d["cov"].fillna(0).astype(int)
    d["pff"] = d["pff_snap"].fillna(0).astype(int)
    # played outcome: PFF snaps; else a box line (also on a covered team: a name PFF spells differently);
    # else, on a team PFF covers that week, no snap; else unknown
    src = np.where(d["pff"] == 1, "pff", np.where(d["box"], "box", np.where(d["cov"] == 1, "pff_no_snap", "unknown")))
    d["psrc"] = src
    d["played"] = np.select([src == "pff", src == "pff_no_snap", src == "box"], [1.0, 0.0, 1.0], np.nan)
    # who is listed (shaded): weeks <= 10 from the matched last status; weeks 11+ the live board's play_chance
    live = d["week"] >= 11
    d["listed"] = np.where(live, d["pc"].notna(), d["last"].isin(LISTED))
    d["tagged"] = d["listed"] | d["last"].isin(OUT | OTHER)
    d["free"] = ~d["tagged"]
    # current arm. Weeks <= 10: reconstruct today's mechanics on the archived (unshaded) projection
    old = ~live
    cur = {s: d[s + "_shown"].copy() for s in STATS}
    ppl = {s: d[s + "_pp"].copy() for s in STATS}
    grp = [d["bg"], d["abbr"]]
    out_c = pd.Series(np.where(old & d["last"].isin(OUT), 0.0, 1.0), index=d.index)
    ch = pd.Series(np.where(old & d["listed"], d["last"].map(DES.PLAY_CHANCE).fillna(1.0), 1.0), index=d.index)
    for s in STATS:
        b0 = redistribute(cur[s], out_c, d["free"], grp)              # official Out / Doubtful applied
        ppl[s] = ppl[s].where(~old, b0)                                # given he plays = B0 for old weeks
        cur[s] = cur[s].where(~old, redistribute(b0, ch, d["free"], grp))
    for s in STATS:
        d[s + "_cur"], d[s + "_pp"] = cur[s], ppl[s]
    d = d[d["pos"].isin(["RB", "WR", "TE"])].copy()
    ug = d[d["listed"]][["bg", "abbr"]].drop_duplicates().assign(univ=True)
    d = d.merge(ug, on=["bg", "abbr"], how="left")
    d["univ"] = d["univ"].fillna(False).astype(bool)
    acc["rb_wr_te_player_games"] = len(d)
    return d, raw, acc


def redistribute(src: pd.Series, mult: pd.Series, free: pd.Series, grp) -> pd.Series:
    new = src * mult
    lost = (src - new).groupby(grp).transform("sum")
    base = src.where(free, 0.0)
    tot = base.groupby(grp).transform("sum")
    return new + (lost * base / tot.replace(0, np.nan)).fillna(0.0)


# ---- fitting and arms ----------------------------------------------------------------------------------
def fit_m(d: pd.DataFrame, weeks) -> dict:
    w = d[d["week"].isin(list(weeks))]
    out = {}
    for fam, s in FIT_STAT.items():
        L = w[w["listed"] & (w["played"] == 1) & w["pos"].isin(POS[s]) & (w[s + "_pp"] >= 1)]
        B = w[w["free"] & w["box"] & w["pos"].isin(POS[s]) & (w[s + "_cur"] >= 1)]
        if len(L) < MIN_FIT or B[s + "_cur"].sum() <= 0:
            out[fam] = {"m": 1.0, "n": len(L), "raw": None}
            continue
        r = (L[s].sum() / L[s + "_pp"].sum()) / (B[s].sum() / B[s + "_cur"].sum())
        out[fam] = {"m": float(np.clip(r, *CAP)), "n": len(L), "raw": float(r),
                    "listed_ratio": float(L[s].sum() / L[s + "_pp"].sum()), "base_ratio": float(B[s].sum() / B[s + "_cur"].sum())}
    return out


def arm(d: pd.DataFrame, mweek: dict, half: bool) -> pd.DataFrame:
    o = d.copy()
    grp = [o["bg"], o["abbr"]]
    for s in STATS:
        m = o["week"].map(lambda w: mweek[w][FAM[s]]["m"]).astype(float)
        if half:
            m = 1 - (1 - m) / 2
        mult = pd.Series(np.where(o["listed"], m, 1.0), index=o.index)
        o[s + "_new"] = redistribute(o[s + "_cur"], mult, o["free"], grp)
        o[s + "_ppnew"] = o[s + "_pp"] * mult
    return o


# ---- measures ----------------------------------------------------------------------------------------
def paired(diff: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    s = pd.Series(diff).groupby(groups).sum()
    k, n = len(s), len(diff)
    se = float(np.sqrt(k / (k - 1) * (s ** 2).sum()) / n) if k > 1 else float("nan")
    return float(np.mean(diff)), se


def measures(o: pd.DataFrame, weeks) -> dict:
    w = o[o["week"].isin(list(weeks))]
    res = {}
    for label, mask, cur, new in (("p1_universe", w["univ"], "_cur", "_new"),
                                  ("p1_listed", w["univ"] & w["listed"], "_cur", "_new"),
                                  ("p2_played", w["listed"] & (w["played"] == 1), "_pp", "_ppnew")):
        for s in STATS:
            x = w[mask & w["pos"].isin(POS[s])]
            if not len(x):
                res[f"{label}:{s}"] = {"n": 0}
                continue
            e0 = (x[s + cur] - x[s]) ** 2
            e1 = (x[s + new] - x[s]) ** 2
            dm, se = paired((e1 - e0).to_numpy(), x["bg"].to_numpy())
            res[f"{label}:{s}"] = {"n": int(len(x)), "games": int(x["bg"].nunique()), "mse_cur": float(e0.mean()),
                                   "mse_new": float(e1.mean()), "diff": dm, "se": se,
                                   "z": dm / se if se and se == se and se > 0 else 0.0,
                                   "mean_cur": float(x[s + cur].mean()), "mean_new": float(x[s + new].mean()),
                                   "mean_actual": float(x[s].mean())}
    return res


def piece_pass(res: dict, piece: str) -> bool:
    ks = [k for k in res if k.startswith(piece) and res[k].get("n")]
    return bool(ks) and all(res[k]["diff"] < 0 for k in ks)


# ---- props check -------------------------------------------------------------------------------------
def props_check(o: pd.DataFrame, raw: dict, mlead: dict, half: bool) -> dict:
    from nflmodel import cfbpropboard as CPB, parlays as PL, props as P, propmarket as PM
    from nflmodel.scoring import murphy_pair
    log = pd.read_csv(C.DATA.parent / "props" / "cfb_prop_log.csv", dtype={"player_id": str})
    acc = {"log_rows": len(log)}
    log = log[(log["alt"].astype(str).str.lower() == "false") & log["stat"].isin(["rec_yds", "rush_yds"])]
    acc["main_rec_rush"] = len(log)
    log = log.sort_values("logged").drop_duplicates(["game_id", "player_id", "stat"], keep="last")
    acc["latest_per_player_stat"] = len(log)
    L = o[o["listed"] & (o["played"] == 1) & o["week"].isin(list(LEAD_WEEKS))]
    j = log.merge(L[["bg", "pid", "rec_yds", "rush_yds"]], left_on=["game_id", "player_id"], right_on=["bg", "pid"])
    acc["matched_listed_played"] = len(j)

    def two(b):
        try:
            bk = json.loads(b)
        except Exception:  # noqa: BLE001
            return False
        return any(v[0] is not None and v[1] is not None for v in bk.values())
    j = j[j["books"].map(two) & j["fair_over"].notna()]
    acc["two_sided"] = len(j)
    j["actual"] = [r[r["stat"]] for r in j.to_dict("records")]
    j = j[j["actual"] != j["line"]].copy()
    acc["pushes_dropped_left"] = len(j)
    if not len(j):
        return {"acc": acc}
    model = P.PropModel.load(PL.prop_params_path("cfb"))
    probs = {}
    for name, mult in (("cur", None), ("new", True)):
        players = []
        for r in j.to_dict("records"):
            p = json.loads(json.dumps(raw[(r["game_id"], r["player_id"])]))
            pp = dict(p.get("proj_played") or p.get("proj") or {})
            row = o[(o["bg"] == r["game_id"]) & (o["pid"] == r["player_id"])].iloc[0]
            pp.update({s: float(row[s + "_pp"]) for s in STATS})          # given he plays, as in the arm
            if mult:
                for s in STATS:
                    m = mlead[int(p["week"])][FAM[s]]["m"]
                    pp[s] *= 1 - (1 - m) / 2 if half else m
            p.pop("proj_played", None)
            p["proj"] = pp
            players.append(p)
        payload = CPB.with_target_share({"players": {"players": players}})
        lines = j[["game_id", "stat", "line", "fair_over"]].assign(nn=j["player"].map(PM.norm_name))
        ch = CPB._chances(lines.drop_duplicates(["game_id", "nn", "stat", "line"]), payload, model)
        probs[name] = ch[["game_id", "nn", "stat", "line", "p_over", "p_push"]]
    k = lines.merge(probs["cur"], on=["game_id", "nn", "stat", "line"]).merge(probs["new"], on=["game_id", "nn", "stat", "line"], suffixes=("_c", "_n"))
    k = k.merge(j[["game_id", "stat", "line", "actual"]].assign(nn=j["player"].map(PM.norm_name)), on=["game_id", "nn", "stat", "line"])
    y = (k["actual"] > k["line"]).astype(float).to_numpy()
    pc = (k["p_over_c"] / (1 - k["p_push_c"])).to_numpy()
    pn = (k["p_over_n"] / (1 - k["p_push_n"])).to_numpy()
    dm, se = paired((pn - y) ** 2 - (pc - y) ** 2, k["game_id"].to_numpy())
    out = {"acc": {**acc, "priced": len(k)}, "n": int(len(k)), "brier_cur": float(np.mean((pc - y) ** 2)),
           "brier_new": float(np.mean((pn - y) ** 2)), "brier_books": float(np.mean((k["fair_over"].to_numpy() - y) ** 2)),
           "diff": dm, "se": se}
    try:
        out["murphy"] = murphy_pair(pc, pn, y)
    except Exception as exc:  # noqa: BLE001
        out["murphy"] = f"unavailable: {type(exc).__name__}"
    return out


# ---- main --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d, raw, acc = build()
    weeks = sorted(d["week"].unique())
    # sample accounting per week
    sa = []
    for w in weeks:
        x = d[d["week"] == w]
        lst = x[x["listed"]]
        sa.append({"week": int(w), "rb_wr_te": int(len(x)), "matched_designation": int(x["last"].notna().sum()),
                   "listed_qgtd": int(len(lst)), "pff_played": int((lst["psrc"] == "pff").sum()),
                   "pff_no_snap": int((lst["psrc"] == "pff_no_snap").sum()), "box_played": int((lst["psrc"] == "box").sum()),
                   "unknown": int((lst["psrc"] == "unknown").sum()), "played_no_stat": int(((lst["psrc"] == "pff") & ~lst["box"]).sum()),
                   "universe_rows": int(x["univ"].sum()), "universe_team_games": int(x[x["univ"]][["bg", "abbr"]].drop_duplicates().shape[0])})
    sa = pd.DataFrame(sa)
    print("sample accounting (RB/WR/TE):")
    print(sa.to_string(index=False))
    # how many box-line players on PFF-covered teams PFF doesn't list (name-mismatch rate)
    cv = d[(d["cov"] == 1) & d["box"]]
    mism = float((cv["pff"] != 1).mean()) if len(cv) else float("nan")
    lb = d[d["listed"] & (d["cov"] == 1) & d["box"]]
    print(f"  listed players with a box line on covered teams not found in PFF: {int((lb['pff'] != 1).sum())} of {len(lb)}")
    print(f"report-side join: {json.dumps({k: acc[k] for k in acc if k.startswith('report_')}, default=int)}")
    print(f"name-mismatch check: box-line players on PFF-covered teams not found in PFF: {mism:.1%} of {len(cv)}")
    lst = d[d["listed"]]
    print(f"listed Q/GTD: {len(lst)}, played {int((lst['played'] == 1).sum())}, sat {int((lst['played'] == 0).sum())}, "
          f"unknown {int(lst['played'].isna().sum())}; mean chance used {np.where(lst['week'] >= 11, lst['pc'], lst['last'].map(DES.PLAY_CHANCE)).astype(float).mean():.3f}")

    # walk-forward m for each week (tuning) and frozen 1-9 for the lead weeks
    mweek = {}
    for w in weeks:
        mweek[w] = fit_m(d, range(1, w)) if w in TUNE_WEEKS else fit_m(d, TUNE_WEEKS)
    m_final = fit_m(d, range(1, 14))
    print("\nm by week (rec / rush, n listed-played in fit):")
    for w in weeks:
        print(f"  wk {w:2d}: rec {mweek[w]['rec']['m']:.3f} (n {mweek[w]['rec']['n']}), rush {mweek[w]['rush']['m']:.3f} (n {mweek[w]['rush']['n']})")
    print(f"  frozen weeks 1-9 (lead weeks): {json.dumps(fit_m(d, TUNE_WEEKS))}")
    print(f"  weeks 1-13 (would go into the shadow column): {json.dumps(m_final)}")

    out = {"sample_accounting": sa.to_dict("records"), "acc": acc, "name_mismatch_rate": mism,
           "m_week": {int(k): v for k, v in mweek.items()}, "m_1_9": fit_m(d, TUNE_WEEKS), "m_1_13": m_final, "versions": {}}
    for name, half in (("A", False), ("B", True)):
        o = arm(d, mweek, half)
        tune = measures(o, TUNE_WEEKS)
        tp = {"piece1": piece_pass(tune, "p1_"), "piece2": piece_pass(tune, "p2_")}
        # the rule: a piece that fails tuning goes no further; its lead weeks are not read
        lead = {k: x for k, x in measures(o, LEAD_WEEKS).items()
                if (k.startswith("p1_") and tp["piece1"]) or (k.startswith("p2_") and tp["piece2"])}
        v = {"tuning": tune, "lead": lead, "tuning_pass": tp}
        if tp["piece2"]:
            try:
                v["props_lead"] = props_check(o, raw, mweek, half)
            except Exception as exc:  # noqa: BLE001
                v["props_lead"] = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            v["props_lead"] = {"not_read": "piece 2 failed tuning"}
        out["versions"][name] = v
        print(f"\n== Version {name} (candidate minus current; negative better)  tuning pass: {v['tuning_pass']}")
        for per, r in (("tuning wk 1-9", tune), ("lead wk 10-13 (not evidence)", lead)):
            print(f"  [{per}]")
            for k, x in r.items():
                if x.get("n"):
                    print(f"    {k:26s} n {x['n']:4d}  MSE {x['mse_cur']:9.3f} -> {x['mse_new']:9.3f}  diff {x['diff']:+8.3f} ± {x['se']:.3f} (z {x['z']:+.2f})"
                          f"  mean proj {x['mean_cur']:.2f}->{x['mean_new']:.2f}, actual {x['mean_actual']:.2f}")
                else:
                    print(f"    {k:26s} n 0")
        pl = v["props_lead"]
        print(f"  props (lead weeks, main lines): {json.dumps({k: pl[k] for k in pl if k != 'murphy'}, default=float)}")
        if "murphy" in pl:
            print(f"    murphy: {pl['murphy']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
