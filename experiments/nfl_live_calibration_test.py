"""Pre-set test (Dec 3, 2026): fit the NFL player calibration on the shares the live board uses.

Plan, written before any run: Project doc claude/plan-nfl-live-calibration-on-expected-shares-test-2026-12-03.md.
Lead: experiments/nfl_live_vs_backtest_proj_check.py (PROPS.md).

  current   calibration fitted on shares among the players who played, applied to shares among everyone
            expected to play (what the live build does for an upcoming week)
  A         fitted on expected-set shares, applied to expected-set shares

Both from one blind game frame; today's prop widths for both. Pieces, each on its own: receiving
(receiving yards, receptions; WR, TE, RB) and rushing (rushing yards, carries; RB).

Measures (8 a piece), A minus current, players expected to play who played:
  1, 2  average miss of the yardage projection, 2017-21 and 2022-25
  3, 4  average miss of the volume projection, 2017-21 and 2022-25
  5, 6  Brier at the DraftKings/FanDuel main lines (pricing snapshot), yardage: 2023-24 and 2025
  7, 8  the same for volume
A goes to the holdout for a piece only if better on 1, 3, 5 and 7; kept only if better on all eight,
with 2, 4, 6 and 8 each by at least one standard error (paired, clustered by game). Reported only:
floor rungs 2023-25 and the 2026 live log.

    python experiments/nfl_live_calibration_test.py     # writes experiments/out/nfl_live_calibration_test.json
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
from nflmodel import config as C, odds as O, propbackfill as B, propmarket as PM, props as P, players as PL  # noqa: E402

OUT = HERE / "out" / "nfl_live_calibration_test.json"
TUNE, HOLD = list(range(2017, 2022)), list(range(2022, 2026))
PIECES = {"receiving": {"yards": "rec_yds", "volume": "receptions", "groups": ["WR", "TE", "RB"]},
          "rushing": {"yards": "rush_yds", "volume": "carries", "groups": ["RB"]}}
KEY = ["game_id", "player_id"]


def cl(d, game):
    s = pd.DataFrame({"d": np.asarray(d, float), "g": np.asarray(game)}).dropna()
    if len(s) < 2:
        return (float(s.d.mean()) if len(s) else float("nan")), float("nan"), int(len(s))
    t = s.groupby("g").d.agg(["sum", "count"])
    n, m = len(s), len(t)
    r = t["sum"] - s.d.mean() * t["count"]
    return float(s.d.mean()), (float(np.sqrt((r ** 2).sum() * m / (m - 1)) / n) if m > 1 else float("nan")), n


def build():
    import nfl_live_vs_backtest_proj_check as T
    t = T.tables()
    avg = PL.season_average(t)
    bet = PL.walk_forward(t, first_test=2017).merge(avg, on=KEY, how="left")
    hyb = pd.concat([T.hybrid_walk(t, s) for s in sorted(t.season.unique()) if s >= 2017], ignore_index=True).merge(avg, on=KEY, how="left")
    return hyb, bet


def chance(rows, model, stat, grp, line):
    over, _, under = model.probs(rows.reset_index(drop=True), stat, grp, np.asarray(line, float))
    return np.asarray(over) / np.maximum(np.asarray(over) + np.asarray(under), 1e-9)


def miss(cur, cand, stat, groups, seasons):
    a = cur[cur.season.isin(seasons) & cur["group"].isin(groups)]
    j = a[KEY + ["group", "season", "played", "active", "active_pre", stat, stat + "_proj"]].merge(
        cand[KEY + [stat + "_proj"]], on=KEY, suffixes=("_cur", "_a"))
    j = j[j.played.astype(bool) & (j.active == 1) & (j.active_pre == 1)]
    lo = P.SPECS[stat].min_proj or 0.0
    j = j[(j[stat + "_proj_cur"] >= lo) | (j[stat + "_proj_a"] >= lo)]
    y = j[stat].to_numpy(float)
    d = np.abs(y - j[stat + "_proj_a"]) - np.abs(y - j[stat + "_proj_cur"])
    m, se, n = cl(d, j.game_id)
    return {"n": n, "diff": m, "se": se, "miss_current": float(np.abs(y - j[stat + "_proj_cur"]).mean()), "miss_a": float(np.abs(y - j[stat + "_proj_a"]).mean()),
            "bias_current": float((y - j[stat + "_proj_cur"]).mean()), "bias_a": float((y - j[stat + "_proj_a"]).mean())}


def named(tab, season):
    info = pd.read_csv(C.CACHE / f"player_info_{season}.csv", dtype={"player_id": str})
    r = tab[(tab.season == season) & tab.played.astype(bool)].merge(info[["player_id", "name"]], on="player_id", how="left")
    r["nname"] = r["name"].map(PM.norm_name)
    return r[~r.duplicated(["game_id", "nname"], keep=False)]


def season_lines(season):
    """Main two-sided lines (books' no-vig averaged per line) and over-only alternate rungs."""
    s = B.load(season, "flag").copy()
    s["nname"] = s["player"].map(PM.norm_name)
    s["side"] = s["side"].str.lower()
    s["stat"] = s["market"].map(PM.MARKET_STAT)
    alt = s["market"].str.contains("alternate")
    m = s[~alt & s.side.isin(["over", "under"])]
    w = m.pivot_table(index=["game_id", "nname", "stat", "line", "book"], columns="side", values="price", aggfunc="last").reset_index().dropna(subset=["over", "under"])
    w["fair"] = O.no_vig_power(w["over"], w["under"])[0]
    main = w.groupby(["game_id", "nname", "stat", "line"], as_index=False)["fair"].mean()
    a = s[alt & (s.side == "over")].copy()
    a["imp"] = 1 / O.american_to_decimal(a["price"])
    rungs = a.groupby(["game_id", "nname", "stat", "line"], as_index=False)["imp"].mean()
    posted = m.drop_duplicates(["game_id", "nname", "stat"]).groupby("stat").size().to_dict()
    return main, rungs[(rungs.imp >= 0.65) & (rungs.imp <= 0.95)], posted


def at_lines(lines, cur_n, a_n, model, stat, groups, ref="fair"):
    """Brier of each version at these lines, on the props both versions price."""
    x = lines[lines.stat == stat]
    out = []
    for g in groups:
        c = x.merge(cur_n[cur_n["group"] == g], on=["game_id", "nname"], how="inner")
        a = x.merge(a_n[a_n["group"] == g], on=["game_id", "nname"], how="inner")
        if c.empty or a.empty or ((stat, g) not in model.counts and (stat, g) not in model.yards):
            continue
        c, a = c[P.eligible(c, stat, g)], a[P.eligible(a, stat, g)]
        k = ["game_id", "player_id", "line"]
        both = c[k].merge(a[k], on=k)
        c = c.merge(both, on=k).sort_values(k).reset_index(drop=True)
        a = a.merge(both, on=k).sort_values(k).reset_index(drop=True)
        if c.empty:
            continue
        y = P.actual(c, stat)
        line = c["line"].to_numpy(float)
        d = pd.DataFrame({"game_id": c.game_id, "y": y, "line": line, "ref": c[ref].to_numpy(float),
                          "p_cur": chance(c, model, stat, g, line), "p_a": chance(a, model, stat, g, line)})
        out.append(d[d.y != d.line])
    if not out:
        return None
    return pd.concat(out, ignore_index=True)


def brier_block(d):
    if d is None or d.empty:
        return {"props": 0}
    hit = (d.y > d.line).to_numpy(float)
    m, se, n = cl((d.p_a - hit) ** 2 - (d.p_cur - hit) ** 2, d.game_id)
    return {"props": n, "games": int(d.game_id.nunique()), "diff": m, "se": se, "brier_current": float(((d.p_cur - hit) ** 2).mean()),
            "brier_a": float(((d.p_a - hit) ** 2).mean()), "brier_books": float(((d.ref - hit) ** 2).mean()),
            "over_rate": float(hit.mean()), "says_current": float(d.p_cur.mean()), "says_a": float(d.p_a.mean()), "books_say": float(d.ref.mean())}


def main():
    cur, a = build()
    model = P.PropModel.load()
    res = {"plan": "claude/plan-nfl-live-calibration-on-expected-shares-test-2026-12-03.md", "tuning": TUNE, "holdout": HOLD, "pieces": {}, "accounting": {}}
    lines, named_tabs = {}, {}
    for s in (2023, 2024, 2025):
        lines[s] = season_lines(s)
        named_tabs[s] = (named(cur, s), named(a, s))
    for piece, pc in PIECES.items():
        r = {"measures": {}}
        r["measures"]["1_yards_miss_tuning"] = miss(cur, a, pc["yards"], pc["groups"], TUNE)
        r["measures"]["3_volume_miss_tuning"] = miss(cur, a, pc["volume"], pc["groups"], TUNE)
        tl = {}
        for kind in ("yards", "volume"):
            parts = [at_lines(lines[s][0], *named_tabs[s], model, pc[kind], pc["groups"]) for s in (2023, 2024)]
            parts = [p for p in parts if p is not None]
            tl[kind] = brier_block(pd.concat(parts, ignore_index=True) if parts else None)
        r["measures"]["5_yards_lines_2023_24"], r["measures"]["7_volume_lines_2023_24"] = tl["yards"], tl["volume"]
        tb = {k: bool(v.get("diff", 1) < 0) for k, v in r["measures"].items()}
        r["tuning_better"], r["to_holdout"] = tb, bool(all(tb.values()))
        if r["to_holdout"]:
            h = {"2_yards_miss_holdout": miss(cur, a, pc["yards"], pc["groups"], HOLD), "4_volume_miss_holdout": miss(cur, a, pc["volume"], pc["groups"], HOLD),
                 "6_yards_lines_2025": brier_block(at_lines(lines[2025][0], *named_tabs[2025], model, pc["yards"], pc["groups"])),
                 "8_volume_lines_2025": brier_block(at_lines(lines[2025][0], *named_tabs[2025], model, pc["volume"], pc["groups"]))}
            r["measures"].update(h)
            hb = {k: bool(v.get("diff", 1) < -v.get("se", 0)) for k, v in h.items()}
            r["holdout_better_by_1se"], r["kept"] = hb, bool(all(hb.values()))
            # reported only: floor rungs and the 2026 live log
            parts = [at_lines(lines[s][1], *named_tabs[s], model, pc["yards"], pc["groups"], ref="imp") for s in (2023, 2024, 2025)]
            parts = [p for p in parts if p is not None]
            r["reported_floor_rungs_2023_25"] = brier_block(pd.concat(parts, ignore_index=True) if parts else None)
        else:
            r["kept"] = False
        res["pieces"][piece] = r
        m = r["measures"]
        print(piece, "tuning:", {k: (round(v["diff"], 5), round(v["se"], 5)) for k, v in m.items() if k[0] in "1357"}, "->", "holdout" if r["to_holdout"] else "stops", flush=True)
        if r["to_holdout"]:
            print("   holdout:", {k: (round(v["diff"], 5), round(v["se"], 5)) for k, v in m.items() if k[0] in "2468"}, "kept", r["kept"], flush=True)
    # reported: the 2026 live log, for any piece that reached the holdout
    if any(r["to_holdout"] for r in res["pieces"].values()):
        import nfl_prop_lean_diag as Dg
        d, _ = Dg.live()
        for piece, pc in PIECES.items():
            if not res["pieces"][piece]["to_holdout"]:
                continue
            live = {}
            for kind in ("yards", "volume"):
                stat = pc[kind]
                x = d[(d.stat == stat) & d.pos.isin(pc["groups"])]
                c = x.merge(cur[cur.season == 2026].drop(columns=[k for k in ("pos", "team", "week", "season") if k in cur.columns]), on=KEY, how="inner", suffixes=("", "_t"))
                aa = x.merge(a[a.season == 2026].drop(columns=[k for k in ("pos", "team", "week", "season") if k in a.columns]), on=KEY, how="inner", suffixes=("", "_t"))
                pc_, pa_ = np.full(len(c), np.nan), np.full(len(aa), np.nan)
                for g in pc["groups"]:
                    mc, ma = (c["group"] == g).to_numpy(), (aa["group"] == g).to_numpy()
                    if mc.any():
                        pc_[mc] = chance(c[mc], model, stat, g, c.loc[mc, "line"])
                        pa_[ma] = chance(aa[ma], model, stat, g, aa.loc[ma, "line"])
                m, se, n = cl((pa_ - c.y) ** 2 - (pc_ - c.y) ** 2, c.game_id)
                live[kind] = {"props": n, "diff": m, "se": se, "brier_board_logged": float(((c.p - c.y) ** 2).mean()), "brier_current_rebuilt": float(np.nanmean((pc_ - c.y) ** 2)),
                              "brier_a": float(np.nanmean((pa_ - c.y) ** 2)), "brier_books": float(((c.fair - c.y) ** 2).mean()),
                              "over_rate": float(c.y.mean()), "says_current": float(np.nanmean(pc_)), "says_a": float(np.nanmean(pa_))}
            res["pieces"][piece]["reported_live_2026"] = live
    for s in sorted(set(TUNE + HOLD)):
        x = cur[(cur.season == s) & cur["group"].isin(["WR", "TE", "RB"])]
        res["accounting"][str(s)] = {"expected": int((x.active_pre == 1).sum()), "expected_and_played": int(((x.active_pre == 1) & (x.active == 1) & x.played.astype(bool)).sum()),
                                     "played_not_expected": int(((x.active_pre == 0) & (x.active == 1) & x.played.astype(bool)).sum())}
    for s in (2023, 2024, 2025):
        res["accounting"][f"lines_{s}"] = {"posted_main_props_by_stat": {k: int(v) for k, v in lines[s][2].items() if k in ("rec_yds", "receptions", "rush_yds", "carries")},
                                           "two_sided_line_rows": int(len(lines[s][0][lines[s][0].stat.isin(["rec_yds", "receptions", "rush_yds", "carries"])]))}
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
