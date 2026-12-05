"""Pre-set test (Dec 4, 2026, fix E5): a level offset for NFL skill players the books post a line for.

    PFF_DATA_DIR=<pff-data clone> python experiments/nfl_posted_offset_test.py

Plan, written before any run: Project doc claude/plan-nfl-posted-player-offset-2026-12-04.md.

Rule (fixed before the run): versions are chosen on the tuning seasons alone (2024 and 2025 lines,
walk-forward offsets). A version goes on only if it is better than the current chain on all 7
tuning measures of a piece. The holdout is 2026 week 15 on, read in January from a waiting shadow
column; it is NOT read here. Kept only if better on every measure on both, each holdout gain at
least 1 standard error. Pieces judged on their own. Standard errors paired and clustered by game.

  current  the board's chain projection (plain step as the live build mixes it, then the boosted
           model for WR/RB), rebuilt as in experiments/nfl_live_chain_test.py
  B1       + offset for player-games with a posted main line (either stat of the piece) at the
           pricing snapshot; offset = mean(result - current) over such player-games who played in
           the earlier line seasons (2023 .. s-1), per piece and stat; floored at 0
  B2       + half that offset (tie-break if both pass: B2)

Measures per piece: Brier at the pricing-snapshot main lines (yards, volume), at the closing main
lines (yards, volume), at the floor rungs (yards, pricing snapshot); squared miss of the yardage
and volume projections for posted player-games who played. Writes scores only, never PFF rows.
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
from nflmodel import config as C, data, odds as O, players as PL, players_ml as ML, propbackfill as B, propmarket as PM, props as P, roles  # noqa: E402
from nflmodel.scoring import murphy_pair  # noqa: E402
import nfl_live_calibration_test as L  # noqa: E402
import nfl_live_vs_backtest_proj_check as T  # noqa: E402

OUT = HERE / "out" / "nfl_posted_offset_test.json"
KEY = L.KEY
LINE_SEASONS = [2023, 2024, 2025]
TUNE = [2024, 2025]
PIECES = {"WR receiving": ("rec_yds", "receptions", "WR"), "RB receiving": ("rec_yds", "receptions", "RB"),
          "RB rushing": ("rush_yds", "carries", "RB"), "TE receiving": ("rec_yds", "receptions", "TE")}
VERSIONS = {"B1": 1.0, "B2": 0.5}


def current_chain():
    """The board's chain for the line seasons (current version only)."""
    t = T.tables()
    games, _, _ = data.load_all(refresh=False, verbose=False)
    R = roles.load_all(games, refresh_current=False, verbose=False)
    gd = PL.walk_forward(t.drop(columns="active_pre"), first_test=2014)
    hyb = pd.concat([T.hybrid_walk(t, s) for s in LINE_SEASONS], ignore_index=True)
    gdF, hybF = (ML.add_features(x[x.season >= 2014].reset_index(drop=True), R) for x in (gd, hyb))
    feats = ML.feats_for(gdF)
    cur = hybF.copy()
    for stat in ML.ADOPT:
        cur[stat + "_proj_lin"] = cur[stat + "_proj"]
    for stat, groups in ML.ADOPT.items():
        cols = [f.format(s=stat) for f in feats]
        for s in LINE_SEASONS:
            tr = gdF[gdF.played.astype(bool) & (gdF.active == 1) & (gdF.season < s) & gdF["group"].isin(ML.TRAIN_GROUPS[stat])]
            mdl = ML._model().fit(tr[cols].to_numpy(float), tr[stat].clip(lower=0).to_numpy(float))
            m = (cur.season == s) & cur["group"].isin(groups)
            X = cur.loc[m, cols].copy()
            X[stat + "_proj"] = cur.loc[m, stat + "_proj_lin"]
            cur.loc[m, stat + "_proj"] = mdl.predict(X[cols].to_numpy(float))
        print("  boosted step done:", stat, flush=True)
    avg = PL.season_average(t)
    return cur.merge(avg, on=KEY, how="left", suffixes=("", "_avg")), len(feats) != len(ML.FEATS)


def snap_lines(season, kind):
    """Two-sided main lines (no-vig averaged over books per line), over-only rungs 65-95%, posted counts."""
    s = B.load(season, kind).copy()
    s["nname"] = s["player"].map(PM.norm_name)
    s["side"] = s["side"].str.lower()
    s["stat"] = s["market"].map(PM.MARKET_STAT)
    s = s[s.book.isin(["draftkings", "fanduel"])] if "book" in s.columns else s
    alt = s["market"].str.contains("alternate")
    m = s[~alt & s.side.isin(["over", "under"])]
    w = m.pivot_table(index=["game_id", "nname", "stat", "line", "book"], columns="side", values="price", aggfunc="last").reset_index().dropna(subset=["over", "under"])
    w["fair"] = O.no_vig_power(w["over"], w["under"])[0]
    main = w.groupby(["game_id", "nname", "stat", "line"], as_index=False)["fair"].mean()
    a = s[alt & (s.side == "over")].copy()
    a["imp"] = 1 / O.american_to_decimal(a["price"])
    rungs = a.groupby(["game_id", "nname", "stat", "line"], as_index=False)["imp"].mean()
    return main, rungs[(rungs.imp >= 0.65) & (rungs.imp <= 0.95)]


def posted_keys(main, stats):
    return main[main.stat.isin(stats)][["game_id", "nname"]].drop_duplicates().assign(posted=1)


def with_posted(named_tab, flag_main, stats):
    x = named_tab.merge(posted_keys(flag_main, stats), on=["game_id", "nname"], how="left")
    x["posted"] = x["posted"].fillna(0).astype(int)
    return x


def fit_offsets(named, flag, season):
    """Offset per piece and stat from the line seasons before `season` (current chain residuals)."""
    off = {}
    for piece, (ys, vs, g) in PIECES.items():
        parts = []
        for s in LINE_SEASONS:
            if s >= season:
                continue
            x = with_posted(named[s], flag[s][0], [ys, vs])
            parts.append(x[(x.posted == 1) & (x["group"] == g) & (x.active == 1)])
        h = pd.concat(parts, ignore_index=True)
        off[piece] = {st: {"offset": float((h[st] - h[st + "_proj"]).mean()), "n": int(len(h))} for st in (ys, vs)}
    return off


def apply(named_tab, flag_main, offsets, k):
    out = named_tab.copy()
    for piece, (ys, vs, g) in PIECES.items():
        x = with_posted(out, flag_main, [ys, vs])
        m = ((x.posted == 1) & (x["group"] == g)).to_numpy()
        for st in (ys, vs):
            out.loc[m, st + "_proj"] = np.clip(out.loc[m, st + "_proj"].to_numpy(float) + k * offsets[piece][st]["offset"], 0, None)
    return out


def brier_block(d):
    blk = L.brier_block(d)
    if d is not None and len(d):
        hit = (d.y > d.line).to_numpy(float)
        blk["murphy"] = murphy_pair(d.p_cur.to_numpy(float), d.p_a.to_numpy(float), hit)
        blk["murphy_books"] = murphy_pair(d.p_cur.to_numpy(float), d.ref.to_numpy(float), hit)
    return blk


def sq_block(cur_n, cand_n, flag_main, stat, ys, vs, g):
    x = with_posted(cur_n, flag_main, [ys, vs])
    j = x[(x.posted == 1) & (x["group"] == g) & (x.active == 1)][KEY + [stat, stat + "_proj"]].merge(cand_n[KEY + [stat + "_proj"]], on=KEY, suffixes=("_cur", "_a"))
    y, pc, pa = j[stat].to_numpy(float), j[stat + "_proj_cur"].to_numpy(float), j[stat + "_proj_a"].to_numpy(float)
    m, se, n = L.cl((y - pa) ** 2 - (y - pc) ** 2, j.game_id)
    return {"n": n, "diff": m, "se": se, "bias_current": float((y - pc).mean()), "bias_a": float((y - pa).mean()),
            "rmse_current": float(np.sqrt(((y - pc) ** 2).mean())), "rmse_a": float(np.sqrt(((y - pa) ** 2).mean()))}


def main():
    cur, routes_on = current_chain()
    model = P.PropModel.load()
    named = {s: L.named(cur, s) for s in LINE_SEASONS}
    flag = {s: snap_lines(s, "flag") for s in LINE_SEASONS}
    close = {s: snap_lines(s, "close") for s in LINE_SEASONS}
    offsets = {s: fit_offsets(named, flag, s) for s in TUNE}
    cand = {v: {s: apply(named[s], flag[s][0], offsets[s], k) for s in TUNE} for v, k in VERSIONS.items()}
    res = {"plan": "claude/plan-nfl-posted-player-offset-2026-12-04.md", "tuning": TUNE, "holdout": "2026 week 15 on (forward shadow, not read here)",
           "pff_route_inputs": bool(routes_on), "offsets": offsets, "pieces": {}, "accounting": {}}

    def at(ver, lines, stat, g):
        parts = [L.at_lines(lines[s], named[s], cand[ver][s], model, stat, [g], ref=ref) for s, ref in lines["_ref"]]
        parts = [p for p in parts if p is not None]
        return brier_block(pd.concat(parts, ignore_index=True) if parts else None)

    for piece, (ys, vs, g) in PIECES.items():
        r = {"versions": {}}
        for ver in VERSIONS:
            fm = {s: flag[s][0] for s in TUNE} | {"_ref": [(s, "fair") for s in TUNE]}
            cm = {s: close[s][0] for s in TUNE} | {"_ref": [(s, "fair") for s in TUNE]}
            rm = {s: flag[s][1] for s in TUNE} | {"_ref": [(s, "imp") for s in TUNE]}
            # pooled squared miss across the two tuning seasons
            def sq_pooled(st):
                rows = []
                for s in TUNE:
                    x = with_posted(named[s], flag[s][0], [ys, vs])
                    j = x[(x.posted == 1) & (x["group"] == g) & (x.active == 1)][KEY + [st, st + "_proj"]].merge(cand[ver][s][KEY + [st + "_proj"]], on=KEY, suffixes=("_cur", "_a"))
                    rows.append(j)
                j = pd.concat(rows, ignore_index=True)
                y, pc, pa = j[st].to_numpy(float), j[st + "_proj_cur"].to_numpy(float), j[st + "_proj_a"].to_numpy(float)
                m, se, n = L.cl((y - pa) ** 2 - (y - pc) ** 2, j.game_id)
                return {"n": n, "diff": m, "se": se, "bias_current": float((y - pc).mean()), "bias_a": float((y - pa).mean()),
                        "rmse_current": float(np.sqrt(((y - pc) ** 2).mean())), "rmse_a": float(np.sqrt(((y - pa) ** 2).mean())),
                        "per_season": {str(s): sq_block(named[s], cand[ver][s], flag[s][0], st, ys, vs, g) for s in TUNE}}
            t = {"1_flag_lines_yards": at(ver, fm, ys, g), "2_flag_lines_volume": at(ver, fm, vs, g),
                 "3_close_lines_yards": at(ver, cm, ys, g), "4_close_lines_volume": at(ver, cm, vs, g),
                 "5_floor_rungs_yards": at(ver, rm, ys, g), "6_sq_miss_yards": sq_pooled(ys), "7_sq_miss_volume": sq_pooled(vs)}
            # per-season Brier at the flag lines, reported
            t["by_season_flag_yards"] = {str(s): brier_block(L.at_lines(flag[s][0], named[s], cand[ver][s], model, ys, [g])) for s in TUNE}
            v = {"tuning": t, "better": {k: bool(x.get("diff", 1) is not None and x.get("diff", 1) < 0) for k, x in t.items() if k[0].isdigit()}}
            v["passes_tuning"] = bool(all(v["better"].values()))
            r["versions"][ver] = v
            print(piece, ver, {k[:1]: (round(x.get("diff", float("nan")), 5), round(x.get("se", float("nan")), 5)) for k, x in t.items() if k[0].isdigit()},
                  "->", "passes tuning" if v["passes_tuning"] else "stops", flush=True)
        ok = [x for x in ("B2", "B1") if r["versions"][x]["passes_tuning"]]
        r["to_holdout"] = ok[0] if ok else None
        res["pieces"][piece] = r

    # sample accounting: main lines posted -> matched to a named player-game -> group -> graded
    for s in TUNE:
        acc = {}
        for kind, src in (("flag", flag), ("close", close)):
            mn = src[s][0]
            for st in ("rec_yds", "receptions", "rush_yds", "carries"):
                x = mn[mn.stat == st].drop_duplicates(["game_id", "nname"])
                j = x.merge(named[s][["game_id", "nname", "group", "player_id"]], on=["game_id", "nname"], how="left")
                acc[f"{kind}_{st}"] = {"posted_player_games": int(len(x)), "matched_to_played_player": int(j.player_id.notna().sum()),
                                       "by_group": j["group"].value_counts().to_dict(), "unmatched": int(j.player_id.isna().sum()),
                                       "match_rate": round(float(j.player_id.notna().mean()), 4) if len(j) else None}
        rr = flag[s][1]
        acc["floor_rungs_rec_rush_yds"] = int(rr.stat.isin(["rec_yds", "rush_yds"]).sum())
        res["accounting"][str(s)] = acc
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
