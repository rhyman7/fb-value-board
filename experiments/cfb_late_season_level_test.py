"""Pre-set test (Dec 5, 2026, fix E6): a late-season level factor for college player projections.

    PFF_DATA_DIR=<pff-data clone> python experiments/cfb_late_season_level_test.py

Plan, written before any run: Project doc claude/plan-cfb-late-season-level-2026-12-05.md.

Rule (fixed before the run): versions are chosen on the tuning seasons alone (walk-forward 2021-25,
2023-25 lines, and 2018-19 for measure 7). A version goes on only if better than the current chain on
every tuning measure of a piece. The holdout is forward (a waiting shadow column from the 2026
postseason; 2027 weeks 8+ where a piece has under 100 units) and is NOT read here. Kept only if
better on every measure on both, each holdout gain at least 1 standard error. Pieces judged on their
own. Standard errors paired and clustered by game.

  current  the chain (cfbmodel.players.walk_forward, tests' fit), bet-time and game-day tables
  A        weeks 8+ (postseason included): projection x (1 + k), k per piece and stat =
           sum(result - projection) / sum(projection) over the piece's rows in weeks 8+ of the
           earlier seasons (2017 .. s-1, 2020 left out), bet-time chain
  B        projection x (1 + k/2)                                        (tie-break if both pass: B)

Pieces: QB passing yards; WR, TE, RB receiving (yards, receptions); RB rushing (yards, carries).
Measures per piece (weeks 8+): 1 squared miss yards bet-time 2021-25; 2 volume (not passing);
3 yards game-day; 4 Brier at DK/FD main yardage lines 2023-25, bet-time; 5 the same game-day;
6 Brier at floor rungs (over-only alternates read 65-95%), bet-time; 7 squared miss yards bet-time
2018-19. Writes scores only, never PFF rows.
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

from nflmodel import odds as O, propmarket as PM, props as P  # noqa: E402
from nflmodel.scoring import murphy_pair  # noqa: E402
import cfb_bettime_widths_test as W  # noqa: E402
import cfb_props_real_lines as R  # noqa: E402
import cfb_shutout_test as X  # noqa: E402

OUT = HERE / "out" / "cfb_late_season_level_test.json"
KEY = ["game_id", "player_id"]
LATE = 8
FIT_FROM = 2017
SKIP = {2020}
TUNE, OLD, LINES = [2021, 2022, 2023, 2024, 2025], [2018, 2019], [2023, 2024, 2025]
PIECES = {"QB passing": ("pass_yds", None, "QB"), "WR receiving": ("rec_yds", "receptions", "WR"),
          "TE receiving": ("rec_yds", "receptions", "TE"), "RB receiving": ("rec_yds", "receptions", "RB"),
          "RB rushing": ("rush_yds", "carries", "RB")}
VERSIONS = {"A": 1.0, "B": 0.5}
MARKET = {"pass_yds": "player_pass_yds", "rec_yds": "player_reception_yds", "rush_yds": "player_rush_yds"}


def piece_rows(c: pd.DataFrame, piece: str) -> pd.Series:
    """Expected players with a box-score line, chosen on the current projection only."""
    ys, vs, g = PIECES[piece]
    m = (c["group"] == g) & (c["active"] == 1) & (c["appeared"] == 1) & c["played"].astype(bool)
    if piece == "QB passing":
        return m & (c["att_share"] == 1)
    if ys == "rec_yds":
        return m & ((c["rec_yds_proj"] >= 15) | (c["receptions_proj"] >= 1.5))
    return m & ((c["rush_yds_proj"] >= 20) | (c["carries_proj"] >= 4))


def fit_k(bt: pd.DataFrame, season: int) -> dict:
    h = bt[(bt.season >= FIT_FROM) & (bt.season < season) & ~bt.season.isin(SKIP) & (bt.week >= LATE)]
    out = {}
    for piece, (ys, vs, g) in PIECES.items():
        x = h[piece_rows(h, piece)]
        out[piece] = {st: {"k": float((x[st] - x[st + "_proj"]).sum() / x[st + "_proj"].sum()), "n": int(len(x))}
                      for st in (ys, vs) if st}
    return out


def apply(c: pd.DataFrame, ks: dict, scale: float) -> pd.DataFrame:
    """Candidate projections: every piece's factor on weeks 8+ of each season (ks[season][piece])."""
    out = c.copy()
    for s, kp in ks.items():
        for piece, (ys, vs, g) in PIECES.items():
            m = ((out.season == s) & (out.week >= LATE) & (out["group"] == g)).to_numpy()
            for st in (ys, vs):
                if st:
                    out.loc[m, st + "_proj"] = out.loc[m, st + "_proj"].to_numpy(float) * (1 + scale * kp[piece][st]["k"])
    return out


def sq(cur, cand, piece, st, seasons):
    m = piece_rows(cur, piece) & cur.season.isin(seasons) & (cur.week >= LATE)
    x = cur[m]
    y, pc = x[st].to_numpy(float), x[st + "_proj"].to_numpy(float)
    pa = cand.loc[x.index, st + "_proj"].to_numpy(float)
    d, se = W.cl((y - pa) ** 2 - (y - pc) ** 2, x.game_id.to_numpy())
    return {"n": int(len(x)), "games": int(x.game_id.nunique()), "diff": d, "se": se,
            "bias_current": float((y - pc).mean()), "bias_cand": float((y - pa).mean()),
            "rmse_current": float(np.sqrt(((y - pc) ** 2).mean())), "rmse_cand": float(np.sqrt(((y - pa) ** 2).mean()))}


def lines(season, games):
    """Main two-sided lines (no-vig averaged over DK/FD) and over-only alternates read 65-95%, with counts."""
    R.set_season(season)
    s = R.snapshots()
    n_events = int(s.event_id.nunique())
    s = s.merge(R.match_events(s, games), left_on="event_id", right_index=True, how="inner")
    s = s[s.book.isin(["draftkings", "fanduel"])]
    s["nname"] = s["player"].map(PM.norm_name)
    alt = s["market"].str.endswith("_alternate")
    s["stat"] = s["market"].str.replace("_alternate", "", regex=False).map(PM.MARKET_STAT)
    m = s[~alt & s.side.isin(["over", "under"])]
    w = m.pivot_table(index=["game_id", "nname", "stat", "line", "book"], columns="side", values="price", aggfunc="last").reset_index().dropna(subset=["over", "under"])
    w["fair"] = O.no_vig_power(w["over"], w["under"])[0]
    main = w.groupby(["game_id", "nname", "stat", "line"], as_index=False)["fair"].mean()
    a = s[alt & (s.side == "over")].copy()
    a["imp"] = 1 / O.american_to_decimal(a["price"])
    rr = a.groupby(["game_id", "nname", "stat", "line"], as_index=False)["imp"].mean()
    acc = {"events": n_events, "events_matched": int(s.event_id.nunique()), "main_lines": int(len(main)), "rungs_all": int(len(rr))}
    return main, rr[(rr.imp >= 0.65) & (rr.imp <= 0.95)].rename(columns={"imp": "ref"}), acc


def at_lines(tab, cand, pinfo, ln, season, model, piece, ref_col):
    """Brier of current vs candidate at the given lines (rows: eligible on the current projection, weeks 8+)."""
    ys, vs, g = PIECES[piece]
    R.set_season(season)
    fr = R.player_frame(tab[(tab["active"] == 1) & (tab["appeared"] == 1)], pinfo)
    x = ln[ln.stat == ys].merge(fr[fr["group"] == g], on=["game_id", "nname"], how="inner")
    x = x[P.eligible(x, ys, g) & (x.week >= LATE)].reset_index(drop=True)
    if x.empty:
        return None
    y = P.actual(x, ys)
    line = x["line"].to_numpy(float)
    keep = y != line
    x, y, line = x[keep].reset_index(drop=True), y[keep], line[keep]
    xc = x.copy()
    cols = [c for c in (ys + "_proj", (vs + "_proj") if vs else None) if c]
    cc = cand.set_index(KEY)
    for c in cols:
        xc[c] = cc.loc[list(zip(x.game_id, x.player_id)), c].to_numpy(float)
    for d in (x, xc):
        d["tgt_share"] = d.get("rec_share", 0.0)
    hit = (y > line).astype(float)
    return pd.DataFrame({"game_id": x.game_id, "p_cur": W.dec(model, x, ys, g, line), "p_a": W.dec(model, xc, ys, g, line),
                         "ref": x[ref_col].to_numpy(float), "hit": hit, "season": season})


def brier_block(d, nudge=False):
    if d is None or not len(d):
        return {"n": 0, "diff": None, "se": None}
    h = d.hit.to_numpy()
    pc, pa, rf = d.p_cur.to_numpy(), d.p_a.to_numpy(), d.ref.to_numpy()
    diff, se = W.cl((pa - h) ** 2 - (pc - h) ** 2, d.game_id.to_numpy())
    out = {"n": int(len(d)), "games": int(d.game_id.nunique()), "diff": diff, "se": se,
           "brier_current": float(((pc - h) ** 2).mean()), "brier_cand": float(((pa - h) ** 2).mean()), "brier_books": float(((rf - h) ** 2).mean()),
           "over_rate": float(h.mean()), "says_current": float(pc.mean()), "says_cand": float(pa.mean()), "books_say": float(rf.mean()),
           "murphy": murphy_pair(pc, pa, h)}
    if nudge:      # the board's main-line price: books' no-vig moved 20% toward the model, cap 3 pts (reported only)
        nc, na = rf + np.clip(0.2 * (pc - rf), -0.03, 0.03), rf + np.clip(0.2 * (pa - rf), -0.03, 0.03)
        out["nudged_price_move_mean_abs"] = float(np.abs(na - nc).mean())
        out["nudged_brier_diff"] = W.cl((na - h) ** 2 - (nc - h) ** 2, d.game_id.to_numpy())
    return out


def main():
    t, pinfo, games = X.G.table()
    bt, gd = X.walk("cur", t, True), X.walk("cur", t, False)
    ks = {s: fit_k(bt, s) for s in TUNE + OLD}
    cand = {v: (apply(bt, ks, sc), apply(gd, ks, sc)) for v, sc in VERSIONS.items()}
    model = P.PropModel.load(X.PARAMS)
    ln = {s: lines(s, games) for s in LINES}
    res = {"plan": "claude/plan-cfb-late-season-level-2026-12-05.md", "tuning": TUNE, "old_era": OLD, "line_seasons": LINES,
           "holdout": "forward shadow (2026 postseason; 2027 weeks 8+ where under 100 units); not read here",
           "k": {str(s): v for s, v in ks.items()}, "pieces": {}, "accounting": {}}
    for piece, (ys, vs, g) in PIECES.items():
        r = {"versions": {}}
        for v in VERSIONS:
            cb, cg = cand[v]
            t_ = {"1_sq_yards_bettime": sq(bt, cb, piece, ys, TUNE)}
            if vs:
                t_["2_sq_volume_bettime"] = sq(bt, cb, piece, vs, TUNE)
            t_["3_sq_yards_gameday"] = sq(gd, cg, piece, ys, TUNE)
            mb = [at_lines(bt, cb, pinfo, ln[s][0], s, model, piece, "fair") for s in LINES]
            mg = [at_lines(gd, cg, pinfo, ln[s][0], s, model, piece, "fair") for s in LINES]
            rb = [at_lines(bt, cb, pinfo, ln[s][1], s, model, piece, "ref") for s in LINES]
            cat = lambda xs: pd.concat([x for x in xs if x is not None], ignore_index=True) if any(x is not None for x in xs) else None
            t_["4_main_lines_bettime"] = brier_block(cat(mb), nudge=True)
            t_["5_main_lines_gameday"] = brier_block(cat(mg), nudge=True)
            t_["6_floor_rungs_bettime"] = brier_block(cat(rb))
            t_["7_sq_yards_bettime_2018_19"] = sq(bt, cb, piece, ys, OLD)
            t_["by_season_main_bettime"] = {str(s): brier_block(x) for s, x in zip(LINES, mb)}
            t_["by_season_sq_yards_bettime"] = {str(s): sq(bt, cb, piece, ys, [s]) for s in TUNE}
            better = {k: bool(x.get("diff") is not None and x["diff"] < 0) for k, x in t_.items() if k[0].isdigit()}
            r["versions"][v] = {"tuning": t_, "better": better, "passes_tuning": bool(all(better.values()))}
            print(piece, v, {k[:1]: (round(x["diff"], 5) if x.get("diff") is not None else None, round(x["se"], 5) if x.get("se") is not None else None)
                             for k, x in t_.items() if k[0].isdigit()}, "->", "passes tuning" if all(better.values()) else "stops", flush=True)
        ok = [x for x in ("B", "A") if r["versions"][x]["passes_tuning"]]
        r["to_holdout"] = ok[0] if ok else None
        res["pieces"][piece] = r
    # sample accounting: events -> matched -> two-sided main lines -> name matched to an expected player with a box line
    for s in LINES:
        main_, rungs, acc = ln[s]
        R.set_season(s)
        fr = R.player_frame(bt[(bt["active"] == 1) & (bt["appeared"] == 1)], pinfo)
        frall = R.player_frame(bt, pinfo)
        for st in MARKET:
            x = main_[main_.stat == st].drop_duplicates(["game_id", "nname"])
            j = x.merge(fr[["game_id", "nname", "group", "week"]], on=["game_id", "nname"], how="left")
            ja = x.merge(frall[["game_id", "nname"]], on=["game_id", "nname"], how="left", indicator=True)
            acc[f"main_{st}"] = {"posted_player_games": int(len(x)), "matched_expected_with_box_line": int(j["group"].notna().sum()),
                                 "matched_any_player_game": int((ja["_merge"] == "both").sum()),
                                 "match_rate_any": round(float((ja["_merge"] == "both").mean()), 4) if len(x) else None,
                                 "weeks_8_plus": int((j.week >= LATE).sum()), "by_group": j["group"].value_counts().to_dict()}
            y = rungs[rungs.stat == st]
            jr = y.merge(fr[["game_id", "nname", "week"]].drop_duplicates(["game_id", "nname"]), on=["game_id", "nname"], how="left")
            acc[f"floor_rungs_{st}"] = {"rungs_65_95": int(len(y)), "matched": int(jr.week.notna().sum()), "weeks_8_plus": int((jr.week >= LATE).sum())}
        res["accounting"][str(s)] = acc
    res["accounting"]["rows"] = {str(s): {p: int((piece_rows(x, p) & (x.week >= LATE)).sum()) for p in PIECES}
                                 for s, x in bt[bt.season.isin(TUNE + OLD)].groupby("season")}
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
