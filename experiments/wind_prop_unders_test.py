"""Wind and NFL passing / receiving yards props at DraftKings and FanDuel: do the books under-adjust?

    python experiments/wind_prop_unders_test.py

Rule written before running (Project doc claude/plan-wind-prop-unders-test-2026-12-01.md). Wind is
already in the board's projections, so this is a betting-rule test (like the wind totals tier), not a
model change. Nothing on the boards changes.

Games: outdoor NFL home games with a kickoff-hour wind forecast in data/cache/forecast_wind_history.csv
(game morning `wind_d0`, 2022 on; 1 day ahead `wind_d1`, 2024 on). Windy = forecast 10-19 mph (the
board's band, slate.WIND_LO/HI, not re-chosen); calm = forecast under 10 mph.
Lines: stored DK/FD main lines (data/props/history, close snapshot), player_pass_yds (piece P1, QBs)
and player_reception_yds (piece P2, WR/TE). For each player-game, the best available under: the book
with the higher line, then the better under price. Return per $1 at that price; a push returns 0; void
(dropped) if the player has no box-score row for the stat (QB: 0 pass attempts).
Seasons: tuning 2023-24, holdout 2025 (2026 close files hold no yardage lines; see sample accounting).
Measures, each piece (4): tuning windy return > 0; tuning windy minus calm > 0; holdout windy return > 0
by >= 1 SE; holdout windy minus calm > 0 by >= 1 SE. SEs clustered by game. All 4: proposed to Ryan as a
"wind under" prop tag. Tuning failing: the holdout is not read for that piece (its numbers are still
written to the json under "not_read" so nothing is hidden, but they do not decide).
Reported, not deciding: the flag (pricing) snapshot with the 1-day-ahead forecast; 10-14, 15-19 and
20+ mph; actual minus line (yards); books' no-vig under chance vs actual; DK only, FD only; the same
games on recorded wind.

Writes experiments/out/wind_prop_unders_test.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nflmodel import config as C, data, propbackfill as B, propmarket as PM, slate  # noqa: E402

OUT = HERE / "out" / "wind_prop_unders_test.json"
LO, HI = slate.WIND_LO, slate.WIND_HI
TUNE, HOLD = (2023, 2024), (2025,)
SEASONS = (2023, 2024, 2025, 2026)
PIECES = {"P1 QB passing yards": ("player_pass_yds", "pass_yds", ("QB",)),
          "P2 WR/TE receiving yards": ("player_reception_yds", "rec_yds", ("WR", "TE"))}


ALIAS = {"chigoziem okonkwo": "chig okonkwo", "joshua palmer": "josh palmer"}   # book name -> nflverse name (found in the match check)


def american_profit(price: pd.Series) -> pd.Series:
    p = price.astype(float)
    return np.where(p > 0, p / 100.0, 100.0 / -p)


def implied(price: pd.Series) -> pd.Series:
    p = price.astype(float)
    return np.where(p > 0, 100.0 / (p + 100.0), -p / (-p + 100.0))


def box_scores() -> pd.DataFrame:
    pg = pd.concat([pd.read_csv(C.CACHE / f"player_games_{s}.csv") for s in SEASONS if (C.CACHE / f"player_games_{s}.csv").exists()])
    info = pd.concat([pd.read_csv(C.CACHE / f"player_info_{s}.csv") for s in SEASONS if (C.CACHE / f"player_info_{s}.csv").exists()])
    info = info.sort_values("season").groupby("player_id").tail(1)[["player_id", "name", "position"]]
    pg = pg.merge(info, on="player_id", how="left")
    pg["nname"] = pg["name"].map(PM.norm_name)
    return pg


def main_lines(season: int, kind: str, market: str, acc: dict) -> pd.DataFrame:
    s = B.load(season, kind)
    acc["rows_in"] = int((s["market"] == market).sum()) if len(s) else 0
    if s.empty:
        return pd.DataFrame()
    s = s[(s["market"] == market) & s["book"].isin(["draftkings", "fanduel"])].copy()
    if s.empty:
        return pd.DataFrame()
    s["nname"] = s["player"].map(PM.norm_name).replace(ALIAS)
    # the last snapshot of each kind per game
    s = s[s["snapshot"] == s.groupby("game_id")["snapshot"].transform("max")]
    w = s.pivot_table(index=["game_id", "nname", "book", "line"], columns="side", values="price", aggfunc="last").reset_index()
    w = w.dropna(subset=["over", "under"])
    # one main line per book (if a book shows two, the one priced closest to even)
    w["gap"] = (implied(w["over"]) - implied(w["under"])).__abs__()
    w = w.sort_values("gap").drop_duplicates(["game_id", "nname", "book"])
    acc["player_book_lines"] = int(len(w))
    return w


def best_under(w: pd.DataFrame) -> pd.DataFrame:
    w = w.copy()
    w["u_prof"] = american_profit(w["under"])
    w["fair_under"] = implied(w["under"]) / (implied(w["over"]) + implied(w["under"]))
    w = w.sort_values(["line", "u_prof"], ascending=[False, False]).drop_duplicates(["game_id", "nname"])
    return w


def grade(x: pd.DataFrame) -> dict:
    if len(x) == 0:
        return {"n": 0}
    won = (x["y"] < x["line"]).astype(float)
    push = x["y"] == x["line"]
    ret = np.where(push, 0.0, np.where(won == 1, x["u_prof"], -1.0))
    r = pd.Series(ret, index=x.index)
    n = len(x)
    cl = (r - r.mean()).groupby(x["game_id"].to_numpy()).sum()
    se = float(np.sqrt((cl ** 2).sum() * len(cl) / (len(cl) - 1)) / n) if len(cl) > 1 else None
    return {"n": int(n), "w": int((won == 1).sum()), "l": int(((won == 0) & ~push).sum()), "push": int(push.sum()),
            "return": round(float(r.mean()), 4), "se": None if se is None else round(se, 4),
            "actual_minus_line": round(float((x["y"] - x["line"]).mean()), 2),
            "books_fair_under": round(float(x["fair_under"].mean()), 4), "under_rate": round(float(won[~push].mean()), 4) if (~push).any() else None}


def diff(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Windy minus calm return, SE from both, each clustered by game (games are disjoint)."""
    ga, gb = grade(a), grade(b)
    if not ga.get("n") or not gb.get("n"):
        return {"diff": None}
    return {"diff": round(ga["return"] - gb["return"], 4), "se": round(float(np.hypot(ga["se"], gb["se"])), 4)}


def build(kind: str, lead: str, acct: list) -> pd.DataFrame:
    fc = pd.read_csv(C.CACHE / "forecast_wind_history.csv")[["game_id", "wind_d0", "wind_d1"]]
    games = data.load_games(refresh=False)[["game_id", "season", "home_team", "away_team", "roof", "wind"]]
    pg = box_scores()
    out = []
    for piece, (market, stat, pos) in PIECES.items():
        for season in SEASONS:
            acc = {"piece": piece, "season": season, "snapshot": kind}
            w = main_lines(season, kind, market, acc)
            if w.empty:
                acc.update({"player_book_lines": 0, "player_games": 0, "outdoor_with_forecast": 0, "matched_box": 0, "graded": 0})
                acct.append(acc)
                continue
            b = best_under(w)
            acc["player_games"] = int(len(b))
            b = b.merge(games, on="game_id", how="left")
            acc["no_game_in_schedule"] = int(b["season"].isna().sum())
            b = b.merge(fc, on="game_id", how="left")
            out_door = b["roof"].isin(["outdoors", "open"]) & b[lead].notna()
            acc["indoor_or_closed"] = int((~b["roof"].isin(["outdoors", "open"])).sum())
            acc["outdoor_no_forecast"] = int((b["roof"].isin(["outdoors", "open"]) & b[lead].isna()).sum())
            b = b[out_door]
            acc["outdoor_with_forecast"] = int(len(b))
            box = pg[pg["game_id"].isin(b["game_id"])][["game_id", "nname", "position", stat, "pass_att"]]
            acc["duplicate_name_in_game_dropped"] = int(box.duplicated(["game_id", "nname"], keep=False).sum())
            box = box[~box.duplicated(["game_id", "nname"], keep=False)]
            m = b.merge(box, on=["game_id", "nname"], how="left")
            acc["no_box_score_match"] = int(m["position"].isna().sum())
            acc["other_position_by_design"] = int((m["position"].notna() & ~m["position"].isin(pos)).sum())
            m = m[m["position"].isin(pos) & m[stat].notna()]
            if stat == "pass_yds":
                acc["void_no_pass_attempt"] = int((m["pass_att"] <= 0).sum())
                m = m[m["pass_att"] > 0]
            acc["graded"] = int(len(m))
            acc["matched_share_of_outdoor_eligible"] = round(len(m) / max(acc["outdoor_with_forecast"] - acc["other_position_by_design"], 1), 3)
            acct.append(acc)
            m = m.rename(columns={stat: "y"})
            m["piece"], m["mph"] = piece, m[lead]
            out.append(m)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def bands(x: pd.DataFrame, col: str = "mph") -> dict:
    v = x[col]
    return {"windy 10-19": x[(v >= LO) & (v < HI)], "calm <10": x[v < LO], "10-14": x[(v >= LO) & (v < 15)],
            "15-19": x[(v >= 15) & (v < HI)], "20+": x[v >= HI]}


def judge(x: pd.DataFrame) -> dict:
    rep = {}
    for piece in PIECES:
        p = x[x["piece"] == piece]
        t, h = p[p["season"].isin(TUNE)], p[p["season"].isin(HOLD)]
        bt, bh = bands(t), bands(h)
        m1 = grade(bt["windy 10-19"])
        m2 = diff(bt["windy 10-19"], bt["calm <10"])
        m3 = grade(bh["windy 10-19"])
        m4 = diff(bh["windy 10-19"], bh["calm <10"])
        tune_ok = bool(m1.get("n") and m1["return"] > 0 and m2["diff"] is not None and m2["diff"] > 0)
        r = {"tuning": {"1 windy return": m1, "2 windy minus calm": m2, "calm": grade(bt["calm <10"]),
                        "passes_tuning": tune_ok}}
        hold = {"3 windy return": m3, "4 windy minus calm": m4, "calm": grade(bh["calm <10"])}
        if tune_ok:
            ok3 = bool(m3.get("n") and m3["return"] > 0 and m3["return"] >= m3["se"])
            ok4 = bool(m4["diff"] is not None and m4["diff"] > 0 and m4["diff"] >= m4["se"])
            r["holdout"] = hold
            r["passes"] = ok3 and ok4
            r["measures_passed"] = 2 + int(ok3) + int(ok4)
        else:
            r["holdout_not_read"] = hold
            r["passes"] = False
            r["measures_passed"] = int(bool(m1.get("n") and m1["return"] > 0)) + int(bool(m2["diff"] is not None and m2["diff"] > 0))
        r["reported"] = {"all seasons by band": {k: grade(v) for k, v in bands(p).items()},
                         "by season windy": {int(s): grade(g) for s, g in bands(p)["windy 10-19"].groupby("season")}}
        rec = p[p["wind"].notna()]
        r["reported"]["same games, recorded wind"] = {k: grade(v) for k, v in bands(rec, "wind").items() if k in ("windy 10-19", "calm <10")}
        rep[piece] = r
    return rep


def by_book(kind: str, lead: str) -> dict:
    """Each book on its own line (no best-of), windy vs calm, all seasons."""
    fc = pd.read_csv(C.CACHE / "forecast_wind_history.csv")[["game_id", "wind_d0", "wind_d1"]]
    games = data.load_games(refresh=False)[["game_id", "season", "roof"]]
    pg = box_scores()
    rep = {}
    for piece, (market, stat, pos) in PIECES.items():
        parts = []
        for season in SEASONS:
            w = main_lines(season, kind, market, {})
            if not w.empty:
                parts.append(w)
        if not parts:
            continue
        w = pd.concat(parts, ignore_index=True)
        w["u_prof"] = american_profit(w["under"])
        w["fair_under"] = implied(w["under"]) / (implied(w["over"]) + implied(w["under"]))
        w = w.merge(games, on="game_id").merge(fc, on="game_id", how="left")
        w = w[w["roof"].isin(["outdoors", "open"]) & w[lead].notna()]
        box = pg[pg["position"].isin(pos)][["game_id", "nname", stat, "pass_att"]]
        box = box[~box.duplicated(["game_id", "nname"], keep=False)]
        w = w.merge(box, on=["game_id", "nname"], how="inner").rename(columns={stat: "y"})
        if stat == "pass_yds":
            w = w[w["pass_att"] > 0]
        w["mph"] = w[lead]
        rep[piece] = {bk: {k: grade(v) for k, v in bands(g).items() if k in ("windy 10-19", "calm <10")} for bk, g in w.groupby("book")}
    return rep


def main() -> None:
    acct: list = []
    close = build("close", "wind_d0", acct)
    rep = {"rule": "plan claude/plan-wind-prop-unders-test-2026-12-01.md", "band": [LO, HI], "tuning": TUNE, "holdout": HOLD,
           "primary (close snapshot, game-morning forecast)": judge(close)}
    acct_flag: list = []
    flag = build("flag", "wind_d1", acct_flag)
    flag = flag[flag["season"] >= 2024] if len(flag) else flag
    rep["reported: flag snapshot, 1-day-ahead forecast, 2024 on"] = {
        piece: {k: grade(v) for k, v in bands(flag[flag["piece"] == piece]).items()} for piece in PIECES} if len(flag) else {}
    rep["reported: by book, close"] = by_book("close", "wind_d0")
    rep["sample accounting (close)"] = acct
    rep["sample accounting (flag)"] = acct_flag
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
