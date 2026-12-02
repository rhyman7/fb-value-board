"""Pre-set test: college carry projections that follow last game's carry share (Dec 2, 2026)

    PFF_DATA_DIR=<pff-data clone> python experiments/cfb_carry_recency_test.py

Plan, written before any run: Project doc claude/plan-college-carry-recency-test-2026-12-02.md.
This script was committed before its first run.

Lead (Dec 2 usage look 1b): the college board's RB carries under-react to last game's carry-share swing
(+0.54 carries per 10 share points next game, holdout, 12 SE). Today every college share uses a 5-game
half-life, last season at 0.6 (cfbmodel/players.py PLAYER_HL).

Versions (college RB carries and rushing yards; every other share unchanged):
  A  car_share alone gets its own half-life, picked once on tuning from {2, 3, 4} games (carries RMSE,
     game-day, tuning); last-season weight stays 0.6; written to the output before any holdout number
  B  one more calibration column for carries and rushing yards (CAL_EXTRA): raw projection x s,
     s = (last appearance's carry share this season - decayed carry share) / max(decayed share, 0.05),
     clipped to [-1, 1]; 0 with no earlier appearance this season
Choice on tuning: of the versions better than the current board on every tuning measure (carries and
rushing yards RMSE, game-day and bet-time), the lower tuning carries RMSE, game-day. Neither: stop,
holdout not read.
One piece (rushing yards follow carries through the chain): judged whole.
Measures (15; candidate minus current, paired, SE clustered by game; lower is better):
  1-8   RMSE of RB carries and rushing yards, game-day and bet-time, tuning 2017-19 and holdout 2021-25
        (rows: RBs projected 20+ yards or 4+ carries, as experiments/cfb_boosted_props_test.py)
  9-12  Brier at DK/FD rush-yard main lines, 2024 and 2025, game-day and bet-time
  13    Brier on floor rungs (books' reading 65-95%), rushing, 2025, game-day
  14-15 2026 game-day RMSE of carries and rushing yards: not worse
Rule: kept only if better on 1-13, each holdout RMSE gain at least 1 SE, and not worse on 14-15.
Mixed or under 1 SE: a trade-off for Ryan. Prop widths are the board's saved parameters (role-change
term included). Nothing on the boards changes. Writes experiments/out/cfb_carry_recency_test.json.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

HLS = (2.0, 3.0, 4.0)
PER = {"tuning": [2017, 2018, 2019], "holdout": [2021, 2022, 2023, 2024, 2025], "2026": [2026]}
FLOOR = {"carries": 4.0, "rush_yds": 20.0}


def car_share_raw(t: pd.DataFrame, hl: float) -> pd.Series:
    """The board's car_share_raw rebuilt with half-life hl (same steps as cfbmodel.players.build)."""
    from nflmodel.players import asof
    a = t[["game_id", "player_id", "t", "season", "group", "carries", "team_car", "appeared", "played"]].copy()
    use = (a["appeared"] == 1) & a["played"].astype(bool)
    a["car_share"] = np.where(use & (a["team_car"] > 0), a["carries"] / a["team_car"].where(a["team_car"] > 0), np.nan)
    a["one"] = np.where(use, 1.0, np.nan)
    a["_i"] = np.arange(len(a))
    pl = asof(a, "player_id", ["car_share"], ["one"], hl)
    prior = pl["group"].map(a[use].groupby("group")["car_share"].mean()).fillna(0.0) * 0.5
    pl["new"] = (pl["car_share_sum"] + prior) / (pl["one_sum"] + 1.0)
    # aligned by row position (the table has a few repeated game/player keys)
    return pd.Series(pl["new"].to_numpy(), index=pl["_i"].to_numpy()).sort_index().to_numpy()


def carry_swing(t: pd.DataFrame) -> np.ndarray:
    a = t[["game_id", "player_id", "t", "season", "carries", "team_car", "appeared", "played", "car_share_sum", "one_sum"]].copy()
    a["_i"] = np.arange(len(a))
    use = (a["appeared"] == 1) & a["played"].astype(bool) & (a["team_car"] > 0)
    a["sh"] = np.where(use, a["carries"] / a["team_car"].where(a["team_car"] > 0), np.nan)
    a = a.sort_values(["player_id", "t"])
    a["last"] = a.groupby(["player_id", "season"])["sh"].transform(lambda s: s.shift().ffill())
    dec = a["car_share_sum"] / a["one_sum"].replace(0, np.nan)
    s = ((a["last"] - dec) / dec.clip(lower=0.05)).clip(-1, 1)
    s = s.where(a["last"].notna() & dec.notna(), 0.0).fillna(0.0)
    return pd.Series(s.to_numpy(), index=a["_i"].to_numpy()).sort_index().to_numpy()


def main():
    import cfb_boosted_props_test as BT
    import cfb_pff_role_test as T
    import cfb_props_real_lines as R
    import cfb_shutout_test as S
    import props_pruning_test as PT
    from cfbmodel import players as PL
    from vacated_usage_test import block, tuning_ok, verdict

    t0 = time.time()
    t, pinfo, games, frame, pg = S.base()
    if not (t.get("route_share", 0) > 0).any():
        sys.exit("no PFF data (set PFF_DATA_DIR to the rhyman7/pff-data clone)")
    # sanity: the rebuild reproduces the board's car_share_raw at the board's half-life
    chk = car_share_raw(t, PL.PLAYER_HL)
    gap = float(np.nanmax(np.abs(chk - t["car_share_raw"].to_numpy(float))))
    print("car_share_raw rebuild at the board's half-life, max abs gap:", gap, flush=True)
    assert gap < 1e-9, "rebuild does not match the board"
    res = {"plan": "claude/plan-college-carry-recency-test-2026-12-02.md", "rebuild_check_max_gap": gap, "versions": {}}
    OUT = HERE / "out" / "cfb_carry_recency_test.json"
    OUT.parent.mkdir(exist_ok=True)

    def project(table, whens=("gameday", "bettime"), extra=False):
        saved = {k: list(v) for k, v in PL.CAL_EXTRA.items()}
        if extra:
            for st in ("carries", "rush_yds"):
                PL.CAL_EXTRA[st] = saved[st] + ["carry_swing"]
        try:
            return {w: PT.cfb_project(table, w == "bettime") for w in whens}
        finally:
            PL.CAL_EXTRA.clear()
            PL.CAL_EXTRA.update(saved)

    def rm(b0, b1, pers, whens=("gameday", "bettime")):
        out = {}
        for st in ("carries", "rush_yds"):
            for w in whens:
                r = T.rmse(b0[w], b1[w], st, ["RB"], FLOOR[st], {k: v for k, v in pers.items() if not (k == "2026" and w != "gameday")})
                for per, m in r.items():
                    out[f"{st} RMSE {w} {per}"] = {"n": m["n"], "with": round(m["rmse_current"], 4), "without": round(m["rmse_new"], 4),
                                                   "diff": round(m["mse_diff"], 5), "se": round(m["se"], 5), "z": round(m["z"], 2)}
        return out

    cur = project(t)
    print("current college board", round(time.time() - t0), "s", flush=True)
    # A's half-life on tuning, game-day, carries
    grid = {}
    for hl in HLS:
        tt = t.copy()
        tt["car_share_raw"] = car_share_raw(t, hl)
        gd = project(tt, ("gameday",))
        r = T.rmse(cur["gameday"], gd["gameday"], "carries", ["RB"], FLOOR["carries"], {"tuning": PER["tuning"]})["tuning"]
        grid[hl] = round(r["rmse_new"], 5)
        print("half-life", hl, grid[hl], flush=True)
    hl = min(grid, key=grid.get)
    res["A_halflife_grid"] = {str(k): v for k, v in grid.items()}
    res["A_halflife_chosen"] = hl
    OUT.write_text(json.dumps(res, indent=1, default=float))
    ta = t.copy()
    ta["car_share_raw"] = car_share_raw(t, hl)
    tb = t.copy()
    tb["carry_swing"] = carry_swing(t)
    res["B_swing_summary"] = {"share_nonzero": round(float((tb["carry_swing"] != 0).mean()), 3),
                              "mean_abs_RB": round(float(tb.loc[tb["group"] == "RB", "carry_swing"].abs().mean()), 3)}
    proj = {"A": project(ta), "B": project(tb, extra=True)}
    ok = {}
    for v in ("A", "B"):
        tm = rm(cur, proj[v], {"tuning": PER["tuning"]})
        ok[v] = tuning_ok(tm)
        res["versions"][v] = {"tuning": tm, "better_on_every_tuning_measure": ok[v]}
        print(v, "tuning ok" if ok[v] else "tuning not ok", {k: m["diff"] for k, m in tm.items()}, flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    passing = [v for v in ("A", "B") if ok[v]]
    if not passing:
        res["chosen"] = None
        res["verdict"] = "NOT KEPT: neither version better than the current board on every tuning measure; holdout not read"
        print(res["verdict"])
        OUT.write_text(json.dumps(res, indent=1, default=float))
        return
    ch = min(passing, key=lambda v: res["versions"][v]["tuning"]["carries RMSE gameday tuning"]["without"])
    res["chosen"] = ch
    new = proj[ch]
    ms = rm(cur, new, PER)
    for season in (2024, 2025):
        for w in ("gameday", "bettime"):
            x = BT.prop_rows(cur[w], new[w], pinfo, games, "rush_yds", season)
            ms[f"main lines {season} {w}"] = block(x) if not x.empty else {"n": 0}
    R.set_season(2025)
    fr = T.floor_rungs(cur["gameday"], new["gameday"], pinfo, games, "rush_yds", "carries")
    ms["floor rungs 65-95% 2025 game-day"] = {"n": fr.get("rungs"), "diff": float(fr.get("new_minus_current", 0)), "se": float(fr.get("se", 0)),
                                              "raw": {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in fr.items()}}
    res["measures"] = ms
    res["verdict"], res["misses"] = verdict(ms)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    # reported: the look's own slice, next-game miss on last game's swing, current vs candidate
    for name, p in (("current", cur["gameday"]), ("candidate", new["gameday"])):
        x = p[(p["group"] == "RB") & (p["appeared"] == 1) & p["played"].astype(bool) & (p["carries_proj"] >= 4)
              & p["season"].isin(PER["holdout"])].copy()
        sw = tb.drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"])["carry_swing"]
        x["sw"] = sw.reindex(pd.MultiIndex.from_frame(x[["game_id", "player_id"]])).to_numpy()
        x["miss"] = x["carries"] - x["carries_proj"]
        k = x["sw"].notna() & (x["sw"] != 0)
        b = np.polyfit(x.loc[k, "sw"], x.loc[k, "miss"], 1)[0] if k.sum() > 50 else None
        res.setdefault("reported", {})[f"holdout carries miss slope on the swing term s, {name}"] = round(float(b), 4) if b is not None else None
    print(ch, res["verdict"], json.dumps({k: (m.get("diff"), m.get("se")) for k, m in ms.items()}), flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
