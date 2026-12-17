"""Pre-set test P3: NFL pass attempts trained with spikes included (Dec 17, 2026).

    PFF_DATA_DIR=<pff-data clone> PROP_LADDER=<prop-ladder clone> python experiments/p3_pass_att_spikes.py

Rule written before running (Project doc claude/plan-nfl-pass-att-spikes-p3-2026-12-17.md; plan P3 in
claude/model-improvement-review-2026-12-10.md, from fix G7).

Versions: current = the board (players_data leaves spikes out of pass_att); S = each passer's spikes added
back to pass_att in the player-game table, 2012-26 (players_data.settle_extra on nflverse play-by-play).
Nothing else changes: the game-model frame is built once from the board's table and shared, so only the
player projections differ. One piece.
Rows: QBs with 10+ projected attempts (the board's projection) who played; the same rows for both.
Both versions are graded on official attempts (box-score pass_att + spikes; fix G7).
Measures, S minus current, paired, SE clustered by game; tuning 2019-23 (lines: 2023), holdout 2024-25:
  1-2 pass-attempt MAE, game-day and bet-time; 3-4 pass-attempt |bias|, game-day and bet-time (better =
  closer to zero); 5 Brier at DK/FD pass-attempt main lines (prop-ladder data/history NFL_<season>, about 60
  min before kickoff), game-day projections; props check: 6 passing-yards Brier, 7 completions Brier (same
  lines), 8 passing-yards MAE, 9 completions MAE (game-day).
Rule: S must be better on all 9 tuning measures, else the holdout is not read. Kept only if better on all 18,
the holdout MAE at game-day (measure 1) by at least 1 paired SE. Anything else is a trade-off, which waits.
Writes experiments/out/p3_pass_att_spikes.json (scores only, never PFF rows).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import passing_history_test as H  # noqa: E402
from nflmodel import config as C  # noqa: E402

OUT = HERE / "out" / "p3_pass_att_spikes.json"
TMP = Path("/tmp")
KEY = ["game_id", "player_id"]
PL_DIR = Path(os.environ.get("PROP_LADDER", "/home/claude/rhyman7/prop-ladder"))
MARKETS = {"player_pass_attempts": "pass_att", "player_pass_yds": "pass_yds", "player_pass_completions": "completions"}
acct: dict = {}


def spikes() -> pd.DataFrame:
    """Spikes per (game_id, player_id), 2012-26, from nflverse play-by-play (two-point tries removed, as _reduce does)."""
    c = TMP / "p3_spikes.csv"
    if c.exists():
        return pd.read_csv(c, dtype={"player_id": str})
    from nflmodel import players_data as PD
    parts = []
    for s in range(PD.FIRST, 2027):
        f = TMP / f"p3_pbp_{s}.parquet"
        if not f.exists():
            urllib.request.urlretrieve(C.PBP_URL.format(season=s), f)
        p = pd.read_parquet(f, columns=[c for c in PD.COLS])
        p = p[(p["two_point_attempt"].fillna(0) == 0) & p["posteam"].notna()]
        x = PD.settle_extra(p)
        parts.append(x[x["spikes"] > 0][["game_id", "player_id", "spikes"]])
        f.unlink()
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(c, index=False)
    return out


def tables(tag: str, sp: pd.DataFrame | None) -> dict:
    """The board's player pipeline (as passing_history_test.nfl_tables), with pass_att + spikes in version S.
    The game-model frame is built from the board's player table in both versions."""
    c = TMP / f"p3_tables_{tag}.pkl"
    if c.exists():
        return pickle.load(open(c, "rb"))
    from nflmodel import data, extra, game_roles, injuries, model, pff_qb, players as PL, players_data, players_ml as ML, rolechange, roles, weather
    from nflmodel.features_ext import PRODUCTION_METRICS, ExtRatingEngine
    games, tg, qb, _ = data.load_all(refresh=False, verbose=False, with_stats=True)
    te, qe = extra.load_extra(refresh_current=False, verbose=False)
    games = weather.fill_wind(games, verbose=False)
    inj = injuries.load_injuries(games, refresh_current=False, verbose=False)
    prior = pff_qb.load(qb, sorted(games.season.unique()))
    print("quarterback prior:", "PFF grades" if prior is not None else "flat (NOT the production model)", flush=True)
    engine = ExtRatingEngine(tg, qb, te, qe, extra_metrics=PRODUCTION_METRICS, games=games, qb_prior_model=prior)
    base = model.build_frame(games, engine, injuries=inj)
    pg, pinfo = players_data.load_player_games(refresh_current=False, verbose=False)
    avail = PL.load_availability(refresh_current=False, verbose=False)
    rush = injuries.load_pass_rush(games, refresh_current=False, verbose=False)
    R = roles.load_all(games, refresh_current=False, verbose=False)
    f0, _ = model.walk_forward(base)
    rows = PL.player_rows(PL.team_games(f0, pg), pg, avail, pinfo)
    frame, _ = model.walk_forward(game_roles.attach(base, game_roles.team_features(rows, R, avail)))
    use = pg
    if sp is not None:
        pg2 = pg.copy()
        pg2["player_id"] = pg2["player_id"].astype(str)
        m = pg2.merge(sp, on=KEY, how="left")
        hit = m["spikes"].notna()
        acct["spikes_total"] = int(sp["spikes"].sum())
        acct["spikes_matched_to_a_player_game_row"] = int(m.loc[hit, "spikes"].sum())
        acct["spike_rows_with_no_player_game_row (no row added)"] = int(len(sp) - hit.sum())
        m["pass_att"] = m["pass_att"].fillna(0) + m["spikes"].fillna(0)
        use = m.drop(columns="spikes")
        use["player_id"] = use["player_id"].astype(pg["player_id"].dtype)
    out = {"games": games[["game_id", "season", "gameday", "home_team", "away_team"]].copy()}
    for when, pre in (("gameday", False), ("bettime", True)):
        t = PL.build(frame, use, pinfo, avail, inj, rush, games=games, overrides=None, pregame=pre)
        pall = PL.walk_forward(t, first_test=C.FIRST_TEST_SEASON)
        p = ML.questionable(ML.walk_forward(ML.add_features(pall, R), first=C.FIRST_TEST_SEASON), first=C.FIRST_TEST_SEASON, snaps=R.get("snaps"))
        rc = rolechange.add(t, "targets").drop_duplicates(KEY)
        p = p.merge(rc[KEY + list(rolechange.COLS)], on=KEY, how="left").fillna({k: 0.0 for k in rolechange.COLS})
        out[when] = p.reset_index(drop=True)
        print(tag, when, len(p), flush=True)
    pickle.dump(out, open(c, "wb"))
    return out


def snaps(season: int, games: pd.DataFrame) -> pd.DataFrame:
    """Prop-ladder's NFL history as long DK/FD rows with the nflverse game_id."""
    from nflmodel import config as NC
    x = pd.read_csv(PL_DIR / "data" / "history" / f"NFL_{season}.csv.gz", low_memory=False)
    x = x[x["market"].isin(MARKETS)]
    abbr = {v: k for k, v in NC.TEAM_NAMES.items()}
    x["day"] = pd.to_datetime(x["commence"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    g = games[games["season"] == season].copy()
    g["day"] = pd.to_datetime(g["gameday"]).dt.strftime("%Y-%m-%d")
    key = {(r.day, r.home_team, r.away_team): r.game_id for r in g.itertuples()}
    x["game_id"] = [key.get((d, abbr.get(h), abbr.get(a))) for d, h, a in zip(x["day"], x["home"], x["away"])]
    rows = []
    for bk in ("draftkings", "fanduel"):
        y = x[x[bk + "_o"].notna() & x[bk + "_u"].notna()]
        for side in ("Over", "Under"):
            rows.append(pd.DataFrame({"game_id": y["game_id"], "player": y["player"], "market": y["market"], "line": y["line"].astype(float),
                                      "book": bk, "side": side, "price": y[bk + ("_o" if side == "Over" else "_u")].astype(float)}))
    s = pd.concat(rows, ignore_index=True)
    a = acct.setdefault("lines", {}).setdefault(int(season), {})
    a["two_sided_dkfd_quotes_in"] = int(len(s) // 2)
    a["no_game_match"] = int(s["game_id"].isna().sum() // 2)
    return s[s["game_id"].notna()]


def lines(T0: dict, T1: dict, official: pd.DataFrame, seasons) -> dict:
    import props_real_lines as RL
    from nflmodel import props as P
    from props_calibration import FAMILY
    saved = P.PropModel.load()
    got = {0: [], 1: []}
    for season in seasons:
        sn = snaps(season, T0["games"])
        for k, T in ((0, T0), (1, T1)):
            t = T["gameday"]
            mdl = P.PropModel(FAMILY).fit(t[(t.season < season) & (t.season >= 2013)])
            if saved is not None:
                mdl.iso = saved.iso
            x = RL.priced(t, mdl, sn, season)
            got[k].append(x[x["market"].isin(MARKETS)].assign(season=season))
    key = ["game_id", "nname", "market", "line", "book"]
    b0 = pd.concat(got[0], ignore_index=True)
    x = pd.concat(got[1], ignore_index=True).merge(b0[key + ["our_over", "our_under", "player_id"]].rename(columns={"our_over": "b_over", "our_under": "b_under", "player_id": "pid0"}), on=key, how="inner")
    off = official.set_index(KEY)["official"]
    att = x["market"] == "player_pass_attempts"
    x.loc[att, "y"] = [off.get((g, p), np.nan) for g, p in zip(x.loc[att, "game_id"], x.loc[att, "pid0"].astype(str))]
    x = x[x["y"].notna()]
    for s in seasons:
        a = acct["lines"][int(s)]
        for mk in MARKETS:
            m = x[(x["season"] == s) & (x["market"] == mk)]
            a[mk] = {"priced_both_versions": int(len(m)), "pushes_dropped": int((m["y"] == m["line"]).sum())}
    x = x[x["y"] != x["line"]]
    res = {}
    for mk in MARKETS:
        for lab, ss in (("tuning", [s for s in seasons if s <= 2023]), ("holdout", [s for s in seasons if s >= 2024])):
            m = x[(x["market"] == mk) & x["season"].isin(ss)]
            hit = (m["y"] > m["line"]).astype(float)
            res[f"{mk}|{lab}"] = H.brier_out(m["b_over"] / (m["b_over"] + m["b_under"]), m["our_over"] / (m["our_over"] + m["our_under"]),
                                              m["fair_over"], hit, m["game_id"].to_numpy())
    return res


def mae_bias(y, a, b, game) -> dict:
    y, a, b, game = map(np.asarray, (y, a, b, game))
    md, mse = H.paired(np.abs(b - y), np.abs(a - y), game)
    ea, eb = (y - a), (y - b)
    _, bias_se = H.paired(eb, ea, game)
    return {"n": int(len(y)), "games": int(len(set(game.tolist()))),
            "mae_board": round(float(np.abs(a - y).mean()), 4), "mae_new": round(float(np.abs(b - y).mean()), 4),
            "mae_diff": round(md, 4), "mae_se": round(mse, 4), "mae_z": round(md / mse, 2) if mse else 0.0,
            "bias_board": round(float(ea.mean()), 4), "bias_new": round(float(eb.mean()), 4),
            "abs_bias_diff": round(abs(float(eb.mean())) - abs(float(ea.mean())), 4), "bias_change_se": round(bias_se, 4)}


def main():
    sp = spikes()
    T0 = tables("current", None)
    T1 = tables("spikes", sp)
    res = {"plan": "claude/plan-nfl-pass-att-spikes-p3-2026-12-17.md", "accounting": acct, "measures": {}}
    off_all = []
    F = {}
    for when in ("gameday", "bettime"):
        a, b = T0[when], T1[when]
        m = (a["played"].astype(bool) & (a["active"] == 1) & (a["group"] == "QB") & (a["pass_att_proj"] >= 10) & a["pass_att"].notna())
        a = a[m].copy()
        a["player_id"] = a["player_id"].astype(str)
        bb = b.assign(player_id=b["player_id"].astype(str))[KEY + ["pass_att_proj", "pass_yds_proj", "completions_proj"]]
        x = a.merge(bb, on=KEY, how="inner", suffixes=("", "_s"))
        x = x.merge(sp.assign(player_id=sp["player_id"].astype(str)), on=KEY, how="left").fillna({"spikes": 0})
        x["official"] = x["pass_att"] + x["spikes"]
        F[when] = x
        acct[f"rows_{when}"] = {"board_qb_rows_10plus_played": int(m.sum()), "paired_with_S": int(len(x)),
                                "rows_with_a_spike": int((x["spikes"] > 0).sum())}
        off_all.append(x[KEY + ["official"]])
    official = pd.concat(off_all).drop_duplicates(KEY)
    M = res["measures"]
    for lab, lo, hi in (("tuning", 2019, 2023), ("holdout", 2024, 2025)):
        for when in ("gameday", "bettime"):
            x = F[when][F[when]["season"].between(lo, hi)]
            M[f"pass_att|{when}|{lab}"] = mae_bias(x["official"], x["pass_att_proj"], x["pass_att_proj_s"], x["game_id"])
        x = F["gameday"][F["gameday"]["season"].between(lo, hi)]
        for st in ("pass_yds", "completions"):
            M[f"{st}_mae|gameday|{lab}"] = mae_bias(x[st], x[st + "_proj"], x[st + "_proj_s"], x["game_id"])
    L = lines(T0, T1, official, (2023, 2024, 2025))
    res["lines"] = L

    def judged(lab):
        out = {
            "1 pass_att MAE game-day": M[f"pass_att|gameday|{lab}"]["mae_diff"] < 0,
            "2 pass_att MAE bet-time": M[f"pass_att|bettime|{lab}"]["mae_diff"] < 0,
            "3 pass_att |bias| game-day": M[f"pass_att|gameday|{lab}"]["abs_bias_diff"] < 0,
            "4 pass_att |bias| bet-time": M[f"pass_att|bettime|{lab}"]["abs_bias_diff"] < 0,
            "5 pass_att Brier at main lines": L[f"player_pass_attempts|{lab}"]["diff"] < 0,
            "6 pass_yds Brier at main lines": L[f"player_pass_yds|{lab}"]["diff"] <= 0,
            "7 completions Brier at main lines": L[f"player_pass_completions|{lab}"]["diff"] <= 0,
            "8 pass_yds MAE": M[f"pass_yds_mae|gameday|{lab}"]["mae_diff"] <= 0,
            "9 completions MAE": M[f"completions_mae|gameday|{lab}"]["mae_diff"] <= 0,
        }
        return out
    jt = judged("tuning")
    res["tuning_judged"] = jt
    if not all(jt.values()):
        res["verdict"] = f"NOT KEPT: better on {sum(jt.values())} of 9 tuning measures; holdout not read."
        res.pop("holdout_judged", None)
        for k in list(M):
            if k.endswith("|holdout"):
                M.pop(k)
        for k in list(L):
            if k.endswith("|holdout"):
                L.pop(k)
    else:
        jh = judged("holdout")
        res["holdout_judged"] = jh
        n = sum(jt.values()) + sum(jh.values())
        one_se = M["pass_att|gameday|holdout"]["mae_z"] <= -1
        res["verdict"] = "KEPT (provisional)" if n == 18 and one_se else (
            "Trade-off: better on all 18, the holdout MAE gain under 1 SE" if n == 18 else f"Trade-off: better on {n} of 18")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"verdict": res["verdict"], "tuning": res["tuning_judged"], "holdout": res.get("holdout_judged")}, indent=1))


if __name__ == "__main__":
    main()
