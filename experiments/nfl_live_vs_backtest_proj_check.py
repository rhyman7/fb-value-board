"""Why the live board's skill-position projections sit below the backtest's bet-time table (Dec 3, 2026).

Follow-up to the P5 diagnosis (Project doc claude/nfl-prop-under-lean-diagnosis-results-2026-12-03.md):
for the same players and lines, the board logged lower projections than the backtest's bet-time table
(receiving yards -1.8, rushing yards -1.2). A code trace, not a model test; nothing changes.

Hypothesis from reading nflmodel/players.py: the live build calibrates on past games where shares are
split among the players who actually played (`active`), then projects the upcoming week with shares
split among everyone expected to play (a wider set). The backtest's bet-time table (pregame=True)
splits shares among the expected set in both places, so its calibration absorbs the dilution.

Check: from one blind game frame, project 2026 three ways and compare, on the props the board logged:
  bet_time   fitted on expected-set shares, applied to expected-set shares (the backtest table)
  hybrid     fitted on who-played shares, applied to expected-set shares    (what the live build does)
  game_day   fitted on who-played shares, applied to who-played shares
If the hypothesis holds, hybrid minus bet_time is about the gap the board showed.

    python experiments/nfl_live_vs_backtest_proj_check.py     # writes experiments/out/nfl_live_vs_backtest_proj_check.json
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
from nflmodel import players as PL  # noqa: E402

OUT = HERE / "out" / "nfl_live_vs_backtest_proj_check.json"
STATS = ["rec_yds", "receptions", "rush_yds", "carries", "pass_yds", "pass_att"]


def tables():
    from nflmodel import data, extra, model, players_data as PD
    from nflmodel.features_ext import PRODUCTION_METRICS, ExtRatingEngine
    games, tg, qb = data.load_all(refresh=False, verbose=False)
    te, qe = extra.load_extra(verbose=False)
    eng = ExtRatingEngine(tg, qb, te, qe, extra_metrics=PRODUCTION_METRICS, games=games)
    blind = games.assign(home_qb_id=np.nan, away_qb_id=np.nan)
    frame, _ = model.walk_forward(model.build_frame(blind, eng))
    pg, info = PD.load_player_games(verbose=False)
    av = PL.load_availability(verbose=False)
    return PL.build(frame, pg, info, av, None, None, games=games, pregame=True)


def hybrid_walk(table, season):
    """PL.walk_forward for one season, but the history's shares use who played and the season's use
    the expected set: the same steps as players.walk_forward, with that one difference."""
    tg = table.drop_duplicates(["game_id", "team"])
    tr_t = tg[(tg["season"] < season) & tg["played"].astype(bool) & tg["team_att"].notna()]
    tr_t = tr_t[tr_t["season"] >= season - 8]
    att = PL.Lin(5.0).fit(tr_t.reindex(columns=PL.ATT_FEATS).fillna(0), tr_t["team_att"].to_numpy(float))
    car = PL.Lin(5.0).fit(tr_t.reindex(columns=PL.CAR_FEATS).fillna(0), tr_t["team_car"].to_numpy(float))
    h = table[(table["season"] < season) & (table["season"] >= season - 6)]
    hist = PL.raw_projection(h.drop(columns="active_pre"), att, car)           # who played
    hist = hist[hist["played"].astype(bool) & (hist["active"] == 1)]
    cur = PL.raw_projection(table[table["season"] == season], att, car)        # expected set
    qb_fit = hist[(hist["att_share"] > 0.5) & (hist["started"] == 1)]
    for stat in PL.STATS:
        hh = qb_fit if stat in PL.PASS_STATS else hist
        m = PL.Lin(1.0).fit(PL.calib_X(hh, stat), hh[stat].to_numpy(float))
        X = PL.calib_X(cur, stat)
        none = (X[:, 0] == 0) & (X[:, 1] == 0)
        cur[stat + "_proj"] = np.where(none, 0.0, np.clip(m.predict(X), 0, None))
    return cur


def main():
    import nfl_prop_lean_diag as Dg
    t = tables()
    key = ["game_id", "player_id"]
    bet = PL.walk_forward(t, only={2026})
    gd = PL.walk_forward(t.drop(columns="active_pre"), only={2026})
    hy = hybrid_walk(t, 2026)
    d, _ = Dg.live()
    res = {"props": int(len(d)), "by_stat": {}, "shares": {}}
    cols = [s + "_proj" for s in STATS] + ["tgt_share", "car_share"]
    j = d[key + ["stat", "pos", "proj", "week"]]
    for name, tab in (("bet", bet), ("hyb", hy), ("gd", gd)):
        j = j.merge(tab[key + cols].rename(columns={c: f"{c}_{name}" for c in cols}), on=key, how="left")
    for stat in STATS:
        x = j[j.stat == stat]
        if x.empty:
            continue
        g = lambda n: float(x[f"{stat}_proj_{n}"].mean())
        res["by_stat"][stat] = {"n": int(len(x)), "board_logged": round(float(x.proj.mean()), 2), "bet_time": round(g("bet"), 2), "hybrid": round(g("hyb"), 2),
                                "game_day": round(g("gd"), 2), "board_minus_bet_time": round(float(x.proj.mean()) - g("bet"), 2),
                                "hybrid_minus_bet_time": round(g("hyb") - g("bet"), 2), "board_minus_hybrid": round(float(x.proj.mean()) - g("hyb"), 2)}
    x = j[j.stat.isin(["rec_yds", "rush_yds"])].drop_duplicates(key)
    res["shares"] = {"target_share_expected_set": round(float(x.tgt_share_bet.mean()), 4), "target_share_who_played": round(float(x.tgt_share_gd.mean()), 4),
                     "carry_share_expected_set": round(float(x.car_share_bet.mean()), 4), "carry_share_who_played": round(float(x.car_share_gd.mean()), 4)}
    # how wide the expected set is against who played, 2026 team-games
    c = t[(t.season == 2026) & t.played.astype(bool) & t["group"].isin(["RB", "WR", "TE"])]
    per = c.groupby(["game_id", "team"]).agg(expected=("active_pre", "sum"), played=("active", "sum"))
    res["skill_players_per_team_game"] = {"expected": round(float(per.expected.mean()), 2), "who_played": round(float(per.played.mean()), 2)}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
