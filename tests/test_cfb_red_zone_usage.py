"""scripts/cfb_red_zone_usage.py: zones nest, catches, end zone targets, two-point tries, shares (Dec 29, 2026)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import cfb_red_zone_usage as R  # noqa: E402

RB1, RB2, QB1, WR1, TE1 = 11, 12, 13, 21, 22


def play(**kw):
    row = {"game_id": 401, "season": 2026, "week": 1, "season_type": "regular", "pos_team_id": 1, "def_pos_team_id": 2,
           "pass_attempt": False, "rush": False, "pass": False, "kneel_down": False, "penalty_no_play": False,
           "sack": False, "completion": False, "two_point_attempt": False, "touchdown": False, "td_player_id": None,
           "receiver_player_id": None, "rusher_player_id": None, "air_yards": np.nan, "start.yardsToEndzone": 50,
           "pos_team": "Home U", "wallclock": "2026-09-05T16:00:00Z"}
    row.update(kw)
    return row


def run(pid, yte, **kw):
    return play(rush=True, rusher_player_id=pid, **{"start.yardsToEndzone": yte}, **kw)


def throw(pid, yte, air=np.nan, **kw):
    return play(pass_attempt=True, **{"pass": True, "receiver_player_id": pid, "start.yardsToEndzone": yte, "air_yards": air}, **kw)


def frame(air=True):
    a = (lambda v: v) if air else (lambda v: np.nan)
    return pd.DataFrame([
        run(RB1, 3, touchdown=True, td_player_id=RB1),
        run(RB1, 8),
        run(RB1, 18),
        run(RB1, 45),
        run(RB2, 5),
        run(QB1, 2, kneel_down=True),                                # a kneel is no carry
        run(RB1, 3, two_point_attempt=True),                         # nor is a two-point try
        run(RB1, 4, penalty_no_play=True),                           # nor a play wiped out by a penalty
        throw(WR1, 30, a(32), completion=True, touchdown=True, td_player_id=WR1),
        throw(WR1, 9, a(4), completion=True),
        throw(TE1, 15, a(15)),
        throw(TE1, 12, a(3), sack=True),                             # a sack is no target
        throw(RB1, 20, a(-2), completion=True),
        throw(None, 40, a(10)),                                      # an incompletion that names nobody
        play(pos_team_id=2, def_pos_team_id=1, rush=True, rusher_player_id=31, **{"start.yardsToEndzone": 60}, pos_team="Away U"),
    ])


def test_counts_by_zone():
    out = R.reduce(frame()).set_index("player_id")
    rb = out.loc[RB1]
    assert (rb.carries, rb.car_20, rb.car_10, rb.car_5) == (4, 3, 2, 1)
    assert (rb.rush_td_20, rb.rush_td_10, rb.rush_td_5) == (1, 1, 1)
    assert (rb.targets, rb.receptions, rb.tgt_20, rb.rec_20, rb.tgt_10, rb.ez_tgt) == (1, 1, 1, 1, 0, 0)
    assert QB1 not in out.index
    wr = out.loc[WR1]
    assert (wr.targets, wr.receptions, wr.tgt_20, wr.tgt_10, wr.rec_10, wr.ez_tgt, wr.ez_rec_td, wr.rec_td_20) == (2, 2, 1, 1, 1, 1, 1, 0)
    te = out.loc[TE1]
    assert (te.targets, te.receptions, te.tgt_20, te.rec_20, te.ez_tgt) == (1, 0, 1, 0, 1)
    assert rb.opp_id == 2 and out.loc[31].opp_id == 1


def test_two_point_tries_only_when_asked():
    assert R.reduce(frame(), two_point=True).set_index("player_id").loc[RB1].car_5 == 2      # how the college cache counts


def test_coverage_columns_and_blank_end_zone_targets():
    out = R.reduce(frame()).set_index("player_id")
    assert out.loc[WR1].team_inc_named == 0.5            # two incompletions, one names a receiver
    assert out.loc[WR1].team_air_named == 1.0
    old = R.reduce(frame(air=False)).set_index("player_id")
    assert old.loc[WR1].team_air_named == 0.0
    assert pd.isna(old.loc[WR1].ez_tgt) and pd.isna(old.loc[WR1].ez_tgt_sh)       # unknown, not zero
    assert old.loc[WR1].tgt_20 == 1


def test_shares_add_to_one():
    out = R.reduce(frame())
    home = out[out.team_id == 1]
    for c in R.COUNTS:
        assert abs(home[f"{c}_sh"].sum() - 1) < 1e-3, c
    assert home.set_index("player_id").loc[RB1, "car_5_sh"] == 0.5
    assert R.check(out, 1900) == []


def test_names_fall_back_to_the_file():
    out = R.with_names(R.reduce(frame()), 1900)          # no cache for 1900
    row = out[out.player_id == RB1].iloc[0]
    assert (row.team, row.opp, row.date) == ("Home U", "Away U", "2026-09-05")


def test_rollup_last_three():
    one = R.with_names(R.reduce(frame()), 1900)
    games = []
    for wk in range(1, 6):
        g = one.copy()
        g["week"], g["game_id"], g["date"] = wk, 400 + wk, f"2026-09-{wk:02d}"
        games.append(g)
    r = R.rollup(pd.concat(games, ignore_index=True)).set_index("player_id").loc[RB1]
    assert (r.games, r.car_5, r.games_l3, r.car_5_l3, r.last_game) == (5, 5, 3, 3, "2026-09-05")
    assert r.car_5_sh == 0.5 and r.car_5_sh_l3 == 0.5
