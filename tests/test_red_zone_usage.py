"""scripts/red_zone_usage.py: zones nest, end zone targets, touchdowns by zone, shares (Dec 28, 2026)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import red_zone_usage as R  # noqa: E402


def play(**kw):
    row = dict(game_id="2026_01_AAA_BBB", season=2026, week=1, season_type="REG", posteam="AAA", defteam="BBB",
               pass_attempt=0, rush_attempt=0, sack=0, qb_kneel=0, qb_spike=0, two_point_attempt=0, pass_touchdown=0,
               rush_touchdown=0, td_player_id=None, receiver_player_id=None, rusher_player_id=None, air_yards=np.nan,
               yardline_100=50)
    row.update(kw)
    return row


def frame():
    return pd.DataFrame([
        play(rush_attempt=1, rusher_player_id="RB1", yardline_100=3, rush_touchdown=1, td_player_id="RB1"),
        play(rush_attempt=1, rusher_player_id="RB1", yardline_100=8),
        play(rush_attempt=1, rusher_player_id="RB1", yardline_100=18),
        play(rush_attempt=1, rusher_player_id="RB1", yardline_100=45),
        play(rush_attempt=1, rusher_player_id="RB2", yardline_100=5),
        play(rush_attempt=1, rusher_player_id="QB1", yardline_100=2, qb_kneel=1),                 # a kneel is no carry
        play(rush_attempt=1, rusher_player_id="RB1", yardline_100=2, two_point_attempt=1),        # nor is a two-point try
        play(pass_attempt=1, receiver_player_id="WR1", yardline_100=30, air_yards=32, pass_touchdown=1, td_player_id="WR1"),
        play(pass_attempt=1, receiver_player_id="WR1", yardline_100=9, air_yards=4),
        play(pass_attempt=1, receiver_player_id="TE1", yardline_100=15, air_yards=15),
        play(pass_attempt=1, receiver_player_id="TE1", yardline_100=12, sack=1),                  # a sack is no target
        play(pass_attempt=1, receiver_player_id="RB1", yardline_100=20, air_yards=-2),
    ])


def test_counts_by_zone():
    out = R.reduce(frame()).set_index("player_id")
    rb = out.loc["RB1"]
    assert (rb.carries, rb.car_20, rb.car_10, rb.car_5) == (4, 3, 2, 1)
    assert (rb.rush_td_20, rb.rush_td_10, rb.rush_td_5) == (1, 1, 1)
    assert (rb.targets, rb.tgt_20, rb.tgt_10, rb.ez_tgt) == (1, 1, 0, 0)
    assert "QB1" not in out.index
    wr = out.loc["WR1"]
    assert (wr.targets, wr.tgt_20, wr.tgt_10, wr.ez_tgt, wr.ez_rec_td, wr.rec_td_20) == (2, 1, 1, 1, 1, 0)
    te = out.loc["TE1"]
    assert (te.targets, te.tgt_20, te.ez_tgt) == (1, 1, 1)


def test_shares_add_to_one():
    out = R.reduce(frame())
    for c in R.COUNTS:
        assert abs(out[f"{c}_sh"].sum() - 1) < 1e-3, c
    assert out.set_index("player_id").loc["RB1", "car_5_sh"] == 0.5
    assert R.check(out, 1900) == []


def test_rollup_last_three():
    one = R.reduce(frame())
    games = []
    for wk in range(1, 6):
        g = one.copy()
        g["week"], g["game_id"] = wk, f"2026_{wk:02d}_AAA_BBB"
        games.append(g)
    pg = pd.concat(games, ignore_index=True)
    pg["name"], pg["position"] = pg["player_id"], ""
    r = R.rollup(pg).set_index("player_id").loc["RB1"]
    assert (r.games, r.car_5, r.games_l3, r.car_5_l3, r.last_week) == (5, 5, 3, 3, 5)
    assert r.car_5_sh == 0.5 and r.car_5_sh_l3 == 0.5
