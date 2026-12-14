"""Fix H15 (Dec 14, 2026): college postseason games share week 20, so the player model's clock `t`
orders them by kickoff, and the defense-vs-position ratings break ties within a week by `t`."""
import numpy as np
import pandas as pd

from cfbmodel import config as C, players
from nflmodel import dvp


def _games():
    # one team's two playoff games, the later one first in the frame (the order that went wrong)
    return pd.DataFrame({
        "game_id": [2, 1], "season": [2026, 2026], "week": [1, 1], "postseason": [1, 1],
        "kickoff": [pd.Timestamp("2027-01-01T01:00Z"), pd.Timestamp("2026-12-19T20:00Z")]})


def test_post_order_follows_kickoff_and_stays_inside_week_20():
    o = players._post_order(_games())
    assert o.iloc[1] == 0.0 and 0 < o.iloc[0] < 0.6
    reg = pd.DataFrame({"game_id": [3], "season": [2026], "week": [5], "postseason": [0],
                        "kickoff": [pd.Timestamp("2026-09-26T16:00Z")]})
    assert players._post_order(reg).iloc[0] == 0.0
    t = players._t(2026, C.POSTSEASON_WEEK) + o.to_numpy()
    assert (t < players._t(2026, C.POSTSEASON_WEEK + 1)).all()


def test_team_games_orders_a_teams_playoff_games_by_kickoff():
    g = _games().assign(home_team="Texas", away_team=["Utah", "Boise State"], home_id=1, away_id=[2, 3],
                        neutral=0, played=[False, True], wind=0.0, indoor=0,
                        spread_line=[1.0, 3.0], total_line=[48.0, 50.0])
    frame = pd.DataFrame({"game_id": [1, 2], "proj_margin": [3.0, 1.0], "proj_total": [50.0, 48.0]})
    pg = pd.DataFrame({"game_id": [1], "team_id": [1], "pass_att": [30], "completions": [20], "carries": [35],
                       "pass_td": [2], "rush_td": [1]})
    tg = players.team_games(g, frame, pg)
    tex = tg[tg["team"] == "Texas"].sort_values("t")
    assert list(tex["game_id"]) == [1, 2]          # first round, then the quarterfinal
    qf = tex[tex["game_id"] == 2].iloc[0]
    assert qf["team_att_avg"] == 30                # the quarterfinal reads the first-round game


def _proj(t=None):
    rows = []
    for gid, week, opp, act in [(1, 3, "DEF", 90.0), (2, 4, "DEF", 40.0), (3, 5, "DEF", 70.0)]:
        rows.append({"game_id": gid, "season": 2025, "week": week, "opp": opp, "group": "WR",
                     "rec_yds": act, "rec_yds_proj": 60.0, "played": True, "active": 1})
    p = pd.DataFrame(rows)
    if t is not None:
        p["t"] = p["season"] * 22 + p["week"]
    return p


def test_dvp_ratings_unchanged_by_t_when_weeks_are_distinct():
    a = dvp.ratings(_proj()).sort_values(["game_id", "stat"]).reset_index(drop=True)
    b = dvp.ratings(_proj(t=True)).sort_values(["game_id", "stat"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[["game_id", "opp", "group", "stat", "rating"]], b[["game_id", "opp", "group", "stat", "rating"]])
