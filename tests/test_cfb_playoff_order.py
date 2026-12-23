"""Fix F16 (Dec 23, 2026): a later Playoff round's ratings read the rounds before it."""
import numpy as np
import pandas as pd

from cfbmodel import config as C, data
from cfbmodel.ratings import CFBRatingEngine
from nflmodel import bowls
from nflmodel.ratings import RatingEngine, _time

NOTES = {"r1": "First Round", "q1": "Quarterfinal", "q2": "Quarterfinal", "s1": "Semifinal", "f": "National Championship",
         "b1": "Bowl", "b2": "Bowl"}


def _games():
    rows = [("w14", 0, 14, "2026-11-28"), ("r1", 1, 1, "2026-12-19"), ("b1", 1, 1, "2026-12-26"), ("q1", 1, 1, "2026-12-31"),
            ("q2", 1, 1, "2027-01-02"), ("b2", 1, 1, "2027-01-02"), ("s1", 1, 1, "2027-01-15"), ("f", 1, 1, "2027-01-25")]
    return pd.DataFrame(rows, columns=["game_id", "postseason", "week", "kickoff"]).assign(season=2026)


def test_each_later_round_gets_its_own_step_and_bowls_take_the_day_they_are_played(monkeypatch):
    monkeypatch.setattr(bowls, "round_of", lambda g: NOTES.get(g))
    g = _games()
    got = dict(zip(g["game_id"], data.playoff_step(g)))
    assert got == {"w14": 0, "r1": 0, "b1": 0, "q1": 1, "q2": 1, "b2": 1, "s1": 2, "f": 3}


def test_unlisted_postseason_games_stay_as_before(monkeypatch):
    monkeypatch.setattr(bowls, "round_of", lambda g: None)
    assert not data.playoff_step(_games()).any()


def test_four_team_seasons_only_move_the_title_game(monkeypatch):
    monkeypatch.setattr(bowls, "round_of", lambda g: {"s1": "Semifinal", "f": "National Championship"}.get(g, "Bowl"))
    g = _games()
    assert dict(zip(g["game_id"], data.playoff_step(g))) == {**{k: 0 for k in g["game_id"]}, "f": 1}


def test_a_later_round_does_not_make_older_games_older():
    old = np.array([202614, 202620, 202621, 202520])
    col, nfl = CFBRatingEngine.__new__(CFBRatingEngine), RatingEngine.__new__(RatingEngine)
    assert (col._clock(old) == [2026 * 22 + 14, 2026 * 22 + 20, 2026 * 22 + 20, 2025 * 22 + 20]).all()
    assert col._clock(202623) == col._clock(202620)
    assert (nfl._clock(old) == _time(old)).all() and nfl._clock(202622) == _time(202622)      # the NFL is unchanged


def test_the_board_still_says_week_20():
    from pathlib import Path
    src = Path(data.__file__).with_name("pipeline.py").read_text()
    assert src.count("min(int(order_now % 100), C.POSTSEASON_WEEK)") == 2 and "int(order_now % 100)," in src
    assert C.POSTSEASON_WEEK == 20


def test_ratings_of_a_later_round_read_the_earlier_one():
    g, tg, _ = data.load_all(verbose=False)
    p = g[(g["season"] == 2025) & (g["postseason"] == 1)]
    final = p.loc[p["order"].idxmax()]
    teams = {final["home_team"], final["away_team"]}
    earlier = p[(p["order"] < final["order"]) & (p["home_team"].isin(teams) | p["away_team"].isin(teams))]
    assert final["order"] == 202523 and len(earlier) >= 4
    assert (p.sort_values("kickoff")["order"].diff().dropna() >= 0).all()                    # never a later game first
