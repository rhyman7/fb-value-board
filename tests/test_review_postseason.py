"""College postseason in the Weekly Review (U3, Dec 17, 2026).

Bowls and playoff games are week 20 on the boards and in the archive (fix H1), but cfbfastR
numbers them week 1. The review must take a postseason game's play-by-play by its ESPN id, and
a player's or team's "earlier games" must never include the game itself or a later bowl.
"""
import pandas as pd

from nflmodel import review as R
from nflmodel import reviewctx as C


def _archives():
    return {
        15: {"games": {"2026_15_A_B": {"game_id": 11, "home": "B", "away": "A", "kickoff": "2026-12-05T20:00:00Z"}}},
        20: {"games": {
            "2026_20_A_C": {"game_id": 21, "home": "C", "away": "A", "kickoff": "2026-12-19T20:00:00Z"},
            "2026_20_A_D": {"game_id": 22, "home": "D", "away": "A", "kickoff": "2027-01-01T20:00:00Z"},
        }},
    }


def test_college_postseason_pbp_taken_by_game_id():
    p = pd.DataFrame({"game_id": [11, 11, 21, 22, 99], "week": [15, 15, 1, 1, 1]})
    out = R.week_pbp("cfb", p, [20], _archives())
    assert sorted(out["game_id"].unique()) == [21, 22]
    assert set(out["week"]) == {20}
    reg = R.week_pbp("cfb", p, [15], _archives())
    assert list(reg["game_id"].unique()) == [11] and set(reg["week"]) == {15}


def test_nfl_pbp_still_by_week():
    p = pd.DataFrame({"game_id": ["x", "y"], "week": [15, 16]})
    assert list(R.week_pbp("nfl", p, [16], {})["game_id"]) == ["y"]


class _Src:
    cfb_before = C.Sources.cfb_before

    def __init__(self):
        self.games = pd.DataFrame({
            "game_id": [11, 21, 22],
            "week": [15, 20, 20],
            "ko": pd.to_datetime(["2026-12-05T20:00:00Z", "2026-12-19T20:00:00Z", "2027-01-01T20:00:00Z"], utc=True),
        })
        self.archives = {w: {"games": a["games"], "results": {
            gid: {"home_score": 20, "away_score": 10} for gid in a["games"]}} for w, a in _archives().items()}
        for a in self.archives.values():
            for g in a["games"].values():
                g["market"], g["model"] = {"spread": -3, "total": 45}, {"margin": 2}


def test_player_history_before_a_playoff_game():
    src = _Src()
    rows = src.games.assign(player_id=1)
    first = src.cfb_before(rows, 21, 20)
    assert list(first["game_id"]) == [11]            # the bowl itself and the later round are not "before"
    second = src.cfb_before(rows, 22, 20)
    assert list(second["game_id"]) == [11, 21]       # the earlier round is


def test_team_previous_game_in_the_postseason():
    src = _Src()
    past = C._team_games(src, "A", 20, "2027-01-01T20:00:00Z")
    assert [x["gid"] for x in past] == ["2026_15_A_B", "2026_20_A_C"]
    assert [x["gid"] for x in C._team_games(src, "A", 20, "2026-12-19T20:00:00Z")] == ["2026_15_A_B"]
    assert [x["gid"] for x in C._team_games(src, "A", 20)] == ["2026_15_A_B"]


def test_college_rest_days_from_the_archive_kickoff():
    """Master tracker M7 (Dec 17, 2026): the facts game carries only date and time, so rest days
    were always blank on the college Weekly Review. They come from the archive game's kickoff."""
    src = _Src()
    src.league = "cfb"
    g = {"id": "2026_20_A_D", "home": "D", "away": "A", "game_id": 22, "date": "Fri Jan 1", "time": "15:00"}
    src.games = src.games.assign(conference_game=False, temp=None, wind=None, home_tz=None, away_tz=None,
                                 home_talent=None, away_talent=None)
    ctx = C.team_context(src, g, 20)
    assert ctx["teams"]["A"]["rest"] == 13           # Dec 19 to Jan 1, its earlier playoff round
    assert ctx["teams"]["A"]["after_bye"] is False
