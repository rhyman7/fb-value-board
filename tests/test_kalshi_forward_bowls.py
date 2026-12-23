"""Second review F8: the Kalshi resting-order forward test leaves college bowls out (Ryan, Dec 20, 2026)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
import kalshi_habits_forward as F  # noqa: E402

GAMES = pd.DataFrame([
    {"game_id": "401874403", "home_team": "Tulsa Golden Hurricane", "away_team": "Kennesaw State Owls", "kickoff": "2026-12-15T22:30Z"},
    {"game_id": "401874295", "home_team": "BYU Cougars", "away_team": "Indiana Hoosiers", "kickoff": "2026-12-19T17:00Z"}])


def ev(eid, home, away, when, league="cfb"):
    return {"event_id": eid, "home_name": home, "away_name": away, "commence": when, "league": league}


def test_only_the_bowl_is_left_out():
    rows = pd.DataFrame([ev("bowl", "Tulsa Golden Hurricane", "Kennesaw State Owls", "2026-12-15T22:30:00Z"),
                         ev("flip", "Kennesaw State Owls", "Tulsa Golden Hurricane", "2026-12-15T22:30:00Z"),
                         ev("cfp", "BYU Cougars", "Indiana Hoosiers", "2026-12-19T17:00:00Z"),
                         ev("reg", "Navy Midshipmen", "Army Black Knights", "2026-12-12T20:00:00Z"),
                         ev("nfl", "Chicago Bears", "Green Bay Packers", "2026-12-25T18:00:00Z", "nfl")])
    assert F.college_bowls(rows, GAMES) == ({"bowl", "flip"}, set())


def test_a_pairing_never_played_is_left_out_and_apostrophes_match():
    games = pd.concat([GAMES, pd.DataFrame([{"game_id": "401874412", "home_team": "Jacksonville State Gamecocks",
                                             "away_team": "Louisiana Ragin' Cajuns", "kickoff": "2026-12-23T19:00Z"}])])
    rows = pd.DataFrame([ev("ul", "Jacksonville State Gamecocks", "Louisiana Ragin Cajuns", "2026-12-23T19:00:00Z"),
                         ev("ghost", "BYU Cougars", "Tulsa Golden Hurricane", "2027-01-01T21:00:00Z")])
    assert F.college_bowls(rows, games) == ({"ul"}, {"ghost"})


def test_an_unmatched_postseason_game_stops_the_run():
    with pytest.raises(SystemExit, match="Nowhere"):
        F.college_bowls(pd.DataFrame([ev("x", "Nowhere State", "Tulsa Golden Hurricane", "2026-12-28T20:00:00Z")]), GAMES)
