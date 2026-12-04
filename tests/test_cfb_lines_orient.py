"""A source that calls the other team home must not flip the line (Dec 3, 2026: IU-UCLA)."""
import numpy as np
import pandas as pd

from cfbmodel import cfbd, espn


def _games():
    return pd.DataFrame({"game_id": [1, 2, 3], "home_id": [26, 30, 50], "away_id": [84, 31, 51], "played": False,
                         "spread_line": np.nan, "total_line": np.nan, "line_source": pd.Series([None] * 3, dtype=object)})


def test_espn_line_listed_the_other_way_round_is_turned():
    lines = pd.DataFrame({"game_id": [1, 2, 3], "book": "DraftKings", "home_id": [84.0, 30.0, 99.0], "away_id": [26.0, 31.0, 51.0],
                          "spread_line": [14.0, 3.0, 7.0], "total_line": [38.5, 50.0, 40.0],
                          "home_spread_odds": [-110.0, -105.0, -110.0], "away_spread_odds": [-120.0, -115.0, -110.0],
                          "home_moneyline": [-650.0, -150.0, -300.0], "away_moneyline": [470.0, 130.0, 250.0],
                          "over_odds": -110.0, "under_odds": -110.0})
    g, n = espn.apply(_games(), lines)
    g = g.set_index("game_id")
    assert g.loc[1, "spread_line"] == -14.0                                   # IU (away in the frame) favoured
    assert (g.loc[1, "home_moneyline"], g.loc[1, "away_moneyline"]) == (470.0, -650.0)
    assert (g.loc[1, "home_spread_odds"], g.loc[1, "away_spread_odds"]) == (-120.0, -110.0)
    assert g.loc[2, "spread_line"] == 3.0                                     # same orientation: unchanged
    assert np.isnan(g.loc[3, "spread_line"]) and n == 2                       # teams don't match: not used


def test_cfbd_line_is_turned_too():
    lines = pd.DataFrame({"game_id": [1], "book": "CFBD x", "home_id": [84.0], "away_id": [26.0], "spread_line": [14.0],
                          "total_line": [38.5], "home_moneyline": [-650.0], "away_moneyline": [470.0]})
    g, _ = cfbd.apply(_games(), lines)
    assert g.set_index("game_id").loc[1, "spread_line"] == -14.0


def test_espn_parse_keeps_team_ids():
    ev = {"id": "1", "competitions": [{"competitors": [{"homeAway": "home", "team": {"id": "84", "abbreviation": "IU"}},
                                                       {"homeAway": "away", "team": {"id": "26", "abbreviation": "UCLA"}}],
                                       "odds": [{"provider": {"name": "DraftKings"}, "details": "IU -14", "overUnder": 38.5}]}]}
    x = espn.parse_event(ev)
    assert (x["home_id"], x["away_id"], x["spread_line"]) == (84.0, 26.0, 14.0)
