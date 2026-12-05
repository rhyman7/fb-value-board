"""Posted-player offset (fix E5, waiting row nfl-posted-offset): only posted WR/RB/TE projections move."""
import pandas as pd

from nflmodel import config as C, postedoffset as PO


def _players():
    return pd.DataFrame({
        "game_id": ["g1", "g1", "g1", "g1", "g1"],
        "player_id": ["wr", "wr2", "rb", "te", "qb"],
        "group": ["WR", "WR", "RB", "TE", "QB"],
        "rec_yds_proj": [40.0, 40.0, 10.0, 30.0, 0.0],
        "receptions_proj": [3.0, 3.0, 1.5, 2.5, 0.0],
        "rush_yds_proj": [0.0, 0.0, 50.0, 0.0, 20.0],
        "carries_proj": [0.0, 0.0, 12.0, 0.0, 4.0],
    })


def test_switch_is_off():
    assert C.POSTED_OFFSET is False


def test_only_posted_players_move():
    posted = {("g1", "wr", "receptions"), ("g1", "rb", "rush_yds"), ("g1", "te", "rec_yds"), ("g1", "qb", "rush_yds")}
    out = PO.apply(_players(), posted).set_index("player_id")
    wr, rb, te = PO.OFFSETS["WR receiving"][1], PO.OFFSETS["RB rushing"][1], PO.OFFSETS["TE receiving"][1]
    # either stat of the piece posted: both stats move
    assert out.loc["wr", "rec_yds_proj"] == 40.0 + wr["rec_yds"]
    assert out.loc["wr", "receptions_proj"] == 3.0 + wr["receptions"]
    assert out.loc["wr2", "rec_yds_proj"] == 40.0            # not posted
    assert out.loc["rb", "rush_yds_proj"] == 50.0 + rb["rush_yds"]
    assert out.loc["rb", "carries_proj"] == 12.0 + rb["carries"]
    assert out.loc["rb", "rec_yds_proj"] == 10.0             # RB receiving not posted
    assert out.loc["te", "rec_yds_proj"] == 30.0 + te["rec_yds"]
    assert out.loc["qb", "rush_yds_proj"] == 20.0            # quarterbacks never move


def test_posted_needs_two_sided_main_line():
    rows = [{"g": "g1", "id": "a", "s": "rec_yds", "alt": False, "bk": {"draftkings": [-110, -110]}},
            {"g": "g1", "id": "b", "s": "rec_yds", "alt": False, "bk": {"fanduel": [-120, None]}},
            {"g": "g1", "id": "c", "s": "rec_yds", "alt": True, "bk": {"draftkings": [-300, None]}}]
    assert PO.posted_from_props(rows) == {("g1", "a", "rec_yds")}
    cons = pd.DataFrame({"game_id": ["g1", "g1"], "player_id": ["a", "b"], "stat": ["rec_yds", "rec_yds"],
                         "market": ["player_reception_yds", "player_reception_yds_alternate"],
                         "books": [{"draftkings": [-110, -110]}, {"draftkings": [-300, None]}]})
    assert PO.posted_from_cons(cons) == {("g1", "a", "rec_yds")}
