"""A quarterback the books post a passing line for while the board gives him no passes
(propmarket.starter_conflict, Dec 10, 2026; claude/plan-nfl-qb-starter-conflict-2026-12-10.md)."""
import pandas as pd

from nflmodel import propboard, propmarket as PM


def _rows():
    base = dict(game_id="2026_14_HOU_WAS", n_books=4, sharp=True, hold=0.05, role_clear=False, price=-110, edge=0.2, ev=0.5, kelly=0.1)
    return pd.DataFrame([
        dict(base, player_id="a", player="Posted QB", pos="QB", stat="pass_yds", market="player_pass_yds", proj=0.0),
        dict(base, player_id="a", player="Posted QB", pos="QB", stat="pass_yds", market="player_pass_yds_alternate", proj=0.0),
        dict(base, player_id="a", player="Posted QB", pos="QB", stat="rush_yds", market="player_rush_yds", proj=21.5),
        dict(base, player_id="b", player="Board QB", pos="QB", stat="pass_yds", market="player_pass_yds", proj=211.0, role_clear=True),
        dict(base, player_id="c", player="Gadget QB", pos="QB", stat="rush_yds", market="player_rush_yds", proj=12.0),      # no passing line posted
        dict(base, player_id="d", player="A Receiver", pos="WR", stat="rec_yds", market="player_reception_yds", proj=0.0),
    ])


def test_posted_quarterback_at_zero_passes_is_marked_on_every_row(capsys):
    b = PM.flag(PM.starter_conflict(_rows()))
    assert b["starter_conflict"].tolist() == [True, True, True, False, False, False]
    why = b["why_not"].tolist()
    assert all("starter" in w.split(",") for w in why[:3]) and not any("starter" in w.split(",") for w in why[3:])
    assert not b["flagged"].iloc[:3].any() and (b["stake"].iloc[:3] == 0).all()
    assert "STARTER CONFLICT 2026_14_HOU_WAS" in capsys.readouterr().out


def test_no_conflict_changes_nothing():
    r = _rows().iloc[3:].reset_index(drop=True)
    a, b = PM.flag(r), PM.flag(PM.starter_conflict(r))
    assert a["why_not"].tolist() == b["why_not"].tolist() and a["stake"].tolist() == b["stake"].tolist()
    assert PM.flag(r.drop(columns=[c for c in ("starter_conflict",) if c in r])).equals(a)         # rows priced before the rule


def test_conflicted_rows_stay_out_of_the_props_record():
    x = pd.DataFrame({
        "market": ["player_pass_yds", "player_pass_yds"], "stat": ["pass_yds"] * 2, "pos": ["QB"] * 2,
        "player_id": ["a", "b"], "game_id": ["g"] * 2, "result": ["win", "loss"], "fair_over": [0.5, 0.5],
        "p_over": [0.0, 0.6], "p_under": [1.0, 0.4], "price_under": [-110, -110], "flag_over": [False] * 2, "flag_under": [False] * 2,
        "why_not": ["edge,ev,role,starter,paused", "role,paused"],
        "line": [250.5, 220.5], "close_line": [None, None], "close_fair_over": [None, None]})
    s = propboard.summary(x)
    assert s["props"] == 2 and s["graded"] == 1                    # the 0% over that won is not scored as the board's call


def test_qb_check_raises_the_board_disagreeing_with_itself():
    import datetime as dt
    from nflmodel import qbcheck
    payload = {"slate": {"games": [{"id": "g1", "kickoff": "2026-12-13T18:00:00Z", "home": "WAS", "away": "HOU",
                                    "home_qb": {"name": "Jayden Daniels"}, "away_qb": {"name": "C.J. Stroud"}}]},
               "players": {"players": [
                   {"game": "g1", "team": "WAS", "pos": "QB", "name": "Marcus Mariota", "proj": {"pass_att": 28.2}},
                   {"game": "g1", "team": "WAS", "pos": "QB", "name": "Jayden Daniels", "proj": {"pass_att": 0.0}},
                   {"game": "g1", "team": "HOU", "pos": "QB", "name": "CJ Stroud", "proj": {"pass_att": 33.0}}]}}
    own = qbcheck.own_conflicts(dt.date(2026, 12, 10), payload)
    assert own == [{"game_id": "g1", "team": "WAS", "card": "Jayden Daniels", "passes_to": "Marcus Mariota"}]
    body = qbcheck.issue_body({"disagree": [], "compared": 2, "checked_utc": "x", "own": own, "books": [{"game_id": "g1", "team": "WAS", "posted": "Jayden Daniels"}]})
    assert "game card has **Jayden Daniels**" in body and "books post passing lines for **Jayden Daniels**" in body
    assert "Starter conflicts" not in qbcheck.issue_body({"disagree": [], "compared": 2, "checked_utc": "x"})


def test_conflicted_rows_stay_out_of_the_line_moves_fix_h12():
    """Fix H12 (review F-17): the summary's line-move stats leave out starter-conflict rows, as
    the rest of the record does."""
    x = pd.DataFrame({
        "market": ["player_pass_yds", "player_pass_yds"], "stat": ["pass_yds"] * 2, "pos": ["QB"] * 2,
        "player_id": ["a", "b"], "game_id": ["g"] * 2, "result": ["win", "loss"], "fair_over": [0.5, 0.5],
        "p_over": [0.0, 0.6], "p_under": [1.0, 0.4], "price_under": [-110, -110], "flag_over": [False] * 2, "flag_under": [False] * 2,
        "why_not": ["edge,ev,role,starter,paused", "role,paused"],
        "line": [250.5, 220.5], "close_line": [180.5, 225.5], "close_fair_over": [0.5, 0.5]})
    s = propboard.summary(x)
    assert s["moved_n"] == 1 and s["moved_points"] == 5.0 and s["moved_toward"] == 1.0
