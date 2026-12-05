def test_passing_yards_keeps_six_seasons_of_history_when_the_board_builds_one_season(monkeypatch):
    from nflmodel import players as PL
    # passing yards off since fix D4 (Dec 4, 2026); passing touchdowns live on six seasons from Dec 5, 2026
    # [whats_live: nfl-pass-td-history]; completions waiting, so off
    assert PL.OWN_HISTORY == {"pass_td": 6}
    assert PL.history_from("pass_yds", 2026, 2026) == PL.history_from("rec_yds", 2026, 2026) == 2025
    assert PL.history_from("completions", 2026, 2026) == PL.history_from("pass_att", 2026, 2026) == 2025
    assert PL.history_from("pass_td", 2026, 2026) == 2020
    # the waiting row's "on" (OWN_HISTORY = {"pass_yds": 6}): six seasons for passing yards only
    monkeypatch.setattr(PL, "OWN_HISTORY", {"pass_yds": 6})
    # the board: walk_forward(first_test=season). Every other stat has the previous season only.
    assert PL.history_from("rec_yds", 2026, 2026) == 2025 and PL.history_from("ints", 2026, 2026) == 2025
    assert PL.history_from("pass_yds", 2026, 2026) == 2020
    # the tests' walk-forward (first_test = FIRST_TEST_SEASON) is unchanged, and nothing reaches before 2013
    for s in range(2014, 2027):
        assert PL.history_from("pass_yds", s, 2014) == PL.history_from("rec_yds", s, 2014) == max(2013, s - 6)
        assert PL.history_from("pass_yds", s, s) >= 2013
