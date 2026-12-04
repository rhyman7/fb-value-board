

def test_passing_yards_keeps_six_seasons_of_history_when_the_board_builds_one_season():
    from nflmodel import players as PL
    # the board: walk_forward(first_test=season). Every other stat has the previous season only.
    assert PL.history_from("rec_yds", 2026, 2026) == 2025 and PL.history_from("pass_td", 2026, 2026) == 2025
    assert PL.history_from("pass_yds", 2026, 2026) == 2020
    # the tests' walk-forward (first_test = FIRST_TEST_SEASON) is unchanged, and nothing reaches before 2013
    for s in range(2014, 2027):
        assert PL.history_from("pass_yds", s, 2014) == PL.history_from("rec_yds", s, 2014) == max(2013, s - 6)
        assert PL.history_from("pass_yds", s, s) >= 2013
