"""A failed player download is retried, then stops the build (pipeline.fetch_player_data; Dec 1, 2026)."""
import pytest

from nflmodel import pipeline as P


def test_a_passing_error_is_retried_and_the_data_returned():
    calls, waits, said = [], [], []

    def load():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("HTTP Error 500: Internal Server Error")
        return "data"

    assert P.fetch_player_data(load, tries=3, wait=60, sleep=waits.append, say=said.append) == "data"
    assert len(calls) == 3 and waits == [60, 60]            # waits between tries, none after the last
    assert "try 1 of 3" in said[0] and "HTTP Error 500" in said[0]


def test_no_wait_and_no_message_when_the_first_try_works():
    waits, said = [], []
    assert P.fetch_player_data(lambda: 7, sleep=waits.append, say=said.append) == 7
    assert waits == [] and said == []


def test_the_build_stops_when_every_try_fails():
    waits = []

    def load():
        raise OSError("HTTP Error 500: Internal Server Error")

    with pytest.raises(P.PlayerDataError) as err:
        P.fetch_player_data(load, tries=3, wait=1, sleep=waits.append, say=lambda *_: None)
    assert waits == [1, 1] and "after 3 tries" in str(err.value) and "HTTP Error 500" in str(err.value)


# ---- the shared guard (nflmodel/fetchguard.py) and where it is wired in ------------------------------

def test_a_source_that_never_loaded_this_season_does_not_stop_the_build():
    from nflmodel import fetchguard as G
    waits = []

    def load():
        raise FileNotFoundError("HTTP Error 404: Not Found")

    with pytest.raises(FileNotFoundError):                    # the caller carries on without it, as before
        G.guarded(load, "injury data", worked_before=False, wait=0, sleep=waits.append, say=lambda *_: None)
    assert len(waits) == 2                                    # still tried three times
    with pytest.raises(G.BuildStop):
        G.guarded(load, "injury data", worked_before=True, wait=0, sleep=waits.append, say=lambda *_: None)


def test_college_game_data_stops_the_build_only_when_the_season_loaded_before(tmp_path, monkeypatch):
    import pandas as pd

    from cfbmodel import config as CC, data as D
    from nflmodel import fetchguard as G
    monkeypatch.setattr(G, "WAIT", 0)
    monkeypatch.setattr(CC, "CACHE", tmp_path)
    monkeypatch.setattr(CC, "FIRST_SEASON", 2026)

    def broken(season, refresh=False, verbose=True):
        raise OSError("HTTP Error 500: Internal Server Error")
    monkeypatch.setattr(D, "load_season", broken)
    with pytest.raises(ValueError):                           # never loaded: skipped as before (nothing to join)
        D.load_all(refresh=True, verbose=False, last_season=2026)
    for k in ("games", "team_games", "qb_games", "play_extra", "drive_raw"):
        pd.DataFrame({"x": [1]}).to_csv(tmp_path / f"{k}_2026.csv", index=False)
    with pytest.raises(G.BuildStop) as err:                   # loaded before this season: stop
        D.load_all(refresh=True, verbose=False, last_season=2026)
    assert "college game data" in str(err.value)


def test_nfl_injury_data_stops_the_build_only_when_the_season_file_exists(tmp_path, monkeypatch):
    import pandas as pd

    from nflmodel import config as NC, fetchguard as G, injuries as I
    monkeypatch.setattr(G, "WAIT", 0)
    monkeypatch.setattr(NC, "CACHE", tmp_path)
    monkeypatch.setattr(I, "FIRST", 2026)
    monkeypatch.setattr(I, "current_season", lambda: 2026)

    def broken(*a, **k):
        raise OSError("HTTP Error 500: Internal Server Error")
    monkeypatch.setattr(I, "_season", broken)
    assert I.load_injuries(pd.DataFrame(), refresh_current=True, verbose=False).empty      # never loaded: carries on
    pd.DataFrame({"game_id": ["g"]}).to_csv(tmp_path / "injury_groups_2026.csv", index=False)
    with pytest.raises(G.BuildStop):
        I.load_injuries(pd.DataFrame(), refresh_current=True, verbose=False)
    assert len(I.load_injuries(pd.DataFrame(), refresh_current=False, verbose=False)) == 1  # offline: the saved copy


def test_college_keeps_the_last_player_board_when_the_download_fails():
    from cfbmodel import pipeline as CP
    from nflmodel import fetchguard as G
    stop = G.BuildStop("college player data could not be downloaded after 3 tries (HTTP Error 500)")
    prev = {"meta": {"generated": "2026-12-02 14:48 UTC"}, "players": {"players": [{"name": "A"}], "teams": []}}
    board, as_of = CP.carry_players(prev, stop)
    assert board is prev["players"] and as_of == "2026-12-02 14:48 UTC"
    # a second failed build in a row keeps the time of the last fresh player data, not of the stale build
    prev2 = {"meta": {"generated": "2026-12-02 18:00 UTC", "players_as_of": as_of}, "players": board}
    assert CP.carry_players(prev2, stop)[1] == "2026-12-02 14:48 UTC"
    for nothing in ({}, {"players": None}, {"players": {"players": []}}):          # nothing to keep: the build stops
        with pytest.raises(G.BuildStop):
            CP.carry_players(nothing, stop)
