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
