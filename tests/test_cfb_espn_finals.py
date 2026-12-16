"""Fix G3 (Dec 11, 2026): late college finals from ESPN's scoreboard, for grading only."""
import datetime as dt

import numpy as np
import pandas as pd

from cfbmodel import espnfinal as E

NOW = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.timezone.utc)


def _games():
    return pd.DataFrame({
        "game_id": [1, 2, 3, 4, 5],
        "season": 2026,
        # 1: late, no final   2: late, frame home/away the other way round to ESPN   3: too recent
        # 4: already final from cfbfastR   5: late, but ESPN's teams don't match
        "kickoff": pd.to_datetime(["2026-12-05T17:00Z", "2026-12-06T01:00Z", "2026-12-07T20:00Z",
                                   "2026-12-05T20:00Z", "2026-12-05T21:00Z"], utc=True),
        "home_id": [10, 20, 30, 40, 50], "away_id": [11, 21, 31, 41, 51],
        "home_score": [np.nan, np.nan, np.nan, 28, np.nan], "away_score": [np.nan, np.nan, np.nan, 17, np.nan],
        "played": [False, False, False, True, False],
    })


def _ev(gid, hid, aid, hs, as_, done=True, h1=(10, 7)):
    ls = lambda a, b: [{"period": 1, "value": a}, {"period": 2, "value": b}, {"period": 3, "value": 0}]
    return {"id": str(gid), "competitions": [{
        "status": {"type": {"completed": done}},
        "competitors": [
            {"homeAway": "home", "team": {"id": str(hid)}, "score": str(hs), "linescores": ls(h1[0], 0)},
            {"homeAway": "away", "team": {"id": str(aid)}, "score": str(as_), "linescores": ls(h1[1], 0)}]}]}


def _fetcher(events):
    def f(dates):
        assert all(len(d) == 8 for d in dates)
        return [x for x in (E.parse_event(e) for e in events) if x]
    return f


def test_fill_late_games_only_and_orients_by_team(tmp_path):
    g = _games()
    events = [_ev(1, 10, 11, 31, 34),
              _ev(2, 21, 20, 21, 31, h1=(14, 3)),      # ESPN lists the frame's away team (21) at home
              _ev(3, 30, 31, 7, 3),                    # too recent: not asked for, not used
              _ev(4, 40, 41, 99, 0),                   # cfbfastR already has a final: not touched
              _ev(5, 77, 78, 10, 9)]                   # teams don't match
    out, halves = E.fill(g, now=NOW, fetcher=_fetcher(events), log=tmp_path / "f.csv")
    o = out.set_index("game_id")
    assert (o.loc[1, "home_score"], o.loc[1, "away_score"], bool(o.loc[1, "played"])) == (31, 34, True)
    assert (o.loc[2, "home_score"], o.loc[2, "away_score"]) == (31, 21)          # turned to the frame's home team
    assert halves["2"] == (3, 14)
    assert np.isnan(o.loc[3, "home_score"]) and not o.loc[3, "played"]
    assert (o.loc[4, "home_score"], o.loc[4, "away_score"]) == (28, 17)
    assert np.isnan(o.loc[5, "home_score"])
    assert g["home_score"].isna().sum() == 4                                      # the input frame is unchanged
    log = pd.read_csv(tmp_path / "f.csv")
    assert sorted(log.game_id) == [1, 2] and set(log.source) == {"espn"}


def test_not_final_and_fetch_failure_change_nothing(tmp_path):
    g = _games()
    out, _ = E.fill(g, now=NOW, fetcher=_fetcher([_ev(1, 10, 11, 3, 0, done=False)]), log=tmp_path / "f.csv")
    assert out["home_score"].isna().sum() == 4
    def boom(dates):
        raise OSError("offline")
    out, h = E.fill(g, now=NOW, fetcher=boom, log=tmp_path / "f.csv")
    assert out["home_score"].isna().sum() == 4 and h == {}
    assert not (tmp_path / "f.csv").exists()


def test_log_appends_each_game_once(tmp_path):
    g = _games()
    f = _fetcher([_ev(1, 10, 11, 31, 34)])
    E.fill(g, now=NOW, fetcher=f, log=tmp_path / "f.csv")
    E.fill(g, now=NOW, fetcher=f, log=tmp_path / "f.csv")
    assert len(pd.read_csv(tmp_path / "f.csv")) == 1


def test_check_flags_a_later_cfbfastr_final_that_differs(tmp_path):
    g = _games()
    E.fill(g, now=NOW, fetcher=_fetcher([_ev(1, 10, 11, 31, 34), _ev(2, 21, 20, 21, 31)]), log=tmp_path / "f.csv")
    later = g.copy()
    later.loc[later.game_id == 1, ["home_score", "away_score"]] = [31, 34]     # cfbfastR agrees
    later.loc[later.game_id == 2, ["home_score", "away_score"]] = [31, 24]     # cfbfastR differs
    assert E.check(later, tmp_path / "f.csv") == [{"game_id": 2, "espn": [31, 21], "cfbfastR": [31, 24]}]
