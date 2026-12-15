"""Fix H16 (review F-20, Dec 15, 2026): downloads that used to swallow their own failure now reach
fetchguard (or retry), so a failed or empty download never overwrites a good saved file."""
import http.client
import json
import importlib.util
from pathlib import Path

import pandas as pd
import pytest


# ---- NFL injuries (nflmodel/players._avail_season) ------------------------------------------------

def _nfl_setup(tmp_path, monkeypatch, saved_reports: bool):
    from nflmodel import config as C, players as PL
    monkeypatch.setattr(C, "RAW", tmp_path / "raw")
    monkeypatch.setattr(C, "CACHE", tmp_path / "cache")
    (tmp_path / "raw").mkdir()
    (tmp_path / "cache").mkdir()
    season = PL.current_season()
    pd.DataFrame({"team": ["DET"], "week": [1], "gsis_id": ["p1"], "status": ["ACT"], "position": ["WR"],
                  "game_type": ["REG"]}).to_parquet(tmp_path / "raw" / f"roster_weekly_{season}.parquet")
    pd.DataFrame({"season": [season], "team": ["DET"], "week": [1], "player_id": ["p1"], "position": ["WR"],
                  "status": ["ACT"], "report": ["Out" if saved_reports else None], "active": [0 if saved_reports else 1]}
                 ).to_csv(tmp_path / "cache" / f"player_avail_{season}.csv", index=False)
    return PL, season


def test_a_failed_injuries_download_raises_when_the_season_has_reports(tmp_path, monkeypatch):
    PL, season = _nfl_setup(tmp_path, monkeypatch, saved_reports=True)
    before = (tmp_path / "cache" / f"player_avail_{season}.csv").read_text()

    def fail(url, dest):
        raise OSError("HTTP Error 502: Bad Gateway")
    monkeypatch.setattr(PL, "_download", fail)
    with pytest.raises(PL.InjuriesFailed):
        PL._avail_season(season)
    monkeypatch.setattr(PL, "range", lambda a, b: [season], raising=False)     # only this season in the loop
    with pytest.raises(PL.InjuriesFailed):          # through load_availability: the saved file is not rewritten
        PL.load_availability(refresh_current=True, verbose=False)
    assert (tmp_path / "cache" / f"player_avail_{season}.csv").read_text() == before


def test_a_failed_injuries_download_still_falls_back_before_any_reports(tmp_path, monkeypatch):
    PL, season = _nfl_setup(tmp_path, monkeypatch, saved_reports=False)
    monkeypatch.setattr(PL, "_download", lambda url, dest: (_ for _ in ()).throw(OSError("HTTP Error 404")))
    r = PL._avail_season(season)                    # the season's first builds: carry on as before
    assert r["report"].isna().all() and r["active"].tolist() == [1]


def test_an_empty_injuries_file_raises_when_the_season_has_reports(tmp_path, monkeypatch):
    PL, season = _nfl_setup(tmp_path, monkeypatch, saved_reports=True)
    pd.DataFrame({"team": pd.Series(dtype=str), "week": pd.Series(dtype=int), "gsis_id": pd.Series(dtype=str),
                  "report_status": pd.Series(dtype=str)}).to_parquet(tmp_path / "raw" / f"injuries_{season}.parquet")
    with pytest.raises(PL.InjuriesFailed):
        PL._avail_season(season)
    assert not (tmp_path / "raw" / f"injuries_{season}.parquet").exists()      # the next try downloads again


def test_the_live_build_stops_on_it(tmp_path, monkeypatch):
    from nflmodel import fetchguard as G
    PL, season = _nfl_setup(tmp_path, monkeypatch, saved_reports=True)
    monkeypatch.setattr(PL, "_download", lambda url, dest: (_ for _ in ()).throw(OSError("HTTP Error 502")))
    with pytest.raises(G.BuildStop):
        G.guarded(lambda: PL._avail_season(season), "player data", True, wait=0, sleep=lambda s: None, say=lambda *_: None)


# ---- College schedule and lines (cfbmodel/data.reduce_games) -------------------------------------

def test_college_schedule_failure_raises_only_when_strict():
    from cfbmodel import data as D
    s = pd.DataFrame({"game_id": [1]})

    def boom():
        raise OSError("HTTP Error 500")
    with pytest.raises(D.SourceFailed):
        D._add_scheduled(s, 2026, strict=True, fetch=boom)
    with pytest.raises(D.SourceFailed):                                         # an empty file is a failure too
        D._add_scheduled(s, 2026, strict=True, fetch=lambda: pd.DataFrame())
    assert D._add_scheduled(s, 2026, strict=False, fetch=boom) is s            # no saved season yet: as before


def test_college_lines_failure_raises_when_saved_games_have_lines(monkeypatch):
    from cfbmodel import data as D
    sched = pd.DataFrame({"game_id": [1], "week": [1], "season_type": [2], "game_date": ["2026-09-01T00:00Z"],
                          "home_id": [10], "away_id": [20], "neutral_site": [False], "conference_competition": [True],
                          "home_score": [21], "away_score": [14], "venue": ["X"], "status": ["STATUS_FINAL"]})
    teams = pd.DataFrame({"team_id": [10, 20], "classification": ["fbs", "fbs"], "school": ["A", "B"],
                          "latitude": [1.0, 2.0], "longitude": [1.0, 2.0], "dome": [False, False], "timezone": ["x", "x"]})

    def get(name, season):
        if name == "schedule":
            return sched
        if name == "teams":
            return teams
        raise OSError("HTTP Error 503")                                          # the lines file fails
    monkeypatch.setattr(D, "_get", get)
    monkeypatch.setattr(D, "_add_scheduled", lambda s, season, strict=False, fetch=None: s)
    saved = pd.DataFrame({"game_id": [1], "spread_line": [3.5]})
    with pytest.raises(D.SourceFailed):
        D.reduce_games(2026, saved=saved)
    g = D.reduce_games(2026, saved=pd.DataFrame({"game_id": [1], "spread_line": [None]}))   # never had lines: as before
    assert g["spread_line"].isna().all()
    g = D.reduce_games(2026)                                                     # not a live refresh: as before
    assert len(g) == 1


# ---- Odds API: a cut-off or garbled response is retried, then an ApiError -------------------------

class _Resp:
    def __init__(self, body):
        self.body, self.headers = body, {"x-requests-last": "1", "x-requests-remaining": "100"}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


@pytest.mark.parametrize("bad", [http.client.IncompleteRead(b"[{"), b"<html>bad gateway</html>"])
def test_odds_api_retries_a_cut_off_or_garbled_response(monkeypatch, bad):
    from nflmodel import oddsapi as OA
    monkeypatch.setattr(OA.time, "sleep", lambda s: None)
    calls = []

    def opener(req, timeout=30):
        calls.append(1)
        return _Resp(bad if len(calls) < 3 else json.dumps([{"id": "e1"}]).encode())
    c = OA.Client(key="k", opener=opener)
    body, _ = c._fetch("https://x", "events")
    assert body == [{"id": "e1"}] and len(calls) == 3
    calls.clear()
    c = OA.Client(key="k", opener=lambda req, timeout=30: _Resp(bad))
    with pytest.raises(OA.ApiError):
        c._fetch("https://x", "events")


# ---- Watchdog: one check's API error doesn't stop the others --------------------------------------

def test_watchdog_carries_on_after_a_check_fails(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("watchdog_h16", Path(__file__).resolve().parent.parent / "scripts" / "watchdog.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    seen = []

    def check(name, *a, **k):
        seen.append(name)
        if name.startswith("Market"):
            raise OSError("HTTP Error 502: Bad Gateway")
        return False
    monkeypatch.setattr(W, "check", check)
    failed = []
    assert W.safe_check(failed, "Market lines", "market.yml") is False
    assert W.safe_check(failed, "College availability", "cfb-availability.yml") is False
    assert seen == ["Market lines", "College availability"] and failed == ["Market lines"]
