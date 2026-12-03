"""The Dec 3, 2026 small fixes from the outside review (football F-01, F-03, F-05, F-15 to F-18, F-27)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nflmodel import data as D, fetchguard, odds as O

ROOT = Path(__file__).resolve().parents[1]


def test_vig_removal_gives_no_answer_when_a_side_is_missing():
    a, b = O.no_vig_power(-150.0, np.nan)
    assert np.isnan(a) and np.isnan(b)                      # it gave the side that was there about 90%
    a, b = O.no_vig_power(-150.0, 130.0)
    assert abs(a + b - 1) < 1e-9 and 0.56 < a < 0.60        # two-sided quotes are unchanged
    arr = O.no_vig_power(np.array([-110.0, -150.0]), np.array([-110.0, np.nan]))[0]
    assert abs(arr[0] - 0.5) < 1e-9 and np.isnan(arr[1])


def test_a_download_cut_off_leaves_no_file(tmp_path, monkeypatch):
    class Cut(io.BytesIO):
        def __init__(self): super().__init__(b"x" * 10); self.n = 0
        def read(self, k=-1):
            self.n += 1
            if self.n > 1:
                raise ConnectionError("cut off")
            return super().read(5)
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(D.urllib.request, "urlopen", lambda req, timeout=0: Cut())
    dest = tmp_path / "f.parquet"
    with pytest.raises(ConnectionError):
        D._download("https://example.invalid/f", dest)
    assert not dest.exists() and list(tmp_path.iterdir()) == []       # no partial file for a retry to mistake for the real one
    dest.write_bytes(b"good")                                          # and a good earlier copy survives a failed refresh
    with pytest.raises(ConnectionError):
        D._download("https://example.invalid/f", dest)
    assert dest.read_bytes() == b"good"

    class Whole(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(D.urllib.request, "urlopen", lambda req, timeout=0: Whole(b"complete"))
    D._download("https://example.invalid/f", dest)
    assert dest.read_bytes() == b"complete" and [p.name for p in tmp_path.iterdir()] == ["f.parquet"]


def test_props_run_passes_the_season_number_to_the_recommended_list():
    src = (ROOT / "run_props.py").read_text()
    assert "update_props(int(ix['season']))" not in src and "max(int(w['season']) for w in ix['weeks'])" in src
    ix = json.loads((ROOT / "docs" / "props" / "index.json").read_text())
    assert isinstance(ix["season"], dict) and max(int(w["season"]) for w in ix["weeks"]) >= 2026


def test_a_moneyline_has_no_closing_line_and_spreads_and_totals_keep_theirs():
    from nflmodel import ledger as L
    close = {"spread_line": 3.0, "home_spread_odds": -110, "away_spread_odds": -110, "total_line": 44.5, "over_odds": -110, "under_odds": -110,
             "home_moneyline": -160, "away_moneyline": 140}

    class Curve:
        def __call__(self, df): return df
    import nflmodel.bets as B
    old = B._side_prob
    B._side_prob = lambda cv, i, mk, side, line: (0.5, 0.0)
    try:
        row = lambda mk, side, line: pd.Series({"data_id": "g", "market": mk, "side": side, "line": line, "odds_net": -110.0, "anchor_spread": 3.0, "anchor_total": 44.5})
        assert L._clv(row("Moneyline", "home", np.nan), close, Curve())["close_line"] is None
        assert L._clv(row("Spread", "home", -3.0), close, Curve())["close_line"] == 3.0
        assert L._clv(row("Total", "over", 44.5), close, Curve())["close_line"] == 44.5
    finally:
        B._side_prob = old
    for f in ("site/template.html", "site/cfb-template.html"):
        assert 'r.close_line == null || r.market === "Moneyline" ? ""' in (ROOT / f).read_text()


def test_archived_kalshi_bets_are_valued_after_the_fee():
    src = (ROOT / "nflmodel" / "archive.py").read_text()
    assert "best_odds_net" in src and 'O.kalshi_effective_odds(b["best_odds"])' in src
    assert float(O.kalshi_effective_odds(-150)) < -150 and float(O.kalshi_effective_odds(150)) < 150


def test_failed_role_data_stops_a_live_build_once_it_has_worked(monkeypatch):
    from nflmodel import roles as R
    calls = []
    def boom(games, refresh_current=False, verbose=True, first=2012):
        calls.append(1)
        raise OSError("HTTP 500")
    monkeypatch.setattr(R, "load_all", boom)
    monkeypatch.setattr(R, "worked_this_season", lambda: True)
    with pytest.raises(fetchguard.BuildStop):
        R.load_guarded(None, verbose=False, tries=3, wait=0, sleep=lambda s: None, say=lambda m: None)
    assert len(calls) == 3
    monkeypatch.setattr(R, "worked_this_season", lambda: False)          # never loaded this season: the old "carry on without" path
    with pytest.raises(OSError):
        R.load_guarded(None, verbose=False, tries=2, wait=0, sleep=lambda s: None, say=lambda m: None)
    src = (ROOT / "nflmodel" / "pipeline.py").read_text()
    assert "roles.load_guarded(games, verbose=False) if refresh" in src


def test_playoff_games_are_read_in_the_order_they_were_played():
    """cfbmodel.extra.defenders_missing: every postseason game shares one `order`, so kickoff breaks
    the tie. A team's home final used to sort ahead of its earlier away semifinal."""
    from cfbmodel import config as C, extra as X
    order = 2024 * 100 + C.POSTSEASON_WEEK
    games = pd.DataFrame([
        {"game_id": 0, "season": 2024, "order": 202411, "kickoff": "2024-11-23T20:00Z", "home_id": 10, "away_id": 50, "home_team": "A", "away_team": "E", "played": True},
        {"game_id": 1, "season": 2024, "order": 202412, "kickoff": "2024-11-30T20:00Z", "home_id": 10, "away_id": 20, "home_team": "A", "away_team": "B", "played": True},
        {"game_id": 3, "season": 2024, "order": order, "kickoff": "2025-01-20T00:30Z", "home_id": 10, "away_id": 30, "home_team": "A", "away_team": "C", "played": True},
        {"game_id": 2, "season": 2024, "order": order, "kickoff": "2025-01-02T00:45Z", "home_id": 40, "away_id": 10, "home_team": "D", "away_team": "A", "played": True}])
    games["kickoff"] = pd.to_datetime(games["kickoff"], utc=True)
    # A's core defender (player 1) plays both regular-season games and the final, and sits the semifinal
    box = pd.DataFrame([{"game_id": g, "team_id": 10, "player_id": p, "pr": 1.0, "cov": 1.0, "tk": 5.0} for g, ps in ((0, (1, 2)), (1, (1, 2)), (2, (2,)), (3, (1, 2))) for p in ps])
    out = X.defenders_missing(games, box)
    a = out[out.team == "A"].set_index("game_id")
    # the semifinal (game 2) reads the regular-season game, where nobody was missing; the final reads the semifinal, where he was
    assert a.loc[2, "miss_deftk"] == 0 and a.loc[3, "miss_deftk"] > 0


def test_opening_line_backtest_does_not_know_the_game_day_wind():
    """The blind frame hides the recorded wind, and a frame with no wind at all reads every outdoor
    game at the usual 8 mph with wind_known 0 (it used to come out blank, which emptied the table)."""
    src = (ROOT / "nflmodel" / "pipeline.py").read_text()
    assert "blind = games.assign(home_qb_id=np.nan, away_qb_id=np.nan, wind=np.nan)" in src
    fx = (ROOT / "nflmodel" / "features_ext.py").read_text()
    assert 'df["wind"] = wind.fillna(8.0 if pd.isna(med) else med)' in fx
    wind = pd.Series([np.nan, np.nan, 0.0])                      # two outdoor games with no wind, one indoor
    outdoor, played = pd.Series([True, True, False]), pd.Series([True, False, True])
    w = wind.where(outdoor, 0.0)
    med = w[outdoor & played].median()
    out = w.fillna(8.0 if pd.isna(med) else med)
    assert list(out) == [8.0, 8.0, 0.0] and int((outdoor & wind.notna()).sum()) == 0
