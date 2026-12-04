"""Version C of the NFL win chance (config.NFL_WIN_ADJ, Dec 3, 2026). Off since fix D4 (Dec 4, 2026; waiting):
the tests switch it on where they test what it does."""
import numpy as np
import pandas as pd

from nflmodel import bets as B, config as C


def _df(final=False, ml=True):
    return pd.DataFrame({"spread_line": [3.0], "total_line": [44.0], "proj_margin": [6.0], "proj_total": [44.0], "model_margin": [7.0], "model_total": [44.0],
                         "home_spread_odds": [-110.0], "away_spread_odds": [-110.0], "over_odds": [-110.0],
                         "under_odds": [-110.0], "home_moneyline": [-160.0 if ml else np.nan],
                         "away_moneyline": [135.0 if ml else np.nan], "final_week": [final]})


def _dist(season):
    from nflmodel import distributions as D
    return {"margin": np.ones(len(D.MARGINS)), "total": np.ones(len(D.TOTALS)), "sd_margin": 13.0,
            "sd_total": 13.0, "sd_win": 13.0, "win_adj": B.win_adj_weights(season)}


def test_off_on_the_board():
    assert C.NFL_WIN_ADJ is False and B.win_adj_weights(2026) is None


def test_weights_walk_forward_and_switch(monkeypatch):
    monkeypatch.setattr(C, "NFL_WIN_ADJ", True)
    assert B.win_adj_weights(2013) is None
    assert B.win_adj_weights(2026) == C.WIN_ADJ_WEIGHTS[2026]
    assert B.win_adj_weights(2027) == C.WIN_ADJ_WEIGHTS[2026]     # until the refit
    monkeypatch.setattr(C, "NFL_WIN_ADJ", False)
    assert B.win_adj_weights(2026) is None


def test_applies_to_proj_only_and_not_final_week(monkeypatch):
    monkeypatch.setattr(C, "NFL_WIN_ADJ", True)
    d = _dist(2026)
    off = dict(d, win_adj=None)
    base = B.curves(_df(), off, "proj")["h_win"][0]
    adj = B.curves(_df(), d, "proj")["h_win"][0]
    assert adj != base and abs(adj - base) < 0.05              # nudged, toward the market's ~0.60
    fair = B.curves(_df(), d, "line")["h_win"][0]
    assert abs(adj - fair) < abs(base - fair)
    assert B.curves(_df(), d, "model")["h_win"][0] == B.curves(_df(), off, "model")["h_win"][0]
    assert B.curves(_df(final=True), d, "proj")["h_win"][0] == B.curves(_df(final=True), off, "proj")["h_win"][0]
    assert B.curves(_df(ml=False), d, "proj")["h_win"][0] == B.curves(_df(ml=False), off, "proj")["h_win"][0]
    cv = B.curves(_df(), d, "proj")
    assert abs(cv["h_win"][0] + cv["a_win"][0] + cv["tie"][0] - 1) < 1e-12
