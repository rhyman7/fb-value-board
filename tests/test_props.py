"""Player props: distributions, line settlement, vig removal, pricing, the log."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import odds as O, propdist as D, propmarket as PM, proplog as PLOG, props as P  # noqa: E402
from nflmodel.propdist import CountFit, YardsFit  # noqa: E402


# ---- distributions ---------------------------------------------------------------

def test_count_pmf_sums_to_one_and_keeps_the_mean():
    mu = np.array([0.4, 3.0, 9.0, 33.0])
    pmf = D.count_pmf(mu, alpha=np.array([0.5, 0.2, 0.1, 0.04]), q=0.05, f=0.3, kmax=120)
    assert np.allclose(pmf.sum(1), 1)
    assert np.allclose((pmf * np.arange(121)).sum(1), mu, rtol=1e-3)


def test_poisson_limit():
    pmf = D.count_pmf(np.array([1.3]), 0.0, 0.0, 0.3, 30)[0]
    from scipy import stats
    assert np.allclose(pmf[:10], stats.poisson.pmf(np.arange(10), 1.3), atol=1e-9)


def test_compound_yards_mean_and_zero_mass():
    mu_v, ypp, k1 = np.array([4.0]), np.array([11.0]), np.array([0.8])
    vol = D.count_pmf(mu_v, 0.15, 0.03, 0.2, 30)
    x = np.arange(0, 400)[None, :] + 0.5
    F = D.compound_cdf(vol, ypp, k1, x)[0]
    assert np.all(np.diff(F) >= -1e-12)
    pmf = np.diff(np.r_[0.0, F])
    assert abs((pmf * np.arange(400)).sum() - 44.0) < 1.0           # mean = volume x yards per play
    assert F[0] >= vol[0, 0]                                         # zero plays is zero yards


def test_half_point_lines_never_push_and_whole_lines_do():
    fit = CountFit(a=np.log(0.2), b=0.0, c=0.0, q=0.0, f=0.3)
    m = P.PropModel()
    m.counts[("receptions", "WR")] = fit
    d = pd.DataFrame({"receptions_proj": [4.2, 4.2], "tgt_share": [0.2, 0.2]})
    over, push, under = m.probs(d, "receptions", "WR", np.array([4.5, 4.0]), calibrate=False)
    pmf = fit.pmf(np.array([4.2]), np.array([0.2]), 25)[0]
    assert push[0] == 0 and abs(push[1] - pmf[4]) < 1e-9
    assert abs(over[0] - pmf[5:].sum()) < 1e-9 and abs(over[1] - pmf[5:].sum()) < 1e-9
    assert np.allclose(over + push + under, 1)


def test_isotonic_is_monotone_and_bounded():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=5000)
    hit = (rng.uniform(size=5000) < 0.5 + 0.6 * (p - 0.5)).astype(float)   # overconfident predictions
    iso = D.Isotonic.fit(p, hit)
    q = iso(np.linspace(0, 1, 101))
    assert np.all(np.diff(q) >= -1e-12) and q.min() >= 0 and q.max() <= 1
    assert iso(0.9) < 0.9 and iso(0.1) > 0.1


# ---- vig removal ----------------------------------------------------------------

def test_power_method():
    a, b = O.no_vig_power(-110, -110)
    assert abs(a - 0.5) < 1e-6 and abs(a + b - 1) < 1e-9
    pa, pb = O.no_vig(-400, 300)
    wa, wb = O.no_vig_power(-400, 300)
    assert abs(wa + wb - 1) < 1e-9
    assert wb < pb                       # the power method takes more of the margin from the longshot


def test_one_sided_fair():
    half = 1 / ((1 + 0.08) / 2)          # decimal price of a fair 50% side with an 8% overround
    american = -100 / (half - 1) if half < 2 else (half - 1) * 100
    assert abs(float(O.one_sided_fair(american, 0.08, "power")) - 0.5) < 1e-3
    assert abs(float(O.one_sided_fair(200, 0.08, "proportional")) - (1 / 3) / 1.08) < 1e-9


# ---- pricing ----------------------------------------------------------------------

def _toy_model():
    m = P.PropModel()
    m.counts[("receptions", "WR")] = CountFit(a=np.log(0.1), b=0.0, c=0.0, q=0.02, f=0.2)
    m.yards[("rec_yds", "WR")] = YardsFit(a=0.0, b=0.0, c=0.0)
    return m


def _toy_board():
    return pd.DataFrame([{
        "player_id": "00-1", "name": "A.J. Brown Jr.", "pos": "WR", "group": "WR", "team": "PHI", "opp": "DAL",
        "game_id": "2026_09_DAL_PHI", "week": 9, "status": None, "active": 1, "played": False, "started": np.nan,
        "receptions_proj": 6.0, "rec_yds_proj": 80.0, "tgt_share": 0.27, "car_share": 0.0, "att_share": 0.0,
        "tgt_share_hist": 0.26, "car_share_hist": 0.0, "games": 7.0}])


def _toy_odds(over_price=-110, under_price=-110, line=60.5, books=("draftkings", "fanduel")):
    rows = []
    for b in books:
        for side, pr in (("Over", over_price), ("Under", under_price)):
            rows.append({"event_id": "e1", "commence": "2026-11-01T18:00:00Z", "home_name": "Philadelphia Eagles",
                         "away_name": "Dallas Cowboys", "book": b, "market": "player_reception_yds", "updated": "",
                         "player": "AJ Brown", "side": side.lower(), "line": line, "price": float(pr)})
    return pd.DataFrame(rows)


def test_names_match_across_punctuation_and_suffixes():
    assert PM.norm_name("A.J. Brown Jr.") == PM.norm_name("AJ Brown")
    o = PM.match(_toy_odds(), _toy_board(), [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    assert (o["player_id"] == "00-1").all()


def test_price_flags_a_clear_edge_and_sizes_the_stake(monkeypatch):
    monkeypatch.setattr(PM, "FLAGS_ON", True)
    board = _toy_board()
    o = PM.match(_toy_odds(line=60.5), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    cons = PM.consensus(o)
    assert abs(cons.loc[0, "fair_power"] - 0.5) < 1e-6 and cons.loc[0, "n_books"] == 2
    b = PM.price(cons, board, _toy_model())
    over = b[b.side == "over"].iloc[0]
    assert over["our_p"] > 0.55 and over["flagged"]                # projection 80 against a 60.5 line
    assert 0 < over["stake"] <= PM.MAX_STAKE_BET
    under = b[b.side == "under"].iloc[0]
    assert not under["flagged"] and under["stake"] == 0
    ev = over["our_p"] * (O.american_to_decimal(-110) - 1) - (1 - over["our_p"])
    assert abs(over["ev"] - ev) < 1e-9


def test_paused_flags_price_everything_and_flag_nothing():
    board = _toy_board()
    o = PM.match(_toy_odds(line=60.5), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    b = PM.price(PM.consensus(o), board, _toy_model())
    assert len(b) == 2 and not b["flagged"].any() and (b["stake"] == 0).all()
    assert b["why_not"].str.contains("paused").all()


def test_unclear_role_and_thin_markets_are_not_flagged():
    board = _toy_board().assign(status="Questionable")
    o = PM.match(_toy_odds(), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    b = PM.price(PM.consensus(o), board, _toy_model())
    assert not b["flagged"].any() and "role" in b.loc[b.side == "over", "why_not"].iloc[0]
    board = _toy_board()
    o = PM.match(_toy_odds(books=("betmgm",)), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    b = PM.price(PM.consensus(o), board, _toy_model())
    assert "liquidity" in b.loc[b.side == "over", "why_not"].iloc[0]


def test_game_cap():
    b = pd.DataFrame({"edge": [0.1] * 6, "ev": [0.1] * 6, "n_books": [3] * 6, "sharp": [True] * 6, "hold": [0.05] * 6,
                      "price": [-110] * 6, "role_clear": [True] * 6, "kelly": [0.2] * 6, "game_id": ["g"] * 6})
    f = PM.flag(b)
    assert f["stake"].sum() <= PM.MAX_STAKE_GAME + 1e-9


# ---- the log ------------------------------------------------------------------------

def test_log_is_append_only_and_grades(tmp_path, monkeypatch):
    monkeypatch.setattr(PM, "FLAGS_ON", True)
    for name in ("LOG", "LOG_NEW", "RESULTS", "SNAPS", "WEEKLY", "SUMMARY"):
        monkeypatch.setattr(PLOG, name, tmp_path / Path(getattr(PLOG, name)).name)
    board = _toy_board()
    o = PM.match(_toy_odds(), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    b = PM.price(PM.consensus(o), board, _toy_model())
    b["event_id"] = "e1"
    PLOG.append_priced(b, "flag", 2026, 9)
    first = PLOG.log_text()
    close = b.assign(line=62.5, price=-120, fair=0.55)
    PLOG.append_priced(close, "close", 2026, 9)
    assert PLOG.log_text().startswith(first)                       # earlier rows untouched
    pg = pd.DataFrame({"game_id": ["2026_09_DAL_PHI"], "player_id": ["00-1"], "rec_yds": [77.0], "receptions": [6.0],
                       "rec_td": [0], "rush_td": [0]})
    av = pd.DataFrame({"season": [2026], "week": [9], "team": ["PHI"], "player_id": ["00-1"], "active": [1]})
    monkeypatch.setattr(PLOG, "outcomes", lambda seasons: (pg, av))
    assert PLOG.grade() == 2
    assert PLOG.grade() == 0                                       # nothing graded twice
    res = PLOG.read_results()
    log = PLOG.read_log()
    over = res.merge(log, on="row_id")
    over = over[over.side == "over"].iloc[0]
    assert over["result"] == "win" and over["clv_note"].startswith("line moved")
    s = PLOG.summarize()
    assert s["all"]["bets"] == 1 and s["all"]["record"] == "1-0-0"


def test_log_week_comes_from_the_game_not_the_board(tmp_path, monkeypatch):
    """Open item A12 (Dec 15, 2026): a game priced while the board is still on the week before is
    logged under its own week, graded against its own week's availability, and summarized there."""
    monkeypatch.setattr(PM, "FLAGS_ON", True)
    for name in ("LOG", "LOG_NEW", "RESULTS", "SNAPS", "WEEKLY", "SUMMARY"):
        monkeypatch.setattr(PLOG, name, tmp_path / Path(getattr(PLOG, name)).name)
    board = _toy_board()
    o = PM.match(_toy_odds(), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    b = PM.price(PM.consensus(o), board, _toy_model())
    b["event_id"] = "e1"
    PLOG.append_priced(b, "flag", 2026, 8)                         # the board is still on week 8
    assert set(PLOG.read_log()["week"]) == {9}
    assert PLOG.game_week("2026_09_DAL_PHI") == 9 and PLOG.game_week("odd", 3) == 3
    pg = pd.DataFrame({"game_id": ["2026_09_DAL_PHI"], "player_id": ["00-1"], "rec_yds": [77.0], "receptions": [6.0],
                       "rec_td": [0], "rush_td": [0]})
    # active in week 9 only: a row carrying week 8 used to look him up there and void him
    av = pd.DataFrame({"season": [2026], "week": [9], "team": ["PHI"], "player_id": ["00-1"], "active": [1]})
    monkeypatch.setattr(PLOG, "outcomes", lambda seasons: (pg, av))
    st = PLOG.Settle([2026])
    assert st.status("2026_09_DAL_PHI", "00-1", 2026, 8, ["PHI"]) == "box"
    # no box line: active in week 9 goes on to the snap check, never straight to void
    monkeypatch.setattr(PLOG, "outcomes", lambda seasons: (pg.assign(player_id="00-9"), av))
    monkeypatch.setattr(PLOG, "snap_info", lambda seasons: (set(), set(), set()))
    monkeypatch.setattr(PLOG, "no_stats_status", lambda r, snaps, now=None: "zero")
    assert PLOG.Settle([2026]).status("2026_09_DAL_PHI", "00-1", 2026, 8, ["PHI"]) == "zero"
    monkeypatch.setattr(PLOG, "outcomes", lambda seasons: (pg, av))
    assert PLOG.grade() == 2
    assert [w["week"] for w in PLOG.summarize()["weeks"]] == [9]


# ---- the fitted parameters ------------------------------------------------------

PARAMS = Path(__file__).resolve().parent.parent / "data" / "prop_params.json"


@pytest.mark.skipif(not PARAMS.exists(), reason="no fitted prop parameters yet")
def test_saved_parameters_load_and_give_sane_probabilities():
    m = P.PropModel.load(PARAMS)
    for stat, s in P.SPECS.items():
        for g in s.groups:
            if (stat, g) not in m.counts and (stat, g) not in m.yards:
                continue
            mu = {"receptions": 4, "rec_yds": 55, "carries": 14, "rush_yds": 60, "pass_att": 34, "completions": 22,
                  "pass_yds": 240, "pass_td": 1.6, "ints": 0.8, "anytime_td": 0.4}[stat]
            d = pd.DataFrame({c: [mu / len(s.proj)] for c in s.proj})
            for c in ("tgt_share", "car_share", "att_share"):
                d[c] = 0.2
            if s.vol:
                d[SPECS_PROJ(s.vol)] = {"receptions": 4.5, "carries": 14, "completions": 22}[s.vol]
            over, push, under = m.probs(d, stat, g, np.array([np.floor(mu) + 0.5]))
            assert 0.02 < over[0] < 0.98 and push[0] == 0


def SPECS_PROJ(stat):
    return P.SPECS[stat].proj[0]


@pytest.mark.skipif(not PARAMS.exists(), reason="no fitted prop parameters yet")
def test_dry_run_on_this_weeks_board(tmp_path, monkeypatch, capsys):
    """run_props.py flag against saved odds for a real upcoming game on the board."""
    import run_props
    _, players, games, season, week = run_props.load_board()
    wr = players[(players["group"] == "WR") & (players["rec_yds_proj"] > 40)] if len(players) else players
    if wr.empty:
        pytest.skip("no upcoming receivers on the board (offseason)")
    r = wr.iloc[0]
    g = next(x for x in games if x["id"] == r["game_id"])
    kick = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ev = {"id": "evt1", "commence_time": kick, "home_team": g["home_name"], "away_team": g["away_name"]}
    line = float(np.floor(r["rec_yds_proj"]) + 0.5)
    outcomes = [{"name": n, "description": r["name"], "price": -110, "point": line} for n in ("Over", "Under")]
    body = dict(ev, bookmakers=[{"key": k, "markets": [{"key": "player_reception_yds", "last_update": kick, "outcomes": outcomes}]}
                                for k in ("draftkings", "fanduel")])
    (tmp_path / "events.json").write_text(json.dumps([ev]))
    (tmp_path / "event_evt1.json").write_text(json.dumps(body))
    for name in ("LOG", "LOG_NEW", "RESULTS", "SNAPS"):
        monkeypatch.setattr(PLOG, name, tmp_path / Path(getattr(PLOG, name)).name)
    run_props.cmd_flag(run_props.Fixture(tmp_path), log_it=True)
    log = PLOG.read_log()
    assert len(log) == 2 and set(log["side"]) == {"over", "under"}
    assert abs(log["our_p"].sum() + log["our_push"].iloc[0] - 1) < 1e-6
    assert abs(log["fair"].sum() - 1) < 1e-6


# ---- no look-ahead -----------------------------------------------------------------

def test_no_look_ahead_in_probabilities_or_history():
    """Nothing used for a game may come from after its kickoff: the probabilities depend only
    on pre-game projection columns, and the recent-games baseline only on earlier games."""
    m = _toy_model()
    d = _toy_board().assign(rec_yds=12.0, receptions=1.0)
    a = m.probs(d, "rec_yds", "WR", np.array([60.5]), calibrate=False)
    b = m.probs(d.assign(rec_yds=150.0, receptions=11.0), "rec_yds", "WR", np.array([60.5]), calibrate=False)
    assert np.allclose(np.r_[a], np.r_[b])                         # the outcome changes nothing
    h = pd.DataFrame({"player_id": ["p"] * 4, "game_id": list("abcd"), "t": [1, 2, 3, 4], "played": True,
                      "active": 1, "started": 1, "rec_yds": [10.0, 20.0, 30.0, 40.0]})
    lags = P.recent_history(h, "rec_yds").set_index("game_id")
    assert np.isnan(lags.loc["a", "lag1"])                         # first game: no history
    assert lags.loc["c", "lag1"] == 20.0 and lags.loc["c", "lag2"] == 10.0 and np.isnan(lags.loc["c", "lag3"])


def test_games_already_started_are_never_priced(tmp_path, monkeypatch):
    import run_props
    past = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (tmp_path / "events.json").write_text(json.dumps([{"id": "old", "commence_time": past, "home_team": "x", "away_team": "y"}]))
    called = []

    class F(run_props.Fixture):
        def event_odds(self, *a, **k):
            called.append(a)
            return {}
    for name in ("LOG", "LOG_NEW", "RESULTS", "SNAPS"):
        monkeypatch.setattr(PLOG, name, tmp_path / Path(getattr(PLOG, name)).name)
    if P.PropModel.load() is None:
        pytest.skip("no fitted prop parameters yet")
    run_props.cmd_flag(F(tmp_path), log_it=False)
    run_props.cmd_close(F(tmp_path), log_it=False)
    assert not called


# ---- same-game combinations --------------------------------------------------------

def test_bivariate_normal_matches_scipy():
    from scipy import stats
    from nflmodel import propsim as S
    for a, b, r in [(0.3, -0.2, 0.4), (-1.0, 0.5, -0.3), (1.2, 1.5, 0.8)]:
        ref = stats.multivariate_normal([0, 0], [[1, r], [r, 1]]).cdf([-a, -b])
        assert abs(float(S.bvn_upper(np.array([a]), np.array([b]), r)[0]) - ref) < 1e-6


def test_combo_keeps_each_leg_and_raises_the_joint_chance():
    from nflmodel import propsim as S
    m = _toy_model()
    m.meta["correlation"] = {"pairs": {"self|rec_yds|receptions": [0.7, 1000]}}
    pl = _toy_board()
    pl["role"] = "R1"
    out = S.combo_prob(pl, m, [(0, "rec_yds", 70.5, "over"), (0, "receptions", 5.5, "over")], n=60000)
    single = [float(m.probs(pl, s, "WR", np.array([l]))[0][0]) for s, l in (("rec_yds", 70.5), ("receptions", 5.5))]
    assert np.allclose(out["legs"], single)
    assert out["joint"] > out["independent"] + 0.05
    assert out["joint"] <= min(single) + 0.01
    opposite = S.combo_prob(pl, m, [(0, "rec_yds", 70.5, "over"), (0, "receptions", 5.5, "under")], n=60000)
    assert opposite["joint"] < opposite["independent"]


# ---- historical backfill -----------------------------------------------------------

def test_backfill_snapshot_times_budget_and_restart(tmp_path, monkeypatch):
    from nflmodel import propbackfill as B
    kick = pd.Timestamp("2025-09-07T17:00:00Z")
    assert B.flag_time(kick) == pd.Timestamp("2025-09-05T12:47:00Z")          # Friday: the first daily run under 3 days out
    sched = pd.DataFrame({"game_id": ["2025_01_DAL_PHI", "2025_01_KC_LAC"], "season": 2025, "week": 1,
                          "home_team": ["PHI", "LAC"], "away_team": ["DAL", "KC"], "kickoff": [kick, kick + pd.Timedelta(hours=3)]})
    monkeypatch.setattr(B, "schedule", lambda s: sched)
    monkeypatch.setattr(B, "HIST", tmp_path)

    class Fake:
        remaining, last_cost, used_this_run = 10000, 0, 0
        calls = []

        def historical_events(self, date, a, b):
            self.calls.append(("events", date))
            return [{"id": "e1", "home_team": "Philadelphia Eagles", "away_team": "Dallas Cowboys", "commence_time": "2025-09-07T17:00:00Z"},
                    {"id": "e2", "home_team": "Los Angeles Chargers", "away_team": "Kansas City Chiefs", "commence_time": "2025-09-07T20:00:00Z"}]

        def historical_event_odds(self, eid, markets, date):
            self.calls.append((eid, date))
            self.last_cost = 30
            return {"id": eid, "_snapshot": date, "bookmakers": [{"key": "draftkings", "markets": [{"key": "player_pass_yds",
                    "outcomes": [{"name": "Over", "description": "X", "price": -110, "point": 230.5}]}]}]}

    f = Fake()
    r = B.run(f, 2025, B.YARDAGE, max_credits=1 + 30 * 3, verbose=False)
    assert not r["complete"] and r["snapshots"] == 3 and r["spent"] == 91        # stops at the cap
    assert ("e1", "2025-09-07T16:50:00Z") in f.calls                              # close: ten minutes before kickoff
    r = B.run(f, 2025, B.YARDAGE, max_credits=100, verbose=False)
    assert r["complete"] and r["snapshots"] == 1                                  # restart fetches only what's missing
    assert len(B.load(2025, "close")) == 2 and set(B.load(2025, "flag")["game_id"]) == set(sched["game_id"])


def test_pregame_availability_ignores_the_weeks_news():
    """A pregame projection may not know this week's injury report or inactives: only the
    roster status the week before."""
    from nflmodel import players as PL
    avail = pd.DataFrame({"season": 2025, "week": [1, 2, 1, 2, 1, 2], "player_id": ["a", "a", "b", "b", "c", "c"],
                          "status": ["ACT", "INA", "ACT", "ACT", "RES", "ACT"]})
    rows = pd.DataFrame({"season": 2025, "week": 2, "player_id": ["a", "b", "c", "d"], "t": PL._t(2025, 2),
                         "status": ["INA", "ACT", "ACT", np.nan], "report": [None, "Out", None, None],
                         "active": [0, 0, 1, 1]})
    pre = PL.pregame_active(rows, avail)
    assert list(pre) == [1, 1, 0, 1]     # a: scratched on game day; b: ruled out late; c: on IR the week before; d: no listing


def test_alternate_ladder_rungs_are_priced_from_the_same_distribution():
    """A rung posted over-only (e.g. 40+ receiving yards at -400) gets our chance from the
    same distribution as the main line, and a fair price under the assumed ladder margin."""
    board = _toy_board()
    rows = []
    for b in ("draftkings", "fanduel"):
        for line, price in ((39.5, -400), (59.5, -150), (79.5, 120)):
            rows.append({"event_id": "e1", "commence": "", "home_name": "Philadelphia Eagles", "away_name": "Dallas Cowboys",
                         "book": b, "market": "player_reception_yds_alternate", "updated": "", "player": "AJ Brown",
                         "side": "over", "line": line, "price": float(price)})
    o = PM.match(pd.DataFrame(rows), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    b = PM.price(PM.consensus(o), board, _toy_model())
    assert set(b["line"]) == {39.5, 59.5, 79.5} and (b["side"] == "over").all() and b["one_sided"].all()
    main = PM.price(PM.consensus(PM.match(_toy_odds(line=59.5), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])), board, _toy_model())
    assert abs(b.loc[b.line == 59.5, "our_p"].iloc[0] - main.loc[main.side == "over", "our_p"].iloc[0]) < 1e-12
    p = b.sort_values("line")["our_p"].to_numpy()
    assert p[0] > p[1] > p[2]                        # lower rungs are likelier
    assert np.allclose(b["fair"], O.one_sided_fair(b["price"], PM.ALT_MARGIN, "power"))


# ---- the board's Props section ------------------------------------------------------

def test_board_week_files_from_the_log(tmp_path, monkeypatch):
    from nflmodel import propboard as PB
    monkeypatch.setattr(PM, "FLAGS_ON", True)
    for name in ("LOG", "LOG_NEW", "RESULTS", "SNAPS", "WEEKLY", "SUMMARY"):
        monkeypatch.setattr(PLOG, name, tmp_path / Path(getattr(PLOG, name)).name)
    board = _toy_board()
    games = [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}]
    b = PM.price(PM.consensus(PM.match(_toy_odds(line=60.5), board, games)), board, _toy_model())
    b["event_id"], b["commence"] = "e1", "2026-11-01T18:00:00Z"
    PLOG.append_priced(b.assign(flagged=False, stake=0.0), "open", 2026, 9)
    PLOG.append_priced(b, "flag", 2026, 9)
    PLOG.append_priced(b.assign(line=62.5), "close", 2026, 9)
    pg = pd.DataFrame({"game_id": ["2026_09_DAL_PHI"], "player_id": ["00-1"], "rec_yds": [77.0], "receptions": [6.0], "rec_td": [0], "rush_td": [0]})
    av = pd.DataFrame({"season": [2026], "week": [9], "team": ["PHI"], "player_id": ["00-1"], "active": [1]})
    monkeypatch.setattr(PLOG, "outcomes", lambda seasons: (pg, av))
    PLOG.grade()
    ix = PB.build(tmp_path / "props")
    assert [w["file"] for w in ix["weeks"]] == ["2026_w09.json"]
    wk = json.loads((tmp_path / "props" / "2026_w09.json").read_text())
    (p,) = [x for x in wk["props"] if x["s"] == "rec_yds"]
    assert p["snap"] == "flag" and p["L"] == 60.5 and p["cL"] == 62.5       # the pricing snapshot, with the close
    assert p["res"] == "win" and p["y"] == 77.0 and p["fl"] == "over"
    assert abs(p["po"] + p["pu"] + (p["pp"] or 0) - 1) < 1e-6
    assert wk["summary"]["moved_toward"] == 1.0 and wk["summary"]["flag_record"] == "1-0-0"


def test_board_files_are_strict_json(tmp_path):
    """The page's JSON.parse rejects NaN, so every missing value must be null."""
    from nflmodel import propboard as PB
    PB._dump(tmp_path / "x.json", {"a": float("nan"), "b": [np.nan, 1.5, pd.NaT], "c": {"d": np.float64("nan")}})
    assert json.loads((tmp_path / "x.json").read_text()) == {"a": None, "b": [None, 1.5, None], "c": {"d": None}}


def test_a_player_on_the_board_twice_is_priced_for_the_right_game():
    """This week's and next week's games can both be on the board."""
    b1 = _toy_board()
    b2 = b1.assign(game_id="2026_10_PHI_NYG", opp="NYG", rec_yds_proj=20.0)
    board = pd.concat([b1, b2], ignore_index=True)
    o = PM.match(_toy_odds(line=60.5), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    b = PM.price(PM.consensus(o), board, _toy_model())
    assert len(b) == 2 and (b["game_id"] == "2026_09_DAL_PHI").all() and b.loc[b.side == "over", "proj"].iloc[0] == 80.0


# ---- market-only tags (Oct 2026): book gaps and ladder gaps --------------------------

def _gap_odds():
    """DraftKings posts A.J. Brown's receiving yards at 60.5 (-110 / -110), FanDuel at 65.5
    (-105 / -115); DraftKings also posts a ladder: 59.5 at -150, 79.5 at +200."""
    G = {"event_id": "e1", "commence": "2026-11-01T18:00:00Z", "home_name": "Philadelphia Eagles", "away_name": "Dallas Cowboys",
         "updated": "", "player": "AJ Brown"}
    rows = [dict(G, book="draftkings", market="player_reception_yds", side="over", line=60.5, price=-110.0),
            dict(G, book="draftkings", market="player_reception_yds", side="under", line=60.5, price=-110.0),
            dict(G, book="fanduel", market="player_reception_yds", side="over", line=65.5, price=-105.0),
            dict(G, book="fanduel", market="player_reception_yds", side="under", line=65.5, price=-115.0),
            dict(G, book="draftkings", market="player_reception_yds_alternate", side="over", line=59.5, price=-150.0),
            dict(G, book="draftkings", market="player_reception_yds_alternate", side="over", line=79.5, price=200.0)]
    return pd.DataFrame(rows)


def test_book_gap_and_ladder_gap_tags():
    board = _toy_board()
    o = PM.match(_gap_odds(), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    b = PM.price(PM.consensus(o), board, _toy_model())
    main = b[~b["market"].str.endswith("_alternate")]
    assert (main["book_gap"] == "draftkings 60.5 / fanduel 65.5").all()
    assert (main["middle"] == 0).all()                                   # the under at FanDuel is -115
    take = main.set_index(["line", "side"])["take"].to_dict()
    assert take[(60.5, "over")] == "over" and take[(65.5, "under")] == "under"
    assert take[(60.5, "under")] == "" and take[(65.5, "over")] == ""
    assert main.set_index(["line", "side"])["tag_book"].to_dict()[(60.5, "over")] == "draftkings"
    # the rungs are measured against DraftKings's own main line, carried through the model
    rungs = b[b["market"].str.endswith("_alternate")].set_index("line")
    dk_main = O.no_vig_power(-110, -110)[0]
    p_main = main[(main.line == 60.5) & (main.side == "over")]["our_p"].iloc[0]
    for line, price in ((59.5, -150), (79.5, 200)):
        implied = dk_main + (rungs.loc[line, "our_p"] - p_main)
        assert abs(rungs.loc[line, "ladder_gap"] - (O.one_sided_fair(price, PM.ALT_MARGIN, "power") - implied)) < 1e-4   # rounded
    tagged = rungs[rungs["ladder_gap"].abs() > PM.LADDER_GAP]
    assert (tagged["tag_book"] == "draftkings").all() and (rungs[rungs["ladder_gap"].abs() <= PM.LADDER_GAP]["tag_book"] == "").all()
    assert all(t == ("over" if g < 0 else "") for t, g in zip(tagged["take"], tagged["ladder_gap"]))
    # a half-point apart on a yards prop is no gap; counts need only half a point
    o = PM.match(_toy_odds(line=60.5).assign(line=[60.5, 60.5, 61.0, 61.0]), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    assert (PM.price(PM.consensus(o), board, _toy_model())["book_gap"] == "").all()
    o = PM.match(_toy_odds(line=5.5).assign(market="player_receptions", line=[5.5, 5.5, 6.5, 6.5], price=[-110.0, -110.0, -105.0, -110.0]),
                 board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    c = PM.price(PM.consensus(o), board, _toy_model())
    assert (c["book_gap"] == "draftkings 5.5 / fanduel 6.5").all() and (c["middle"] == 1).all()   # over 5.5 at -110, under 6.5 at -110


def test_tags_go_to_their_own_log_and_old_headers_stay(tmp_path, monkeypatch):
    for name in ("LOG", "LOG_NEW", "LOG_TAGS", "RESULTS", "SNAPS", "WEEKLY", "SUMMARY"):
        monkeypatch.setattr(PLOG, name, tmp_path / Path(getattr(PLOG, name)).name)
    board = _toy_board()
    # a log created before the tags existed: its header has no tag columns
    old_cols = [c for c in PLOG.LOG_COLS if c not in PM.TAG_COLS]
    PLOG.LOG.write_text(",".join(old_cols) + "\n")
    o = PM.match(_gap_odds(), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    b = PM.price(PM.consensus(o), board, _toy_model())
    n = PLOG.append_priced(b, "flag", 2026, 9)
    log = PLOG.read_log()                                   # still reads: rows match the old header
    assert len(log) == n and list(log.columns) == old_cols
    tags = PLOG.read_tags()
    assert set(tags["row_id"]) <= set(log["row_id"]) and (tags["book_gap"] == "draftkings 60.5 / fanduel 65.5").sum() == 4
    assert set(tags.columns) == set(PLOG.TAG_COLS)
    # the Props files carry the tags
    from nflmodel import propboard
    rec = propboard.records(log, PLOG.read_results())
    assert (rec["book_gap"] == "draftkings 60.5 / fanduel 65.5").sum() == 2
    r = [propboard._rec(x) for x in rec.to_dict("records")]
    assert any(x["bg"] and x["take"] == "over" for x in r) and any(x["alt"] and x["tb"] == "draftkings" for x in r)
    propboard.build(tmp_path / "props")
    body = json.loads((tmp_path / "props" / "2026_w09.json").read_text())
    assert body["summary"]["book_gaps"] == 2 and body["summary"]["ladder_gaps"] >= 1


def test_api_client_retries_dropped_connections_and_gives_up(monkeypatch):
    """A reset connection or a 5xx is retried; a 4xx is not; after the last retry ApiError."""
    import io
    import urllib.error
    from nflmodel import oddsapi as OA
    monkeypatch.setattr(OA, "RETRY_WAITS", (0, 0))
    monkeypatch.setattr(OA, "_log_usage", lambda *a, **k: None)

    class Resp(io.BytesIO):
        headers = {"x-requests-last": "1", "x-requests-remaining": "99"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    calls = []

    def opener(answers):
        def _open(req, timeout=None):
            calls.append(req.full_url)
            a = answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return Resp(json.dumps(a).encode())
        return _open

    c = OA.Client("k", opener=opener([urllib.error.URLError(ConnectionResetError(104, "reset")), urllib.error.HTTPError("u", 503, "down", {}, None), [{"id": "e1"}]]))
    assert c.events() == [{"id": "e1"}] and c.remaining == 99 and len(calls) == 3
    c = OA.Client("k", opener=opener([urllib.error.HTTPError("u", 401, "bad key", {}, None)]))
    with pytest.raises(OA.ApiError, match="401"):
        c.events()
    c = OA.Client("k", opener=opener([TimeoutError("t")] * 3))
    with pytest.raises(OA.ApiError, match="after 2 retries"):
        c.events()
    assert all("apiKey=k" in u for u in calls)


def test_close_run_survives_an_api_outage(tmp_path, monkeypatch, capsys):
    """run_props close: the API down after every retry prints why and prices nothing."""
    import run_props as R
    from nflmodel import oddsapi as OA

    class Down:
        ready, used_this_run, remaining = True, 0, None

        def events(self):
            raise OA.ApiError("events: reset, after 3 retries")

    monkeypatch.setattr(R, "_setup", lambda: (pd.DataFrame(), [], 2026, 8, object()))
    monkeypatch.setattr(PLOG, "snapshots", lambda: pd.DataFrame(columns=["event_id", "kind", "rows"]))
    monkeypatch.setattr(PLOG, "read_log", lambda: pd.DataFrame())
    monkeypatch.setattr(PM, "fit_one_sided_margin", lambda log: 0.05)
    R.cmd_close(Down(), log_it=False)
    assert "not answering" in capsys.readouterr().out


def test_backfill_skips_a_snapshot_the_api_does_not_have(tmp_path, monkeypatch):
    """A 404 (an event the API has no snapshot of at that minute) is saved as an empty file and
    never asked for again; any other API error skips the snapshot and the run goes on."""
    from nflmodel import oddsapi, propbackfill as B
    kick = pd.Timestamp("2024-01-15T01:00:00Z")
    sched = pd.DataFrame({"game_id": ["2023_19_LA_DET", "2023_19_GB_DAL"], "season": 2023, "week": 19,
                          "home_team": ["DET", "DAL"], "away_team": ["LA", "GB"], "kickoff": [kick, kick - pd.Timedelta(hours=4)]})
    monkeypatch.setattr(B, "schedule", lambda s: sched)
    monkeypatch.setattr(B, "HIST", tmp_path)

    class Fake:
        remaining, last_cost, used_this_run = 10000, 0, 0
        calls = []

        def historical_events(self, date, a, b):
            return [{"id": "e1", "home_team": "Detroit Lions", "away_team": "Los Angeles Rams", "commence_time": "2024-01-15T01:00:00Z"},
                    {"id": "e2", "home_team": "Dallas Cowboys", "away_team": "Green Bay Packers", "commence_time": "2024-01-14T21:00:00Z"}]

        def historical_event_odds(self, eid, markets, date):
            self.calls.append((eid, date))
            self.last_cost = 30
            if eid == "e1" and date.endswith("00:50:00Z"):
                raise oddsapi.ApiError("historical odds e1: HTTP 404 Not Found")
            if eid == "e2" and date.endswith("12:47:00Z"):
                raise oddsapi.ApiError("historical odds e2: HTTP 422 Unprocessable")
            return {"id": eid, "_snapshot": date, "bookmakers": [{"key": "draftkings", "markets": [{"key": "player_pass_yds",
                    "outcomes": [{"name": "Over", "description": "X", "price": -110, "point": 230.5}]}]}]}

    f = Fake()
    r = B.run(f, 2023, B.YARDAGE, max_credits=1000, verbose=False)
    assert r["complete"] and r["snapshots"] == 2 and r["skipped"] == 2
    assert (tmp_path / "2023" / "2023_19_LA_DET_close.csv").exists()            # the 404: an empty file, so it's never retried
    assert not (tmp_path / "2023" / "2023_19_GB_DAL_flag.csv").exists()         # the other error: retried next run
    n = len(f.calls)
    r = B.run(f, 2023, B.YARDAGE, max_credits=1000, verbose=False)
    assert len(f.calls) == n + 1 and r["snapshots"] == 0 and r["skipped"] == 1   # only the 422 one is asked for again


def test_backfill_adds_markets_to_a_saved_season(tmp_path, monkeypatch):
    """A second run with new markets fetches only those and appends them to the saved files;
    a market the book had no lines for is remembered in fetched.csv and not asked for again."""
    from nflmodel import propbackfill as B
    kick = pd.Timestamp("2025-09-07T17:00:00Z")
    sched = pd.DataFrame({"game_id": ["2025_01_DAL_PHI"], "season": 2025, "week": 1, "home_team": ["PHI"], "away_team": ["DAL"], "kickoff": [kick]})
    monkeypatch.setattr(B, "schedule", lambda s: sched)
    monkeypatch.setattr(B, "HIST", tmp_path)

    class Fake:
        remaining, last_cost, used_this_run = 10000, 0, 0
        calls = []

        def historical_events(self, date, a, b):
            return [{"id": "e1", "home_team": "Philadelphia Eagles", "away_team": "Dallas Cowboys", "commence_time": "2025-09-07T17:00:00Z"}]

        def historical_event_odds(self, eid, markets, date):
            self.calls.append(tuple(markets))
            self.last_cost = 10 * len(markets)
            mk = [{"key": m, "outcomes": [{"name": "Over", "description": "X", "price": -110, "point": 1.5}]}
                  for m in markets if m != "player_anytime_td"]            # the book has no TD lines
            return {"id": eid, "_snapshot": date, "bookmakers": [{"key": "draftkings", "markets": mk}]}

    f = Fake()
    assert B.run(f, 2025, B.YARDAGE, max_credits=1000, verbose=False)["snapshots"] == 2
    more = ["player_receptions", "player_anytime_td"]
    r = B.run(f, 2025, B.YARDAGE + more, max_credits=1000, verbose=False)
    assert r["snapshots"] == 2 and f.calls[-1] == tuple(more)                   # only the new markets, appended
    x = B.load(2025, "flag")
    assert set(x["market"]) == set(B.YARDAGE) | {"player_receptions"} and len(x) == 4
    assert B.run(f, 2025, B.YARDAGE + more, max_credits=1000, verbose=False)["snapshots"] == 0   # TD remembered as fetched
    assert "player_anytime_td" in set(pd.read_csv(tmp_path / "2025" / "fetched.csv")["market"])


def test_backfill_looks_again_for_a_game_the_weekly_list_missed(tmp_path, monkeypatch):
    """Seven 2025 games never got an event id: the week's list (four days before the first
    kickoff) did not carry them. A game left without an id is looked up again around its own
    kickoff, and a list with home and away swapped still matches."""
    from nflmodel import propbackfill as B
    kick = pd.Timestamp("2025-12-28T18:00:00Z")
    sched = pd.DataFrame({"game_id": ["2025_17_TB_MIA", "2025_17_NE_NYJ"], "season": 2025, "week": 17,
                          "home_team": ["MIA", "NYJ"], "away_team": ["TB", "NE"], "kickoff": [kick, kick]})
    monkeypatch.setattr(B, "schedule", lambda s: sched)
    monkeypatch.setattr(B, "HIST", tmp_path)

    class Fake:
        remaining, last_cost, used_this_run = 10000, 0, 0
        calls = []

        def historical_events(self, date, a, b):
            self.calls.append(("events", date, a, b))
            jets = {"id": "e1", "home_team": "New York Jets", "away_team": "New England Patriots", "commence_time": "2025-12-28T18:00:00Z"}
            if len([c for c in self.calls if c[0] == "events"]) == 1:
                return [jets]                                              # the week's list: no Miami game
            return [jets, {"id": "e9", "home_team": "Tampa Bay Buccaneers", "away_team": "Miami Dolphins",
                           "commence_time": "2025-12-28T18:00:00Z"}]      # listed the other way round

        def historical_event_odds(self, eid, markets, date):
            self.calls.append((eid, date))
            self.last_cost = 30
            return {"id": eid, "_snapshot": date, "bookmakers": [{"key": "draftkings", "markets": [{"key": "player_pass_yds",
                    "outcomes": [{"name": "Over", "description": "X", "price": -110, "point": 230.5}]}]}]}

    f = Fake()
    r = B.run(f, 2025, B.YARDAGE, max_credits=1000, verbose=False)
    ev = [c for c in f.calls if c[0] == "events"]
    assert len(ev) == 2 and ev[1][1] == B._iso(B.flag_time(kick))                # second look at the pricing-snapshot time
    assert r["complete"] and r["snapshots"] == 4 and r["spent"] == 2 + 4 * 30
    assert ("e9", B._iso(kick - B.CLOSE_BEFORE)) in f.calls
    n = len(f.calls)
    assert B.run(f, 2025, B.YARDAGE, max_credits=1000, verbose=False)["spent"] == 0 and len(f.calls) == n


def test_a_thin_opening_snapshot_is_taken_again():
    import run_props
    log = pd.DataFrame({"event_id": ["a", "b", "b", "b"], "snapshot": "open",
                        "market": ["player_anytime_td", "player_reception_yds", "player_rush_yds", "player_pass_yds"]})
    assert run_props.complete_opens(log) == {"b"}        # 'a' had only the anytime-TD market: try again


def test_every_game_is_priced_again_each_day(tmp_path, monkeypatch):
    """Dec 3, 2026: each day's run prices every game not yet started: 'open' daily while kickoff is
    more than PROPS_OPEN_DAYS away, the one 'flag' snapshot on the first run inside it, then a
    'refresh' each later day, never two of the same on one day."""
    import run_props
    now = pd.Timestamp("2026-12-03 12:47", tz="UTC")
    far = (now + pd.Timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    near = (now + pd.Timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (tmp_path / "events.json").write_text(json.dumps([
        {"id": "far", "commence_time": far, "home_team": "x", "away_team": "y"},
        {"id": "near", "commence_time": near, "home_team": "x", "away_team": "y"}]))
    full = ["player_reception_yds", "player_rush_yds", "player_pass_yds"]
    log_rows = lambda ev, kind, t: [{"event_id": ev, "snapshot": kind, "time": t, "market": m} for m in full]
    taken = []

    def fake_snap(client, ev, kind, *a, **k):
        taken.append((ev["id"], kind))
        return 1

    def run(log, snaps):
        taken.clear()
        monkeypatch.setattr(run_props.PLOG, "read_log", lambda: pd.DataFrame(log))
        monkeypatch.setattr(run_props.PLOG, "snapshots", lambda: pd.DataFrame(snaps, columns=["event_id", "kind", "time", "markets", "rows"]))
        run_props.cmd_flag(run_props.Fixture(tmp_path), log_it=False, now=now)
        return sorted(taken)

    monkeypatch.setattr(run_props, "_snap", fake_snap)
    monkeypatch.setattr(run_props, "_setup", lambda: (pd.DataFrame(), [], 2026, 13, object()))
    monkeypatch.setattr(run_props, "markets", lambda: full)
    yday = "2026-12-02 12:47:00"
    # yesterday's open and flag: both are priced again today
    log = log_rows("far", "open", yday) + log_rows("near", "flag", yday)
    snaps = [["near", "flag", yday, "", 5]]
    assert run(log, snaps) == [("far", "open"), ("near", "refresh")]
    # already priced today: nothing more
    today = "2026-12-03 12:47:00"
    log += log_rows("far", "open", today) + log_rows("near", "refresh", today)
    assert run(log, snaps) == []
    # no flag yet inside the window: the flag snapshot, not a refresh
    assert run(log_rows("far", "open", yday), []) == [("far", "open"), ("near", "flag")]


def test_active_player_with_no_snap_is_void_special_teams_stands(tmp_path, monkeypatch):
    """Fix B1 (Dec 4, 2026): an active player with no stats is void only if he took no snap at all."""
    monkeypatch.setattr(PM, "FLAGS_ON", True)
    for name in ("LOG", "LOG_NEW", "RESULTS", "SNAPS", "WEEKLY", "SUMMARY"):
        monkeypatch.setattr(PLOG, name, tmp_path / Path(getattr(PLOG, name)).name)
    board = _toy_board()
    o = PM.match(_toy_odds(), board, [{"id": "2026_09_DAL_PHI", "home": "PHI", "away": "DAL"}])
    b = PM.price(PM.consensus(o), board, _toy_model())
    b["event_id"], b["commence"] = "e1", "2026-11-01T18:00:00Z"
    PLOG.append_priced(b, "flag", 2026, 9)
    pg = pd.DataFrame({"game_id": ["2026_09_DAL_PHI"], "player_id": ["00-9"], "rec_yds": [5.0], "receptions": [1.0],
                       "rec_td": [0], "rush_td": [0]})                         # someone else; 00-1 has no stats
    av = pd.DataFrame({"season": [2026], "week": [9], "team": ["PHI"], "player_id": ["00-1"], "active": [1]})
    monkeypatch.setattr(PLOG, "outcomes", lambda seasons: (pg, av))
    # the game's snap counts aren't in yet and kickoff was recent: wait
    monkeypatch.setattr(PLOG, "snap_info", lambda seasons: (set(), set(), {"00-1"}))
    monkeypatch.setattr(PLOG, "NO_SNAP_WAIT_DAYS", 10_000)
    assert PLOG.grade() == 0
    # the counts cover the game and he isn't in them: void
    monkeypatch.setattr(PLOG, "snap_info", lambda seasons: (set(), {"2026_09_DAL_PHI"}, {"00-1"}))
    assert PLOG.grade() == 2
    assert set(PLOG.read_results()["result"]) == {"void"}

    r = {"game_id": "2026_09_DAL_PHI", "player_id": "00-1", "commence": "2026-11-01T18:00:00Z"}
    covered = {"2026_09_DAL_PHI"}
    assert PLOG.no_stats_status(r, ({("2026_09_DAL_PHI", "00-1")}, covered, {"00-1"})) == "zero"   # special teams only: stands
    assert PLOG.no_stats_status(r, (set(), covered, set())) == "zero"                              # no pfr id: can't check
    assert PLOG.no_stats_status(r, (set(), covered, {"00-1"})) == "void"
    # B17 (Dec 19, 2026): the counts never cover the game, and the wait is over: void, as Prop Ladder and the books
    monkeypatch.setattr(PLOG, "NO_SNAP_WAIT_DAYS", 7)
    late = pd.Timestamp("2026-11-20T00:00:00Z").to_pydatetime()
    assert PLOG.no_stats_status(r, (set(), set(), {"00-1"}), now=late) == "void"
    early = pd.Timestamp("2026-11-02T00:00:00Z").to_pydatetime()
    assert PLOG.no_stats_status(r, (set(), set(), {"00-1"}), now=early) == "wait"


def test_empty_answer_is_retried_once_then_alerts(tmp_path, monkeypatch):
    """Fix C2 (Dec 4, 2026): a game that should have props and comes back empty is asked again
    once; still empty, it raises an alert (data/props/alerts.csv and props.yml's alert file).
    An empty opening answer for a game whose props were never posted is normal: no retry, no alert."""
    import run_props as R
    now = pd.Timestamp("2026-12-05 12:47", tz="UTC")
    evs = [{"id": "near", "commence_time": (now + pd.Timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ"), "home_team": "x", "away_team": "y"},
           {"id": "far", "commence_time": (now + pd.Timedelta(days=6)).strftime("%Y-%m-%dT%H:%M:%SZ"), "home_team": "a", "away_team": "b"}]
    (tmp_path / "events.json").write_text(json.dumps(evs))
    asked = []

    class Empty(R.Fixture):
        def event_odds(self, eid, *a, **k):
            asked.append(eid)
            return {}
    monkeypatch.setattr(R, "_setup", lambda: (pd.DataFrame(), [], 2026, 13, object()))
    monkeypatch.setattr(R.PLOG, "read_log", lambda: pd.DataFrame(columns=["event_id", "snapshot", "time", "market"]))
    monkeypatch.setattr(R.PLOG, "snapshots", lambda: pd.DataFrame([["near", "flag", "2026-12-04 21:17:00", "", 300]],
                                                                  columns=["event_id", "kind", "time", "markets", "rows"]))
    monkeypatch.setattr(R.PM, "fit_one_sided_margin", lambda log: 0.05)
    monkeypatch.setattr(R, "EMPTY_RETRY_WAIT", 0)
    monkeypatch.setattr(R, "ALERTS_CSV", tmp_path / "alerts.csv")
    monkeypatch.setattr(R, "ALERT_FILE", str(tmp_path / "run_alerts.txt"))
    monkeypatch.setattr(R, "ALERTS", [])
    R.cmd_flag(Empty(tmp_path), log_it=True, now=now)
    assert asked == ["near", "near", "far"]                 # the refresh asked twice, the first open once
    assert [(a["event_id"], a["kind"]) for a in R.ALERTS] == [("near", "refresh")]
    R._write_alerts(log_it=True)
    assert "again on the retry" in (tmp_path / "run_alerts.txt").read_text()
    assert pd.read_csv(tmp_path / "alerts.csv")["event_id"].tolist() == ["near"]


def test_events_failure_and_unmatched_prices_alert(tmp_path, monkeypatch):
    """Fix C2: the events list failing, and prices that match none of the board's players, alert."""
    import run_props as R
    from nflmodel import oddsapi as OA
    monkeypatch.setattr(R, "ALERTS", [])

    class Down:
        ready, used_this_run, remaining = True, 0, None

        def events(self):
            raise OA.ApiError("events: HTTP 500, after 3 retries")
    assert R._events(Down(), "close") == [] and "events list failed" in R.ALERTS[0]["problem"]

    ev = {"id": "e1", "home_team": "x", "away_team": "y"}
    monkeypatch.setattr(R, "price_event", lambda *a, **k: (pd.DataFrame(), 412))
    calls = []
    real = R._snap
    monkeypatch.setattr(R, "_snap", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert R._take(None, ev, "close", True, "close", [], None, [], None, 0.05, 2026, 13, False, wait=0) == 0
    assert len(calls) == 1                                   # no retry: the same answer would come back
    assert "none matched the board's players" in R.ALERTS[-1]["problem"]


def _lrow(snap, time, line, side, flagged=0, price=-110, game="2026_14_DAL_PHI", pid="p1", stat="rec_yds"):
    return {"row_id": f"{snap}|{time}|{line}|{side}|{pid}", "time": time, "snapshot": snap, "season": 2026, "week": 14,
            "game_id": game, "event_id": "e", "commence": "2026-12-14 18:00:00", "player_id": pid, "player": "A",
            "team": "PHI", "pos": "WR", "market": "player_reception_yds", "stat": stat, "line": line, "side": side,
            "proj": 60.0, "books": "{}", "n_books": 2, "one_sided": 0, "hold": 0.04, "our_p": 0.5, "our_push": 0.0,
            "fair": 0.5, "edge": 0.0, "ev": 0.0, "price": price, "book": "draftkings", "flagged": flagged,
            "stake": 0.01 if flagged else 0.0, "why_not": ""}


def test_props_section_shows_latest_daily_run_and_keeps_record_on_pricing(tmp_path, monkeypatch):
    """Dec 9, 2026: the page rows are each game's latest flag/refresh run; a flagged bet whose line
    moved keeps its pricing row; the pricing view (summary, machine readers) is unchanged."""
    for name in ("LOG_NEW", "LOG_TAGS"):
        monkeypatch.setattr(PLOG, name, tmp_path / Path(getattr(PLOG, name)).name)
    from nflmodel import propboard
    rows = [_lrow("open", "2026-12-08 13:00:00", 55.5, s) for s in ("over", "under")]
    rows += [_lrow("flag", "2026-12-10 13:00:00", 60.5, "over", flagged=1), _lrow("flag", "2026-12-10 13:00:00", 60.5, "under")]
    rows += [_lrow("flag", "2026-12-10 13:00:00", 30.5, s, pid="p2") for s in ("over", "under")]
    rows += [_lrow("refresh", "2026-12-11 13:00:00", 62.5, s, price=-120) for s in ("over", "under")]
    rows += [_lrow("refresh", "2026-12-11 13:00:00", 30.5, s, price=-125, pid="p2") for s in ("over", "under")]
    # another game with opens only stays early
    rows += [_lrow("open", "2026-12-11 13:00:00", 40.5, s, game="2026_14_NYG_WAS", pid="p3") for s in ("over", "under")]
    log = pd.DataFrame(rows)
    res = pd.DataFrame({"row_id": [rows[2]["row_id"], rows[3]["row_id"]], "result": ["win", "loss"], "actual": [64.0, 64.0]})

    pr = propboard.records(log, res)
    # the pricing view as before: per prop, its pricing snapshot, else its latest opening one
    assert sorted(zip(pr["player_id"], pr["line"], pr["snapshot"])) == [("p1", 55.5, "open"), ("p1", 60.5, "flag"), ("p2", 30.5, "flag"), ("p3", 40.5, "open")]

    sh = propboard.records(log, res, view="latest").set_index(["player_id", "line"])
    assert sorted(sh.index) == [("p1", 60.5), ("p1", 62.5), ("p2", 30.5), ("p3", 40.5)]
    assert sh.loc[("p1", 62.5), "snapshot"] == "refresh" and sh.loc[("p1", 62.5), "price_over"] == -120
    assert sh.loc[("p1", 60.5), "snapshot"] == "flag" and bool(sh.loc[("p1", 60.5), "flag_over"])   # the bet stays
    assert sh.loc[("p2", 30.5), "snapshot"] == "refresh" and sh.loc[("p2", 30.5), "price_over"] == -125
    assert sh.loc[("p3", 40.5), "snapshot"] == "open"
    # the refresh line is settled from the player's graded stat: 64 over 62.5
    assert sh.loc[("p1", 62.5), "result"] == "win" and sh.loc[("p1", 62.5), "actual"] == 64.0
    assert sh.loc[("p1", 60.5), "result"] == "win"


def test_refresh_only_prop_is_settled_from_the_box_score(monkeypatch):
    """Fix H7 (Dec 14, 2026): a prop that first appears in a refresh run (no graded pricing row for that
    player and stat) is settled from the box scores by the grader's rule; games not in yet stay blank."""
    from nflmodel import propboard
    rows = [_lrow("flag", "2026-12-10 13:00:00", 60.5, s) for s in ("over", "under")]
    rows += [_lrow("refresh", "2026-12-11 13:00:00", 4.5, s, pid="p2", stat="receptions") for s in ("over", "under")]
    rows += [_lrow("refresh", "2026-12-11 13:00:00", 1.5, s, pid="p4", stat="receptions") for s in ("over", "under")]
    rows += [_lrow("refresh", "2026-12-11 13:00:00", 2.5, s, pid="p5", stat="receptions") for s in ("over", "under")]
    rows += [_lrow("refresh", "2026-12-11 13:00:00", 40.5, s, game="2026_14_NYG_WAS", pid="p3") for s in ("over", "under")]
    log = pd.DataFrame(rows)
    res = pd.DataFrame({"row_id": [rows[0]["row_id"], rows[1]["row_id"]], "result": ["win", "loss"], "actual": [64.0, 64.0]})
    pg = pd.DataFrame({"game_id": ["2026_14_DAL_PHI"], "player_id": ["p2"], "receptions": [6.0]})
    av = pd.DataFrame({"season": [2026] * 3, "week": [14] * 3, "team": ["PHI"] * 3, "player_id": ["p2", "p4", "p5"], "active": [1, 0, 1]})
    monkeypatch.setattr(PLOG, "outcomes", lambda seasons: (pg, av))
    monkeypatch.setattr(PLOG, "snap_info", lambda seasons: ({("2026_14_DAL_PHI", "p5")}, {"2026_14_DAL_PHI"}, {"p5"}))
    sh = propboard.records(log, res, view="latest").set_index(["player_id", "line"])
    assert sh.loc[("p2", 4.5), "result"] == "win" and sh.loc[("p2", 4.5), "actual"] == 6.0
    assert sh.loc[("p4", 1.5), "result"] == "void"                          # not active
    assert sh.loc[("p5", 2.5), "result"] == "loss" and sh.loc[("p5", 2.5), "actual"] == 0.0   # on the field, no catch
    assert pd.isna(sh.loc[("p3", 40.5), "result"])                          # game not in the box scores yet


def test_props_build_writes_latest_rows_and_pricing_copy(tmp_path, monkeypatch):
    for name in ("LOG", "LOG_NEW", "LOG_TAGS", "RESULTS"):
        monkeypatch.setattr(PLOG, name, tmp_path / Path(getattr(PLOG, name)).name)
    from nflmodel import propboard, windtag
    monkeypatch.setattr(windtag, "update", lambda rec, now=None: pd.DataFrame())
    rows = [_lrow("flag", "2026-12-10 13:00:00", 60.5, s) for s in ("over", "under")]
    rows += [_lrow("refresh", "2026-12-11 13:29:00", 62.5, s) for s in ("over", "under")]
    pd.DataFrame(rows).to_csv(PLOG.LOG, index=False)
    propboard.build(tmp_path / "props")
    body = json.loads((tmp_path / "props" / "2026_w14.json").read_text())
    pricing = json.loads((tmp_path / "props" / "pricing" / "2026_w14.json").read_text())
    assert body["view"] == "latest" and body["priced_at"] == "2026-12-11 13:29:00"
    assert body["times"] == "UTC"            # every bare time in the file is UTC (W11, Dec 29, 2026)
    assert [p["L"] for p in body["props"]] == [62.5] and [p["L"] for p in pricing["props"]] == [60.5]
    assert pricing["props"][0]["snap"] == "flag"


def test_prop_log_is_weekly_files_and_the_split_keeps_every_row(tmp_path, monkeypatch):
    """Review item B1 (Dec 18, 2026): GitHub refuses files over 100 MB, so the log is one file per UTC ISO
    week of each row's `time`. The one-time split must join back to the old file byte for byte, and
    read_log() must return the same table."""
    monkeypatch.setattr(PLOG, "LOG", tmp_path / "prop_log.csv")
    cols = PLOG.LOG_COLS
    rows = [["a", "2026-12-13 23:00:00", "flag"], ["b", "2026-12-14 01:00:00", "flag"], ["c", "2026-12-21 02:00:00", "close"]]
    import csv as _csv
    with PLOG.LOG.open("w", newline="") as f:
        w = _csv.writer(f); w.writerow(cols)
        for r in rows:
            w.writerow(r + [""] * (len(cols) - 3))
    old_text, old = PLOG._read(PLOG.LOG), pd.read_csv(PLOG.LOG, dtype={"player_id": str})
    assert PLOG.split_log_once() == 3
    assert not PLOG.LOG.exists()
    assert [f.name for f in PLOG.log_files()] == ["2026-W50.csv", "2026-W51.csv", "2026-W52.csv"]
    assert PLOG.log_text() == old_text and PLOG.read_log().equals(old)
    assert PLOG.split_log_once() == 0                                         # done once
    PLOG._append(PLOG._log_file_for("2026-12-28 10:00:00"), cols, [dict(row_id="d", time="2026-12-28 10:00:00")])
    assert PLOG.log_files()[-1].name == "2026-W53.csv" and list(PLOG.read_log().row_id) == ["a", "b", "c", "d"]


def test_no_data_file_near_githubs_size_limit():
    """GitHub refuses a pushed file over 100 MB (review item B1, Dec 18, 2026)."""
    from nflmodel import config as C
    big = [(p, p.stat().st_size) for p in (C.DATA.parent / "data" / "props").rglob("*") if p.is_file()
           and p.stat().st_size > 80e6]
    assert not big, big


def test_touchdowns_are_priced_unrounded():
    """Outstanding tracker L19: `proj` holds one decimal; the anytime-TD chance reads `td_px` (three)."""
    from nflmodel import propmarket as PM
    p = {"id": "1", "name": "A B", "pos": "RB", "team": "X", "opp": "Y", "game": "g", "week": 18,
         "proj": {"rec_td": 0.1, "rush_td": 0.3, "rush_yds": 60.0}, "td_px": {"rec_td": 0.149, "rush_td": 0.349}, "why": {"car_share": 0.6}}
    d = PM.board_players({"players": {"players": [p]}})
    assert abs(float(P.mean(d, "anytime_td")[0]) - 0.498) < 1e-9 and d.loc[0, "rush_yds_proj"] == 60.0
    del p["td_px"]                                       # a board built before the change still prices
    assert abs(float(P.mean(PM.board_players({"players": {"players": [p]}}), "anytime_td")[0]) - 0.4) < 1e-9


def test_both_boards_store_the_unrounded_touchdowns():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    for f in ("nflmodel/players.py", "cfbmodel/players.py"):
        assert '"td_px": {k: r3(' in (root / f).read_text()
