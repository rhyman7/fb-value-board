"""The Parlays page's record (nflmodel/parlaylog.py): logging once, grading from the archive."""
import datetime as dt
import json

import pandas as pd

from nflmodel import parlaylog as PL

ARCH = {"games": [{"id": "G1", "home": "DAL", "away": "ARI"}, {"id": "G2", "home": "KC", "away": "DEN"}],
        "results": {"G1": {"home_score": 27, "away_score": 20}, "G2": {"home_score": 17, "away_score": 20}},
        "actuals": {"G1": {"p1": {"rec_yds": 64, "rec_td": 1, "rush_td": 0}}}}


def test_leg_results():
    r = lambda **l: PL.leg_result(l, ARCH)
    assert r(g="G1", m="spread", tm="DAL", L=-6.5) == "W"
    assert r(g="G1", m="spread", tm="DAL", L=-7.0) == "P"
    assert r(g="G1", m="spread", tm="ARI", L=6.5) == "L"
    assert r(g="G2", m="ml", tm="DEN", L=None) == "W"
    assert r(g="G1", m="total", L=46.5, d=None, k="over") == "W"
    assert r(g="G2", m="total", L=37.0, d=None, k="under") == "P"
    assert r(g="G1", m="prop", p="p1", s="rec_yds", L=59.5, d="over") == "W"
    assert r(g="G1", m="prop", p="p1", s="anytime_td", L=0.5, d="over") == "W"
    assert r(g="G1", m="prop", p="p2", s="rec_yds", L=20.5, d="over") == "P"      # did not play: void


def test_snapshot_logs_once_and_grades(tmp_path, monkeypatch):
    now = dt.datetime(2099, 1, 1, tzinfo=dt.timezone.utc)
    legs = [{"g": "G1", "m": "spread", "lab": "DAL -6.5", "L": -6.5, "w": 0.55, "h": 0.0, "bk": {"dk": -105}, "c": {"k": "cover", "tm": "DAL"}},
            {"g": "G2", "m": "ml", "lab": "DEN ML", "L": None, "w": 0.6, "h": 0.0, "bk": {"dk": -130}, "c": {"k": "cover", "tm": "DEN"}}]
    data = {"season": 2026, "games": {"G1": {"ko": "2099-01-02T18:00Z", "week": 9}, "G2": {"ko": "2099-01-02T21:00Z", "week": 9}}, "legs": legs}
    n = PL.snapshot(data, "nfl", now=now, root=tmp_path)
    assert n == 3                                            # two legs and the 2-leg parlay at DraftKings
    assert PL.snapshot(data, "nfl", now=now, root=tmp_path) == 0
    monkeypatch.setattr(PL, "_archive", lambda league, season, week: ARCH)
    assert PL.grade("nfl", now=now, root=tmp_path) == 3
    res = pd.read_csv(tmp_path / "nfl_results.csv").set_index("key")
    p2 = res[res.index.str.startswith("p2")].iloc[0]
    assert p2["result"] == "W" and abs(p2["units"] - ((1 + 100 / 105) * (1 + 100 / 130) - 1)) < 1e-3
    s = PL.summary("nfl", root=tmp_path)
    assert s["kinds"]["p2"]["w"] == 1 and s["pending"] == 0


class _Settle:
    """A stand-in for proplog.Settle: p3 took snaps and recorded nothing, p4 was inactive,
    p5 is active with snap counts still to come, p6's game isn't in the box scores yet."""
    def status(self, game_id, player_id, season, week, teams, commence=None, now=None):
        return {"p3": "zero", "p4": "void", "p5": "wait", "p6": "pending"}[player_id]

    def value(self, game_id, player_id, stat):
        return 0.0


def test_prop_leg_for_a_player_who_played_with_no_stat_is_a_zero():
    """Fix H7 (Dec 14, 2026): a prop leg whose player is missing from the box score is void only if
    he didn't play (the prop log's no-snap rule); otherwise he recorded 0."""
    r = lambda **l: PL.leg_result(l, ARCH, _Settle())
    assert r(g="G1", m="prop", p="p3", s="receptions", L=1.5, d="under") == "W"
    assert r(g="G1", m="prop", p="p3", s="rec_yds", L=9.5, d="over") == "L"
    assert r(g="G1", m="prop", p="p4", s="receptions", L=1.5, d="under") == "P"     # inactive: void
    assert r(g="G1", m="prop", p="p5", s="receptions", L=1.5, d="under") is None    # wait for the snap counts
    assert r(g="G1", m="prop", p="p6", s="receptions", L=1.5, d="under") is None    # box scores not in yet
    assert r(g="G1", m="prop", p="p1", s="rec_yds", L=59.5, d="over") == "W"        # in the box score: as before
    # college (no settle): missing from the box score is void, as before
    assert PL.leg_result({"g": "G1", "m": "prop", "p": "p3", "s": "receptions", "L": 1.5, "d": "under"}, ARCH) == "P"
    assert PL.settler("cfb", [2026]) is None


def test_settle_uses_the_prop_logs_rule(monkeypatch):
    from nflmodel import proplog as PLOG
    pg = pd.DataFrame({"game_id": ["2026_14_DAL_PHI"], "player_id": ["00-9"], "receptions": [3.0], "rush_yds": [10.0], "kneel_yds": [-2.0]})
    av = pd.DataFrame({"season": [2026] * 3, "week": [14] * 3, "team": ["PHI"] * 3, "player_id": ["00-9", "00-1", "00-2"], "active": [1] * 3})
    monkeypatch.setattr(PLOG, "outcomes", lambda seasons: (pg, av))
    monkeypatch.setattr(PLOG, "snap_info", lambda seasons: ({("2026_14_DAL_PHI", "00-1")}, {"2026_14_DAL_PHI"}, {"00-1", "00-2"}))
    st = PLOG.Settle([2026])
    s = lambda pid, game="2026_14_DAL_PHI": st.status(game, pid, 2026, 14, ["PHI", "DAL"])
    assert s("00-9") == "box" and st.value("2026_14_DAL_PHI", "00-9", "rush_yds") == 8.0    # kneel-downs counted
    assert s("00-1") == "zero" and st.value("2026_14_DAL_PHI", "00-1", "receptions") == 0.0
    assert s("00-2") == "void"                      # active, no snap
    assert s("00-3") == "void"                      # not active
    assert s("00-9", game="2026_14_NYG_WAS") == "pending"


def test_regrade_script_rewrites_only_rows_that_change(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import regrade_parlay_voids as RG
    leg = lambda p: {"g": "G1", "m": "prop", "lab": p, "L": 1.5, "d": "under", "s": "receptions", "p": p, "price": -110}
    log = pd.DataFrame([{"logged_at": "x", "league": "nfl", "season": 2026, "week": 14, "kind": "leg", "key": k, "book": "dk",
                         "price": -110, "chance": .5, "chance_v": .5, "value": 0, "ko": "x", "legs": json.dumps([leg(p)])}
                        for k, p in (("a", "p3"), ("b", "p4"))])
    log.to_csv(tmp_path / "nfl_log.csv", index=False)
    res = pd.DataFrame([{"key": k, "league": "nfl", "kind": "leg", "graded_at": "2026-12-08 01:00", "result": "P", "units": 0.0,
                         "legs_won": 0, "legs_lost": 0, "legs_void": 1} for k in ("a", "b")])
    res.to_csv(tmp_path / "nfl_results.csv", index=False)
    monkeypatch.setattr(PL, "_archive", lambda league, season, week: ARCH)
    monkeypatch.setattr(PL, "settler", lambda league, seasons: _Settle())
    assert RG.main(write=False, root=tmp_path) == 1
    assert pd.read_csv(tmp_path / "nfl_results.csv")["result"].tolist() == ["P", "P"]     # dry run writes nothing
    assert RG.main(write=True, root=tmp_path) == 1
    out = pd.read_csv(tmp_path / "nfl_results.csv").set_index("key")
    assert out.loc["a", "result"] == "W" and abs(out.loc["a", "units"] - 100 / 110) < 1e-3 and out.loc["a", "graded_at"] == "2026-12-08 01:00"
    assert out.loc["b", "result"] == "P"
    assert RG.main(write=True, root=tmp_path) == 0                                             # safe to run again


def _rows(units, games, graded="2026-12-31 00:00"):
    return pd.DataFrame([{"season": 2026, "week": 18, "kind": "p2", "graded_at": graded, "result": "W" if u > 0 else "L", "units": u,
                          "legs": json.dumps([{"g": x} for x in g])} for u, g in zip(units, games)])


def test_return_se_counts_rows_that_share_a_game_together_f30():
    """Second review F30 (Dec 30, 2026): ten copies of four results are four results, not forty."""
    import pytest
    u = [0.9, -1.0, 0.9, -1.0]
    one = _rows(u, [["A"], ["B"], ["C"], ["D"]])
    plain = one["units"].std(ddof=1) / 2
    assert PL.return_se(one) == pytest.approx(plain)                       # one row a game: the plain error
    ten = _rows(u * 10, [["A"], ["B"], ["C"], ["D"]] * 10)
    assert PL.return_se(ten) == pytest.approx(plain)
    assert ten["units"].std(ddof=1) / 40 ** 0.5 < plain / 3                # what it used to say
    # opposite sides of one game cancel; the wider, plain error is kept
    both = _rows([0.9, -1.0] * 4, [[g] for g in "AABBCCDD"])
    assert PL.return_se(both) == pytest.approx(both["units"].std(ddof=1) / 8 ** 0.5)
    assert PL.return_se(_rows([0.9, -1.0], [["A"], ["A"]])) is None        # one game says nothing


def test_stake_hold_condition_f30():
    """No stake without a boost comes back to Ryan at 100+ graded and above zero by one error."""
    win = [2.0, 2.0, -1.0]
    g = _rows(win * 40, [[f"G{i}"] for i in range(120)])
    assert PL.stake_hold(g)["met"] and PL.stake_hold(g)["n"] == 120
    assert not PL.stake_hold(g.head(99))["met"]                            # too few
    assert not PL.stake_hold(_rows([-1.0, 0.9] * 60, [[f"G{i}"] for i in range(120)]))["met"]
    assert PL.stake_hold(_rows(win * 40, [[f"G{i}"] for i in range(120)], graded="2026-12-01 00:00"))["n"] == 0
