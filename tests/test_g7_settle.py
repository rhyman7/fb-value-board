"""Fix G7 (Dec 16, 2026): pass attempts settle with spikes, anytime TD with return and fumble-recovery
TDs (players_data.settle_extra, proplog.Settle), and an alternate rung with no same-line close gets
no CLV (proplog.grade_row)."""
import numpy as np
import pandas as pd

from nflmodel import players_data as PD, proplog as PL


def _pbp(rows):
    base = {c: np.nan for c in PD.COLS}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_settle_extra_counts_spikes_and_other_tds():
    p = _pbp([
        {"game_id": "g", "pass_attempt": 1, "qb_spike": 1, "passer_player_id": "QB"},
        {"game_id": "g", "pass_attempt": 1, "qb_spike": 0, "passer_player_id": "QB", "receiver_player_id": "WR",
         "touchdown": 1, "pass_touchdown": 1, "td_player_id": "WR"},                       # his receiving TD: not extra
        {"game_id": "g", "rush_attempt": 1, "rusher_player_id": "RB", "touchdown": 1, "rush_touchdown": 1,
         "td_player_id": "RB", "qb_kneel": 0},                                              # his rushing TD: not extra
        {"game_id": "g", "play_type": "kickoff", "touchdown": 1, "td_player_id": "KR"},     # kick return TD
        {"game_id": "g", "rush_attempt": 1, "rusher_player_id": "RB", "touchdown": 1, "rush_touchdown": 1,
         "td_player_id": "WR", "qb_kneel": 0},                                              # WR recovers RB's fumble in the end zone
    ])
    e = PD.settle_extra(p).set_index("player_id")
    assert e.loc["QB", "spikes"] == 1 and e.loc["QB", "other_td"] == 0
    assert e.loc["KR", "other_td"] == 1 and e.loc["WR", "other_td"] == 1
    assert "RB" not in e.index


class _S(PL.Settle):
    def __init__(self, box, extra):
        self.box = box.set_index(["game_id", "player_id"])
        self.extra = extra.set_index(["game_id", "player_id"])
        self.games = {"g"}
        self.act = set()
        self._snaps = None


def test_value_adds_extra_and_returner_counts_as_played():
    box = pd.DataFrame([{"game_id": "g", "player_id": "QB", "pass_att": 31, "rec_td": 0, "rush_td": 0}])
    extra = pd.DataFrame([{"game_id": "g", "player_id": "QB", "spikes": 1, "other_td": 0},
                          {"game_id": "g", "player_id": "KR", "spikes": 0, "other_td": 1}])
    s = _S(box, extra)
    assert s.value("g", "QB", "pass_att") == 32
    assert s.value("g", "KR", "anytime_td") == 1
    assert s.status("g", "KR", 2026, 12, ["T"]) == "box"


def test_alternate_rung_without_same_line_close_has_no_clv():
    class St:
        def status(self, *a, **k):
            return "box"

        def value(self, *a, **k):
            return 80.0
    r = {"row_id": "r", "game_id": "g", "player_id": "P", "season": 2026, "week": 12, "team": "T", "market": "player_reception_yds_alternate",
         "side": "over", "line": 49.5, "price": -300, "fair": 0.7, "our_p": 0.72, "our_push": 0, "stat": "rec_yds"}
    close = pd.DataFrame([{"game_id": "g", "player_id": "P", "market": "player_reception_yds_alternate", "side": "over",
                           "line": 149.5, "price": 900, "fair": 0.08, "our_p": 0.1, "time": "2026-11-30 17:00"}])
    rec = PL.grade_row(r, St(), close)
    assert rec["result"] == "win" and "close_fair" not in rec and rec["clv_note"] == "no close at this rung"
