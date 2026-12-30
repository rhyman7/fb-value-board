"""Review item I5 (Dec 19, 2026): close_at on graded ledger rows, the one-time fill, and the
reported fresh-close figure on the release rules."""
import json

import pandas as pd

from nflmodel import ledger as L
from nflmodel import sheet as S

LED = ("row_id,flagged_at,season,week,game_id,data_id,kickoff,market,side,pick,tier,book,line,odds,odds_net,ev,stake,"
       "anchor,anchor_spread,anchor_total,model_margin,model_total,claim_ev,claim_basis\n"
       "a|Spread|home,2026-12-01 10:00,2026,14,a,a,2026-12-06T18:00Z,Spread,home,A -3,opener,draftkings,-3.0,-110,-110,0.01,0,pinnacle,3,44,3,44,,\n"
       "b|Spread|home,2026-12-01 10:00,2026,14,b,b,2026-12-06T18:00Z,Spread,home,B -3,opener,fanduel,-3.0,-110,-110,0.01,0,pinnacle,3,44,3,44,,\n")
RES = ("row_id,graded_at,home_score,away_score,result,units,close_line,close_prob,clv,close_book,close_novig\n"
       "a|Spread|home,2026-12-07 10:00,24.0,20.0,W,0.9091,3.0,0.52,0.01,pinnacle,0.5\n"
       "b|Spread|home,2026-12-07 10:00,17.0,20.0,L,-1.0,3.0,0.48,-0.03,pinnacle,0.5\n")
Q = {"spread_line": 3.0, "home_spread_odds": -110, "away_spread_odds": -110, "close_book": "pinnacle"}


def test_raw_close_carries_snapshot_time():
    out = L.raw_close({**Q, "updated": "2026-12-06 17:40:00+00:00"}, "Spread", "home")
    assert out["close_at"] == "2026-12-06 17:40:00+00:00" and out["close_book"] == "pinnacle"
    assert L.raw_close(None, "Spread", "home")["close_at"] is None


def test_fill_once_only_blank_cells_and_matching_closes(tmp_path):
    lp, rp, mk = tmp_path / "ledger.csv", tmp_path / "res.csv", tmp_path / "mark.json"
    lp.write_text(LED)
    rp.write_text(RES)
    close = {"a": {**Q, "updated": "2026-12-06 17:40:00+00:00"},
             "b": {**Q, "home_spread_odds": -150, "away_spread_odds": 130, "updated": "2026-12-06 14:00:00+00:00"}}
    n = L.fill_close_at_once(lp, rp, close, mk)
    assert n["filled"] == 1 and n["differs"] == 1 and json.loads(mk.read_text())["filled"] == 1
    lines = rp.read_text().splitlines()
    assert lines[0].endswith(",close_novig,close_at")
    assert [x.rsplit(",", 1)[0] for x in lines[1:]] == RES.splitlines()[1:]
    assert lines[1].endswith("17:40:00+00:00") and lines[2].endswith(",")
    assert L.fill_close_at_once(lp, rp, close, mk) is None          # runs once


def test_fresh_figure_is_reported_not_used(tmp_path):
    lp, rp = tmp_path / "ledger.csv", tmp_path / "res.csv"
    lp.write_text(LED)
    rp.write_text(RES.replace("\n", ",\n").replace("close_novig,", "close_novig,close_at", 1)
                  .replace("0.5,\n", "0.5,2026-12-06T17:40Z\n", 1))
    st = S.opener_release_stat(lp, rp, "Spread")
    assert st["n"] == 2 and st["fresh"]["n"] == 1 and st["fresh"]["timed"] == 1 and st["fresh"]["max_min"] == 60
    held = S.opener_hold([], {"Spread": st, "Total": None})
    assert held["Spread"]["fresh"] == st["fresh"] and held["Spread"]["n"] == 2


def test_close_age():
    assert L.close_age_min("2026-12-06T18:00Z", "2026-12-06 17:40:00+00:00") == 20
    assert L.close_age_min("2026-12-06T18:00Z", "") is None


def test_records_read_the_schedules_kickoff_not_the_saved_one(tmp_path):
    """Second review F24 (Dec 29, 2026): a bet logged with a midnight placeholder kickoff and withdrawn on game
    day, before the real kickoff, is not "on the sheet at kickoff". No ledger row is edited."""
    lp, rp = tmp_path / "ledger.csv", tmp_path / "ledger_results.csv"
    lp.write_text(LED.replace("2026-12-06T18:00Z", "2026-12-06T05:00Z"))            # saved: midnight Eastern
    rp.write_text(RES)
    (tmp_path / "ledger_status.csv").write_text("row_id,at,on_sheet\na|Spread|home,2026-12-06 15:00,0\n")
    before = lp.read_text()
    try:
        L.set_clock()
        kept = {r["row_id"]: r["kept"] for r in L.summary(lp, rp)["rows"]}
        assert kept == {"a|Spread|home": True, "b|Spread|home": True}                # the placeholder hides the withdrawal
        L.set_clock({"a": pd.Timestamp("2026-12-06T18:00Z"), "b": "2026-12-06T18:00Z"})
        s = L.summary(lp, rp)
        kept = {r["row_id"]: r["kept"] for r in s["rows"]}
        assert kept == {"a|Spread|home": False, "b|Spread|home": True}
        assert (s["kept"]["w"], s["kept"]["l"], s["withdrawn"]["w"]) == (0, 1, 1)
        assert all(r["kickoff"] == "2026-12-06T18:00Z" for r in s["rows"])
        L.set_clock({"zzz": "2026-12-06T18:00Z"})                                    # a game the schedule lacks keeps its saved time
        assert all(r["kickoff"] == "2026-12-06T05:00Z" for r in L.summary(lp, rp)["rows"])
    finally:
        L.set_clock()
    assert lp.read_text() == before


def test_a_close_is_fresh_by_when_it_was_last_seen(tmp_path):
    """F24: the market files store a price only when it changes, so a close that last changed three hours
    before kickoff but was in a snapshot 10 minutes before it is fresh. No close has a negative age."""
    lp, rp = tmp_path / "ledger.csv", tmp_path / "res.csv"
    lp.write_text(LED.replace("2026-12-06T18:00Z", "2026-12-06T05:00Z"))
    rp.write_text(RES.replace("\n", ",\n").replace("close_novig,", "close_novig,close_at", 1)
                  .replace("0.5,\n", "0.5,2026-12-06T15:00Z\n"))
    try:
        L.set_clock()
        st = S.opener_release_stat(lp, rp, "Spread")
        assert st["fresh"]["n"] == 0 and st["fresh"]["timed"] == 2                   # saved kickoff: the close is "after" it
        L.set_clock({"a": "2026-12-06T18:00Z", "b": "2026-12-06T18:00Z"})
        assert S.opener_release_stat(lp, rp, "Spread")["fresh"]["n"] == 0            # real kickoff: changed 3 hours before
        L.set_clock({"a": "2026-12-06T18:00Z", "b": "2026-12-06T18:00Z"}, ["2026-12-06 14:00", "2026-12-06 17:50", "2026-12-06 18:30"])
        st = S.opener_release_stat(lp, rp, "Spread")
        assert st["fresh"]["n"] == 2 and st["n"] == 2
        assert L.fresh_age_min("2026-12-06T18:00Z", "2026-12-06T15:00Z") == 10 and L.fresh_age_min("2026-12-06T18:00Z", "") is None
        assert L.last_seen("2026-12-06T13:00Z") is None
    finally:
        L.set_clock()
    assert L.fresh_age_min("2026-12-06T18:00Z", "2026-12-06T15:00Z") == 180
