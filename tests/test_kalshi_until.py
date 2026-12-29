"""Second review F19 (Dec 29, 2026): the Kalshi end date, ledger.KALSHI_UNTIL.

Empty (None), nothing changes: Kalshi is one of Ryan's books. Set, Kalshi is a price he sees, like
BetMGM, from that US Eastern day on, and rows already in the records keep the book list of the day
they were flagged."""
import pandas as pd
import pytest

from nflmodel import bets as B, kickoff as K, ledger as L, recommended as R, slate as S


@pytest.fixture
def closed(monkeypatch):
    monkeypatch.setattr(L, "KALSHI_UNTIL", "2026-12-20")


def _side():
    q = lambda book, odds, net, ev, line_ev, stake: {
        "book": book, "line": -3.0, "odds": odds, "odds_net": net, "prob": 0.56, "p_push": 0.0, "ev": ev,
        "ev_line": line_ev, "stake": stake, "p_post": 0.56}
    return {("g1", "Spread", "home"): [q("kalshi", -102.0, -106.0, 0.09, 0.03, 0.02), q("draftkings", -110.0, -110.0, 0.07, 0.01, 0.01),
                                       q("betmgm", -112.0, -112.0, 0.06, -0.01, 0.01)]}


def test_switched_off_is_todays_behaviour():
    assert L.KALSHI_UNTIL is None                      # merged switched off: only Ryan's dated decision sets it
    assert L.kalshi_mine() and L.kalshi_mine("2031-01-01 00:00")
    assert L.my_books() == L.MY_BOOKS == B.bet_books() == ("draftkings", "fanduel", "kalshi")
    assert L.books_text() == "DraftKings, FanDuel and Kalshi" and K.MINE == "DraftKings, FanDuel or Kalshi"
    x = pd.DataFrame({"book": ["Kalshi", "draftkings", "betmgm", "fanduel"], "flagged_at": ["2026-12-28 20:00"] * 4})
    assert list(L.mine_mask(x)) == list(x["book"].str.lower().isin(("draftkings", "fanduel", "kalshi")))
    out = B.with_post_at(_side())[("g1", "Spread", "home")]
    k = next(q for q in out if q["book"] == "kalshi")
    assert k["mine"] and k["stake"] == 0.02 and "post_at" in k
    assert S.bet_books({("g1", "Spread", "home"): out}, "g1", "Spread", "home")["best"] == "kalshi"
    assert all(R.rule_text(rule) == rule for *_, rule, _b in R.TRACKS)


def test_from_the_end_date_kalshi_is_a_price_to_see(closed):
    assert not L.kalshi_mine() and L.my_books() == B.bet_books() == ("draftkings", "fanduel")
    assert L.books_text("or") == "DraftKings or FanDuel"
    out = B.with_post_at(_side())[("g1", "Spread", "home")]
    k = next(q for q in out if q["book"] == "kalshi")
    assert k["mine"] is False and k["stake"] == 0.0 and "post_at" not in k and "post_match" not in k
    assert k["odds"] == -102.0 and k["odds_net"] == -106.0          # still shown, at its price after the fee
    assert out[0]["book"] == "draftkings"                           # his books sort first
    b = S.bet_books({("g1", "Spread", "home"): out}, "g1", "Spread", "home")
    assert b["best"] == b["beats_sharp"] == "draftkings" and b["other_beats"] is None   # staked at DraftKings


def test_a_kalshi_only_price_drops_to_the_other_books_record(closed):
    side = _side()
    side[("g1", "Spread", "home")][1]["ev_line"] = -0.01            # DraftKings no longer beats the sharp line
    out = B.with_post_at(side)[("g1", "Spread", "home")]
    b = S.bet_books({("g1", "Spread", "home"): out}, "g1", "Spread", "home")
    assert b["beats_sharp"] is None and b["other_beats"] == {"book": "kalshi", "ev_line": 0.03}


def test_records_keep_the_books_of_the_day_each_row_was_flagged(closed):
    x = pd.DataFrame({"book": ["kalshi", "kalshi", "kalshi", "draftkings", "betmgm", "kalshi"],
                      "flagged_at": ["2026-12-19 15:00", "2026-12-20 03:30",      # 03:30 UTC is still Dec 19 in the East
                                     "2026-12-20 15:00", "2026-12-27 15:00", "2026-12-01 15:00", ""]})
    assert list(L.mine_mask(x)) == [True, True, False, True, False, False]
    assert list(L.mine_mask(x.rename(columns={"flagged_at": "at"}))) == [True, True, False, True, False, False]
    assert L.kalshi_mine("2026-12-19 15:00") and not L.kalshi_mine("2026-12-20 15:00")
    assert L.my_books("2026-12-19 15:00") == ("draftkings", "fanduel", "kalshi")
    assert not L.kalshi_mine(float("nan")) and not L.kalshi_mine("not a time")     # unreadable: not counted as his


def test_rule_sentences_and_alert_wording_follow_the_setting(closed):
    by = {k: R.rule_text(rule) for k, _lg, _n, rule, _b in R.TRACKS}
    assert "Kalshi. " not in by["nfl_spread_open"].split("From 2026-12-20")[0]
    assert by["nfl_spread_open"].endswith("From 2026-12-20: Kalshi is no longer one of the books.")
    assert by["nfl_price_agree"].startswith("DraftKings or FanDuel beats")
    assert by["nfl_wong_teaser"] == next(rule for k, *_x, rule, _b in R.TRACKS if k == "nfl_wong_teaser")   # never named Kalshi
