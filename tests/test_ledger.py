"""H-D1 (Dec 13, 2026): the ledger never places a bet at BetMGM; a side that beats the sharp
line only there is recorded at no stake as its own kind (ledger.PRICE_OTHER)."""
import pandas as pd

from nflmodel import ledger as L, sheet as SH


def _g(b):
    return {"id": "2026_15_AAA_BBB", "week": 15, "away": "AAA", "home": "BBB", "anchor": "pinnacle", "roof": "outdoors",
            "market": {"spread": 3.0, "total": 44.0}, "model": {"margin": 3.5, "total": 44.0}, "bets": [b], "derivs": []}


def _q(book, ev, ev_line, stake, mine):
    return {"book": book, "mine": mine, "line": -3.0, "odds": -105.0 if book == "betmgm" else -110.0,
            "odds_net": -105.0 if book == "betmgm" else -110.0, "ev": ev, "ev_line": ev_line, "stake": stake, "p_push": 0.0}


def test_price_bet_is_taken_at_his_book_not_betmgm():
    b = {"market": "Spread", "side": "home", "pick": "BBB -3", "odds": -110, "ev": 0.01, "stake": 0.0, "tier": "price",
         "best": "draftkings", "beats_sharp": "draftkings", "sharp_ev": 0.012,
         "books": [_q("draftkings", 0.03, 0.012, 0.01, True), _q("betmgm", 0.05, 0.03, 0.0, False)]}
    t = L._taken(b, _g(b))
    assert t["book"] == "draftkings" and t["stake"] == 0.01


def test_other_only_side_is_flagged_and_logged_at_betmgm_no_stake(tmp_path):
    b = {"market": "Spread", "side": "home", "pick": "BBB -3", "odds": -110, "ev": -0.02, "stake": 0.0, "tier": None,
         "best": "draftkings", "beats_sharp": None, "other_beats": {"book": "betmgm", "ev_line": 0.03},
         "books": [_q("draftkings", -0.02, -0.01, 0.0, True), _q("betmgm", 0.05, 0.03, 0.0, False)]}
    SH._other_only(b)
    assert L.flagged(b) and b["tracked"]
    path = tmp_path / "ledger.csv"
    assert L.record([_g(b)], 2026, {"2026_15_AAA_BBB": pd.Timestamp("2099-01-01", tz="UTC")}, path) == 1
    r = pd.read_csv(path).iloc[0]
    assert (r["tier"], r["book"], float(r["stake"])) == (L.PRICE_OTHER, "betmgm", 0.0)


def test_side_quoted_only_at_betmgm_gets_no_stake():
    b = {"market": "Spread", "side": "home", "pick": "BBB -3", "odds": -110, "ev": 0.03, "stake": 0.01, "tier": "opener",
         "best": None, "books": [_q("betmgm", 0.05, 0.0, 0.0, False)]}
    other = {"market": "Spread", "side": "away", "pick": "AAA +3", "odds": -110, "ev": -0.03, "stake": 0.0,
             "best": "fanduel", "books": [_q("fanduel", -0.03, None, 0.0, True)]}
    g = _g(b); g["bets"].append(other)
    assert SH.no_book_no_stake([g]) == 1 and b["stake"] == 0.0 and b["no_book"]
