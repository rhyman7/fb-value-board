"""Review item I3 (Dec 19, 2026): "still a bet to" (sheet.bet_to) and the kickoff alert reading
the stake's own rule (kickoff.qualifies)."""
from nflmodel import kickoff as K, odds as O, sheet as S


def _game(tier, side="under", market="Total", now=41.5, opened=40.5, model=37.0, lift=0.06, books=None):
    key = "total" if market == "Total" else "spread"
    b = {"market": market, "side": side, "pick": ("Under " if side == "under" else "Over ") + str(now) if market == "Total" else "X",
         "tier": tier, "stake": 0.0, "bucket_stake": 0.01 if tier in ("opener", "wind") else 0.0,
         "bucket_lift": lift if tier in ("opener", "wind") else None, "bucket_book": "draftkings" if tier in ("opener", "wind") else None,
         "best": "draftkings", "beats_sharp": "draftkings" if tier == "price" else None,
         "books": books or [{"book": "draftkings", "line": now, "odds": -110.0, "odds_net": -110.0, "ev_line": -0.04,
                             "ev": -0.03, "stake": 0.02 if tier == "price" else 0.0, "p_push": 0.0, "mine": True}]}
    g = {"id": "2026_15_A_B", "market": {key: now}, "model": {"total" if market == "Total" else "margin": model},
         "open": {key: opened}, "bets": [b]}
    return g, b


def _p(q, lift=0.0):
    dec = float(O.american_to_decimal(q["odds_net"]))
    return (q["ev_line"] + 1 - q.get("p_push", 0.0)) / dec + lift


def test_wind_under_line_limit_is_the_last_line_before_the_wind_is_priced():
    g, b = _game("wind", now=41.5, opened=40.5)
    assert S.bet_to([g], "nfl") == 1
    assert b["bet_to"]["line"] == 39.5          # priced once the total has dropped 1.5 from 40.5, at 39.0
    assert b["bet_to"]["basis"] == "bucket"


def test_bucket_price_limit_is_the_worst_price_that_still_sizes_a_stake():
    g, b = _game("wind")
    S.bet_to([g], "nfl")
    am = b["bet_to"]["books"]["draftkings"]["odds"]
    q = b["books"][0]
    p = _p(q, b["bucket_lift"])
    assert p * float(O.american_to_decimal(am)) > 1           # still a stake at the limit
    assert p * float(O.american_to_decimal(am - 1)) <= 1      # one cent worse: no stake


def test_opener_over_line_limit_is_where_the_market_has_taken_it():
    g, b = _game("opener", side="over", now=42.0, opened=48.0, model=54.64)
    S.bet_to([g], "cfb")
    assert b["bet_to"]["line"] == 51.5          # taken at 52 (moved > 0.5 from 48 and under 3 from 54.64)


def test_spread_limit_is_given_as_the_sides_own_line():
    # away side, home margin 3.0 (home -3): the away bettor's line is +3; worse for him is the home margin falling
    g, b = _game("opener", side="away", market="Spread", now=3.0, opened=4.0, model=1.0)
    S.bet_to([g], "nfl")
    assert b["bet_to"]["line"] == 3.0          # at a home margin of 2.5 the gap to the model (1.0) is under 2: taken


def test_price_bet_limit_still_beats_the_sharp_number_by_price_min():
    q = {"book": "draftkings", "line": 41.5, "odds": +105.0, "odds_net": 105.0, "ev_line": 0.03, "ev": 0.01,
         "stake": 0.02, "p_push": 0.0, "mine": True}
    g, b = _game("price", books=[q])
    S.bet_to([g], "nfl")
    assert b["bet_to"]["line"] is None and b["bet_to"]["basis"] == "price"
    am = b["bet_to"]["books"]["draftkings"]["odds"]
    p = _p(q)
    assert p * float(O.american_to_decimal(am)) - 1 >= S.PRICE_MIN - 1e-12
    assert p * float(O.american_to_decimal(am - 1)) - 1 < S.PRICE_MIN


def test_unstaked_bets_and_other_books_get_nothing():
    g, b = _game("wind")
    b["bucket_stake"] = 0.0
    S.bet_to([g], "nfl")
    assert "bet_to" not in b
    q = dict(b["books"][0], book="kalshi")
    g, b = _game("wind", books=[q])
    S.bet_to([g], "nfl")
    assert b["bet_to"]["books"] == {}            # Kalshi keeps its own ceiling


def test_worst_american_rounds_to_a_price_that_still_qualifies():
    for d in (1.7781, 1.95, 2.0, 2.0501, 3.3333):
        am = S._worst_american(d)
        assert float(O.american_to_decimal(am)) >= d
        assert float(O.american_to_decimal(am - 1)) < d


def test_alert_takes_a_bucket_bet_by_the_buckets_chance_not_the_models():
    g, b = _game("wind")                          # model EV negative, bucket chance positive
    q = b["books"][0]
    assert q["ev"] < 0 and K.qualifies(b, q)
    b["bucket_lift"] = 0.0                       # no bucket edge left: not a bet
    assert not K.qualifies(b, q)


def test_alert_bet_to_line():
    g, b = _game("wind")
    S.bet_to([g], "nfl")
    t = K.bet_to_line(b, "2026-12-19 14:52")
    assert t.startswith("  bet to: Under 39.5 · DraftKings to -")
    assert t.endswith("prices 9:52 AM ET")
    assert K.bet_to_line({"pick": "x"}, None) is None
