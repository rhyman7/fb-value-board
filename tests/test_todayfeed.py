"""The Today page's feed (nflmodel/todayfeed.py, review item N3): it must list the Best bets card."""
import datetime as dt

import pandas as pd

from nflmodel import bestbets, todayfeed as T

NOW = dt.datetime(2026, 12, 20, 17, 0, tzinfo=dt.timezone.utc)


def _bet(book="draftkings", stake=0.01, tier="wind", market="Total", **kw):
    q = {"book": book, "line": 41.5, "odds": -110, "odds_net": -110, "ev": 0.01, "ev_line": 0.02, "stake": stake, "post_at": 52 if book == "kalshi" else None, **({"take_at": 50} if book == "kalshi" else {})}
    return {"market": market, "side": "under", "pick": "Under 42", "tier": tier, "odds": -110, "ev": 0.01, "stake": stake,
            "best": book, "books": [q], **kw}


def _data(bets, derivs=(), ko="2026-12-20T18:00Z"):
    return {"meta": {"generated": "2026-12-20 16:50 UTC", "inputs": {"market": "2026-12-20 14:52"}, "colors": {"CLE": ["#111111", "#222222"]}},
            "slate": {"games": [{"id": "2026_15_CLE_NYG", "kickoff": ko, "away": "CLE", "home": "NYG", "market": {"spread": 3, "total": 42},
                                 "bets": list(bets), "derivs": list(derivs)}]}}


def test_card_bets_and_held_sides():
    f = T.build("nfl", _data([_bet("kalshi", bet_to={"line": 39.5, "books": {}}), _bet(tier="opener", stake=0, opener_hold=True, tracked=True),
                              _bet(tier="model"), _bet(tier=None)], [_bet(tier="price", stake=0, price_hold=True, deriv_hold=True)]), now=NOW)
    assert [(r["stake"] > 0, r["hold"]) for r in f["bets"]] == [(True, None), (False, "opener"), (False, "deriv")]
    b = f["bets"][0]
    assert (b["book"], b["line"], b["post_at"], b["bet_to"]["line"]) == ("kalshi", 41.5, 52, 39.5)
    assert b["take_at"] == 50 and "take_at" not in f["bets"][1]          # F15: the fills-now ceiling rides with the resting one
    assert f["prices"] == "2026-12-20 14:52" and f["games"] == [["2026_15_CLE_NYG", "2026-12-20T18:00Z"]] and list(f["colors"]) == ["CLE"]


def test_college_model_tier_follows_the_card():
    b = _bet(tier="model")
    assert bestbets.on_card(b, "cfb") and len(T.build("cfb", _data([b]), now=NOW)["bets"]) == 1


def test_another_book_never_shows():
    assert T.build("nfl", _data([_bet("betmgm"), _bet("betmgm", tier="opener", stake=0, opener_hold=True)]), now=NOW)["bets"] == []


def test_kicked_off_game_keeps_the_card_at_kickoff(tmp_path):
    before = T.build("nfl", _data([_bet(), _bet(tier="opener", stake=0, opener_hold=True, market="Spread")]), now=NOW)
    row = {c: None for c in bestbets.COLS} | {"row_id": "2026_15_CLE_NYG|Total|under", "at": "2026-12-20 16:50", "game_id": "2026_15_CLE_NYG", "season": 2026,
           "kickoff": "2026-12-20T18:00Z", "market": "Total", "side": "under", "pick": "Under 42", "tier": "wind", "book": "draftkings",
           "line": 41.5, "odds": -110, "odds_net": -110, "stake": 0.01, "on_card": 1}
    p = tmp_path / "bestbets.csv"
    pd.DataFrame([row], columns=bestbets.COLS).to_csv(p, index=False)
    after = NOW + dt.timedelta(hours=3)
    gone = {**_data([]), "slate": {"games": []}}                       # the board has dropped the game
    f = T.build("nfl", gone, before, bestbets.final(p, after), after)
    assert [(r["stake"], r["hold"], r["away"], r["home"]) for r in f["bets"]] == [(0.0, "opener", "CLE", "NYG"), (0.01, None, "CLE", "NYG")]
    assert f["games"] == before["games"] and f["colors"] == before["colors"]
    late = NOW + dt.timedelta(days=2)
    assert T.build("nfl", gone, f, bestbets.final(p, late), late)["bets"] == []


def test_write_survives_no_file(tmp_path):
    p = T.write("nfl", _data([_bet()]), tmp_path / "none.csv", tmp_path, NOW)
    assert p.name == "today_nfl.json" and p.exists()
