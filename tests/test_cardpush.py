"""The card-change push (nflmodel/cardpush.py, review item N7)."""
import copy
import datetime as dt
from pathlib import Path

from nflmodel import cardpush as P

ROOT = Path(__file__).resolve().parents[1]
NOW = dt.datetime(2026, 12, 23, 18, tzinfo=dt.timezone.utc)


def _board(kickoff="2026-12-27T18:00Z", **kw):
    """One price bet, staked at DraftKings, FanDuel qualifying too, Kalshi with a ceiling."""
    q = lambda book, odds, ev, **x: {"book": book, "line": None, "odds": odds, "odds_net": odds, "ev": 0.0, "ev_line": ev, "stake": 0.01, **x}
    b = {"market": "Moneyline", "side": "away", "pick": "LAC ML", "tier": "price", "best": "draftkings", "beats_sharp": "draftkings", "stake": 0.01,
         "odds": -199, "ev": 0.0, "books": [q("draftkings", -199, 0.02), q("fanduel", -200, 0.015), q("kalshi", -210, 0.0, post_at=66)],
         "bet_to": {"line": None, "books": {"fanduel": {"line": None, "odds": -203}}, "basis": "price"}, **kw}
    return {"slate": {"games": [{"id": "2026_16_LAC_MIA", "away": "LAC", "home": "MIA", "kickoff": kickoff, "anchor": "pinnacle",
                                 "market": {"spread": -4.5, "total": 41.5}, "bets": [b]}]}}


def _bet(d):
    return d["slate"]["games"][0]["bets"][0]


def _after(**kw):
    d = copy.deepcopy(_board())
    _bet(d).update(kw)
    return d


def _run(after, before=None):
    return P.changes(before or _board(), after, "nfl", NOW)


def test_no_change_sends_nothing():
    ch = _run(_board())
    assert ch == {"left": [], "passed": [], "ceiling": []} and P.message(ch, "nfl") == ""


def test_a_bet_that_leaves_the_card():
    ch = _run(_after(tier=None))
    assert len(ch["left"]) == 1 and not ch["passed"] and not ch["ceiling"]
    assert "LAC@MIA LAC ML (Sun 1:00 PM): was -199 DraftKings" in ch["left"][0] and "beats Pinnacle" in ch["left"][0] and "66¢" in ch["left"][0]
    assert P.message(ch, "nfl").splitlines()[0] == "NFL card changed: 1 left"
    held = _after(price_hold=True)
    for q in _bet(held)["books"]:
        q["stake"] = 0.0
    _bet(held)["stake"] = 0.0
    assert "tracked only" in _run(held)["left"][0]
    gone = _board()
    gone["slate"]["games"][0]["id"] = "2026_16_X_Y"
    assert "no longer on the board" in _run(gone)["left"][0]


def test_a_book_past_its_bet_to_number_is_reported_once():
    now = _after()
    _bet(now)["books"][1].update(odds=-210, ev_line=-0.005)
    ch = _run(now)
    assert ch["passed"] == ["LAC@MIA LAC ML (Sun 1:00 PM): FanDuel is now -210, past -203. Still a bet at DraftKings, LAC ML -199."] and not ch["left"]
    assert not _run(copy.deepcopy(now), now)["passed"]                # still past it at the next build: said once


def test_kalshi_ceiling_moves_of_two_cents_or_a_new_line():
    for post, want in ((65, 0), (64, 1), (68, 1), (None, 1)):
        now = _after()
        _bet(now)["books"][2]["post_at"] = post
        assert len(_run(now)["ceiling"]) == want, post
    now = _after()
    _bet(now)["books"][2]["line"] = 1.5
    assert "old line" in _run(now)["ceiling"][0]


def test_kalshi_ceiling_says_resting_and_fills_now():
    """Second review F15: the push gives both ceilings; a quote from before `take_at` keeps the old words."""
    def line(post, take, was_take=64):
        old, now = _board(), _after()
        _bet(old)["books"][2]["take_at"] = was_take
        _bet(now)["books"][2].update(post_at=post, take_at=take)
        return _run(now, old)["ceiling"][0]
    assert line(63, 61).endswith("Kalshi resting order up to 63¢, or 61¢ if it fills now (was 66¢ and 64¢).")
    assert line(63, 63).endswith("Kalshi up to 63¢, resting or filling now (was 66¢ and 64¢).")
    assert line(2, None, 66).endswith("Kalshi resting order only, up to 2¢ (was 66¢).")
    now = _after()
    _bet(now)["books"][2]["post_at"] = 63
    assert _run(now)["ceiling"][0].endswith("pay no more than 63¢ (was 66¢).")


def test_what_is_not_reported():
    assert not any(P.changes(_board("2026-12-23T17:00Z"), _after(tier=None), "nfl", NOW).values())      # kicked off
    assert not any(P.changes(_after(tier=None), _board(), "nfl", NOW).values())                          # joined the card
    assert not any(_run({"slate": {"games": []}}).values())                                             # an empty board
    assert not any(P.changes(_board(tier="model"), _after(tier=None), "nfl", NOW).values())              # never on the NFL card


def test_both_builds_send_it_after_the_push():
    for f, lg, data in (("update", "nfl", "docs/data.json"), ("update-cfb", "cfb", "docs/cfb/data.json")):
        t = (ROOT / ".github" / "workflows" / f"{f}.yml").read_text()
        keep, build, push, send = (t.index(x) for x in (f'cp {data} "$RUNNER_TEMP/before.json"', "- name: Build the", "git push && break", f"nflmodel.cardpush --league {lg}"))
        assert keep < build < push < send and "continue-on-error: true" in t[push:send]
