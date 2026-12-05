"""Prop coverage rules (scripts/props_coverage.py, fix C3): the status page and the Watchdog read them."""
import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

spec = importlib.util.spec_from_file_location("props_coverage", Path(__file__).resolve().parent.parent / "scripts" / "props_coverage.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
UTC = timezone.utc
iso = P._iso


def game(ko, pricing=None, close=None, posted=True):
    return {"label": "A at B", "kickoff": iso(ko), "pricing": iso(pricing), "close": iso(close), "posted": posted}


def test_nfl_pricing_is_due_after_the_daily_run_that_had_the_game_inside_3_days():
    ko = datetime(2026, 12, 6, 18, 0, tzinfo=UTC)                       # Sunday 1 pm ET
    thu = datetime(2026, 12, 3, 16, 0, tzinfo=UTC)                     # Thursday's run: 77 h out, not due
    assert P.judge("nfl", game(ko), thu)["pricing"] == "pending"
    fri = datetime(2026, 12, 4, 16, 0, tzinfo=UTC)                     # Friday's run + 3 h: due
    assert P.judge("nfl", game(ko), fri)["pricing"] == "missing"
    assert P.judge("nfl", game(ko, pricing=fri - timedelta(hours=3)), fri)["pricing"] == "ok"
    early = datetime(2026, 12, 4, 14, 0, tzinfo=UTC)                   # inside the 3-hour grace: not yet
    assert P.judge("nfl", game(ko), early)["pricing"] == "pending"


def test_nfl_close_missed_early_or_ok():
    ko = datetime(2026, 12, 6, 18, 0, tzinfo=UTC)
    after = ko + timedelta(minutes=10)
    assert P.judge("nfl", game(ko), ko - timedelta(minutes=20))["close"] == "pending"
    assert P.judge("nfl", game(ko), after)["close"] == "missed"
    assert P.judge("nfl", game(ko, close=ko - timedelta(minutes=12)), after)["close"] == "ok"
    assert P.judge("nfl", game(ko, close=ko - timedelta(hours=3)), after)["close"] == "early"


def test_college_none_posted_and_no_close():
    ko = datetime(2026, 12, 5, 17, 0, tzinfo=UTC)
    now = ko + timedelta(minutes=5)
    assert P.judge("cfb", game(ko, posted=False), now)["pricing"] == "none_posted"
    assert P.judge("cfb", game(ko, pricing=ko - timedelta(hours=20)), now)["close"] == "no_close"
    assert P.judge("cfb", game(ko, pricing=ko - timedelta(hours=20), close=ko - timedelta(hours=4)), now)["close"] == "ok"


def test_stale_only_when_a_game_is_due():
    built = datetime(2026, 12, 4, 23, 0, tzinfo=UTC)
    b = {"board_built": iso(built), "newest_price": iso(built - timedelta(hours=30)),
         "games": [game(built + timedelta(hours=40))]}
    assert P.stale(b, "nfl", built)
    b["newest_price"] = iso(built - timedelta(hours=2))
    assert not P.stale(b, "nfl", built)
    b["newest_price"] = iso(built - timedelta(hours=30)); b["games"] = [game(built + timedelta(days=8))]
    assert not P.stale(b, "nfl", built)
