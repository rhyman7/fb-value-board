"""Fix H5 (review F-08, Dec 13, 2026): Past weeks counts the stake the board showed (model, book
or bucket), not only the model stake, which has been 0 since HAIRCUT_CAP = 0."""
import json
from pathlib import Path

from nflmodel import archive as A
from cfbmodel import archive as CA

ROOT = Path(__file__).resolve().parents[1]


def _week():
    bet = lambda side, stake=0.0, bucket=0.0, books=(): {"market": "Spread", "side": side, "pick": side, "odds": -110, "prob": 0.55,
                                                       "stake": stake, "bucket_stake": bucket, "books": [{"book": b, "stake": s} for b, s in books]}
    g = {"id": "g1", "home": "H", "away": "A", "proj": {"margin": 3.0, "total": 44.0}, "market": {"spread": 2.5, "total": 44.5},
         "bets": [bet("home", books=[("fanduel", 0.02), ("draftkings", 0.0)]), bet("away", bucket=0.01)]}
    res = {"home_score": 24, "away_score": 17, "bets": [{"market": "Spread", "side": "home", "result": "W", "units": 0.91, "clv": 0.02},
                                                       {"market": "Spread", "side": "away", "result": "L", "units": -1.0, "clv": -0.01}]}
    return {"games": {"g1": g}, "results": {"g1": res}, "players": {}, "actuals": {}}


def test_shown_stake_takes_model_book_or_bucket():
    assert A.shown_stake({"stake": 0.0, "bucket_stake": 0.0, "books": [{"stake": 0.03}]}) == 0.03
    assert A.shown_stake({"stake": 0.0, "bucket_stake": 0.012, "books": []}) == 0.012
    assert A.shown_stake({"stake": 0.01}) == 0.01
    assert A.shown_stake({"stake": None, "books": None}) == 0.0


def test_book_and_bucket_bets_count_in_the_week():
    for mod in (A, CA):
        r = mod.summarize(_week())
        assert r["bets"] == 2 and r["bet_wlp"] == [1, 1, 0]
        assert abs(r["staked"] - 0.03) < 1e-9 and abs(r["units"] - (0.02 * 0.91 - 0.01)) < 1e-9
        assert r["clv_n"] == 2


def test_page_lists_flagged_bets_by_the_shown_stake():
    for f in ("site/template.html", "site/cfb-template.html"):
        s = (ROOT / f).read_text()
        assert "filter(b => (b.stake || 0) > 0)" not in s and s.count("filter(b => shownStake(b) > 0)") == 2


def test_recent_weeks_are_no_longer_zero():
    for f in ("docs/archive/index.json", "docs/cfb/archive/index.json"):
        wk = {(w["season"], w["week"]): w for w in json.loads((ROOT / f).read_text())["weeks"]}
        assert any(w["bets"] > 0 for (s, n), w in wk.items() if s == 2026 and 10 <= n <= 14), f
