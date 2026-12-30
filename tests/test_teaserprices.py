"""The real teaser prices (nflmodel/teaserprices.py)."""
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from nflmodel import teaserlog, teaserprices as P

ROOT = Path(__file__).resolve().parents[1]
NOW = dt.datetime(2026, 12, 30, 12, tzinfo=dt.timezone.utc)


def leg(team, teased, ko):
    return {"game_id": f"g_{team}", "side": "home", "team": team, "line": teased - 6, "teased": teased, "kickoff": ko}


def pick(a, b, book="fanduel", ko="2027-01-03T18:00Z", at="2026-12-22 21:43"):
    legs = [leg(*a, ko), leg(*b, "2027-01-03T21:25Z" if ko == "2027-01-03T18:00Z" else ko)]
    return {"row_id": f"nfl_wong_teaser|{a[0]}+{b[0]}", "track": "nfl_wong_teaser", "at": at, "book": book, "kickoff": ko, "odds": -120.0,
            "pick": f"{a[0]} {a[1]:+g} and {b[0]} {b[1]:+g}", "legs": json.dumps(legs)}


@pytest.fixture
def files(tmp_path):
    rows = [pick(("BAL", 8.5), ("PIT", 7.5), ko="2026-11-22T18:00Z"), pick(("NO", 7.5), ("TEN", 7.5)), pick(("NYJ", 8.5), ("LV", 8.5), "draftkings"),
            {"row_id": "nfl_spread_open|x", "track": "nfl_spread_open"}]
    p = tmp_path / "picks.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return tmp_path, p


def rows(root):
    return pd.read_csv(root / "nfl_prices.csv")


def test_a_good_entry_saves_a_row_per_book(files):
    root, p = files
    out = P.add({"teaser": "no ten", "fanduel_price": "\u2212134", "draftkings_price": "-120", "draftkings_numbers": "+8.5 7.5"}, root, p, NOW)
    r = rows(root)
    assert list(r.columns) == P.COLS and r["book"].tolist() == ["fanduel", "draftkings"] and r["price"].tolist() == [-134, -120]
    assert r["matches_pick"].tolist() == [1, 0] and r["leg1_teased"].tolist() == [7.5, 8.5]
    assert P.said(out) == "NO +7.5 and TEN +7.5: FanDuel -134, DraftKings -120 at NO +8.5 and TEN +7.5"
    assert not {"stake", "bet", "placed", "boost"} & set(r.columns)


@pytest.mark.parametrize("entry, why", [
    ({"teaser": "", "fanduel_price": "-120"}, "two teams"),                       # two still to play
    ({"teaser": "BAL PIT", "fanduel_price": "-120"}, "already kicked off"),
    ({"teaser": "DAL NYG", "fanduel_price": "-120"}, "No published"),
    ({"teaser": "NO TEN", "fanduel_price": "120"}, "sign"),
    ({"teaser": "NO TEN", "fanduel_price": "-250"}, "outside"),
    ({"teaser": "NO TEN", "fanduel_price": "+130"}, "outside"),
    ({"teaser": "NO TEN"}, "No price"),
    ({"teaser": "NO TEN", "fanduel_price": "-120", "draftkings_numbers": "7.5 7.5"}, "no price"),
    ({"teaser": "NO TEN", "fanduel_price": "-120", "fanduel_numbers": "8.5"}, "type both"),
    ({"teaser": "NO TEN", "fanduel_price": "-120", "fanduel_numbers": "85 7.5"}, "type both"),
    ({"teaser": "NO TEN", "fanduel_price": "-120", "draftkings_price": "x"}, "sign"),        # one bad book saves neither
])
def test_refusals_write_nothing(files, entry, why):
    root, p = files
    with pytest.raises(P.Refused, match=why):
        P.add(entry, root, p, NOW)
    assert not (root / "nfl_prices.csv").exists()


def test_blank_means_the_only_one_still_to_play(files):
    _, p = files
    ts = P.teasers(p)
    assert P.find("", ts[:2], NOW)["row_id"] == "nfl_wong_teaser|NO+TEN"
    assert P.find("Ten and NO", ts, NOW)["row_id"] == "nfl_wong_teaser|NO+TEN"


def test_teased_numbers_keep_their_sign(files):
    root, p = files
    P.add({"teaser": "NO TEN", "fanduel_price": "-120", "fanduel_numbers": "\u22121.5 +8.5", "draftkings_price": "-120", "draftkings_numbers": "3, 8.5"}, root, p, NOW)
    r = rows(root)
    assert r["leg1_teased"].tolist() == [-1.5, 3.0] and r["leg2_teased"].tolist() == [8.5, 8.5] and r["matches_pick"].tolist() == [0, 0]
    with pytest.raises(P.Refused, match="space between"):
        P.add({"teaser": "NO TEN", "fanduel_price": "-120", "fanduel_numbers": "7.5-8.5"}, root, p, NOW)


def test_the_read(files):
    root, p = files
    res = root / "res.csv"
    b = P.block(root, p, res, NOW)
    assert b["published"] == 2 and b["no_price"] == 2 and b["pick_book"] == {"n": 0, "read": 0, "carried": 0}    # no price yet; November's teaser isn't counted
    P.add({"teaser": "NO TEN", "fanduel_price": "-120", "draftkings_price": "-110"}, root, p, NOW)
    P.add({"teaser": "NO TEN", "fanduel_price": "-140"}, root, p, NOW)                      # a correction
    P.add({"teaser": "NYJ LV", "fanduel_price": "-130", "draftkings_price": "-130", "draftkings_numbers": "8.5 7.5"}, root, p, NOW)
    pd.DataFrame({"row_id": ["nfl_wong_teaser|NO+TEN", "nfl_wong_teaser|NYJ+LV"], "result": ["W", "L"], "close_prob": [0.6, 0.5]}).to_csv(res, index=False)
    b = P.block(root, p, res, NOW)
    assert b["no_price"] == 1 and b["readings"] == 5 and b["other_numbers"] == 1
    own = b["pick_book"]                                                                    # NYJ/LV is DraftKings' pick, read at other numbers: not filled in
    assert own["n"] == 1 and own["read"] == 1 and own["average_price"] == -140 and own["at_-120_or_better"] == 0
    assert own["at_the_real_price"] == {"units": 0.71, "roi": 0.7143, "clv": 0.0286, "clv_n": 1}
    assert own["at_-120"] == {"units": 0.83, "roi": 0.8333, "clv": 0.1, "clv_n": 1}
    assert b["books"]["fanduel"]["n"] == 2 and b["books"]["fanduel"]["at_the_real_price"]["units"] == -0.29
    assert b["books"]["draftkings"]["average_price"] == -110 and b["prices_read"]["fanduel"] == [-140, -130, -120]
    json.dumps(b, allow_nan=False)


def test_a_price_is_carried_forward_only(files):
    root, p = files
    d = pd.read_csv(p)
    ko = "2027-01-10T18:00Z"
    late = [pick(("MIA", 8.5), ("CHI", 7.5), ko=ko, at="2027-01-05 21:00"), pick(("SEA", 8.5), ("ARI", 7.5), ko="2027-03-20T18:00Z", at="2027-03-01 21:00")]
    pd.concat([d, pd.DataFrame(late)]).to_csv(p, index=False)
    assert P.said(P.add({"teaser": "check", "fanduel_price": "-134"}, root, p, NOW)) == "Price check: FanDuel -134"
    r = rows(root)
    assert r["row_id"].tolist() == ["price_check"] and r["leg1_teased"].isna().all() and r["matches_pick"].tolist() == [0]
    b = P.block(root, p, root / "none.csv", NOW)
    own = b["pick_book"]                             # not back to December's two, not on to March's (over 45 days)
    assert b["published"] == 4 and own["n"] == 1 and own["carried"] == 1 and own["read"] == 0 and own["average_price"] == -134 and b["no_price"] == 3
    assert b["other_numbers"] == 0 and b["standing"] == {"fanduel": {"price": -134, "at": "2026-12-30 12:00"}, "draftkings": None} and len(rows(root)) == 1
    P.add({"teaser": "MIA CHI", "fanduel_price": "-120"}, root, p, NOW + dt.timedelta(days=7))          # a real reading wins over the carried one
    own = P.block(root, p, root / "none.csv", NOW)["pick_book"]
    assert own["read"] == 1 and own["carried"] == 0 and own["average_price"] == -120
    with pytest.raises(P.Refused, match="no teased numbers"):
        P.add({"teaser": "CHECK", "fanduel_price": "-120", "fanduel_numbers": "8.5 8.5"}, root, p, NOW)


def test_the_price_check_reminder(files):
    root, p = files
    before = root / "before.json"

    def at(prev, now):
        before.write_text(json.dumps({"built": (NOW + dt.timedelta(days=prev)).strftime("%Y-%m-%d %H:%M UTC")}))
        return P.reminder(before, root, NOW + dt.timedelta(days=now))
    assert at(27.9, 28.1) == ""                                                             # nothing read yet
    P.add({"teaser": "CHECK", "fanduel_price": "-134", "draftkings_price": "-120"}, root, p, NOW)
    assert at(0, 1) == "" and at(27, 27.9) == "" and at(28.1, 28.3) == ""                   # sent once, by the build that passes the mark
    m = at(27.9, 28.1)
    assert m.startswith("Check the teaser price: FanDuel and DraftKings\n") and "FanDuel -134 (read Dec 30)" in m and "CHECK" in m
    assert at(41, 43) and at(20, 250)                                                       # again before it lapses; late after the summer
    P.add({"teaser": "CHECK", "fanduel_price": "-134"}, root, p, NOW + dt.timedelta(days=20))
    assert at(27.9, 28.1).startswith("Check the teaser price: DraftKings\n")                # each book on its own clock
    before.write_text("{}")
    assert P.reminder(before, root, NOW + dt.timedelta(days=28)) == "" and P.reminder(root / "none.json", root, NOW) == ""


def test_push_names_only_new_teasers(files):
    root, p = files
    d = pd.read_csv(p)
    old = root / "old.csv"
    d[~d["row_id"].str.contains("NO")].to_csv(old, index=False)
    m = P.message(old, p, NOW, root)
    assert m.startswith("NFL teaser published") and "NO +7.5 and TEN +7.5 (FanDuel), first kickoff Sun Jan 3, 1:00 PM ET. Type: NO TEN" in m
    assert "No price on file for FanDuel or DraftKings" in m and "carried" not in m
    P.add({"teaser": "CHECK", "fanduel_price": "-134"}, root, p, NOW)
    m = P.message(old, p, NOW, root)
    assert "Price carried forward: FanDuel -134. Nothing to enter" in m and "No price on file for DraftKings:" in m
    assert "NYJ" not in m and P.message(p, p, NOW) == "" and P.message(root / "none.csv", p, NOW) == ""


def test_a_failure_never_stops_the_teaser_log(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr(P, "block", boom)
    assert "prices" not in teaserlog.update([], 2026, {}, {}, tmp_path)
    assert (tmp_path / "nfl_record.json").exists()


def test_the_records_check_covers_the_file():
    sys.path.insert(0, str(ROOT / "scripts"))
    import records_rules as R

    class T:
        def __init__(self, price):
            self.price = price

        def rows(self, path):
            return [{"row_id": "a", "track": "nfl_wong_teaser"}] if "picks" in path else [{"at": "", "row_id": "a", "book": "fanduel", "price": self.price}]
    assert R.teaser_prices(T("-120")) == [] and len(R.teaser_prices(T("-1200"))) == 1


def test_the_workflows():
    up = (ROOT / ".github/workflows/update.yml").read_text()
    keep, build, push, send = (up.index(x) for x in ('"$RUNNER_TEMP/before_picks.csv"', "- name: Build the", "git push && break", "nflmodel.teaserprices push"))
    assert up.index("before_teasers.json") < build and send < up.index("nflmodel.teaserprices remind")
    assert keep < build < push < send and "continue-on-error: true" in up[push:send]
    f = (ROOT / ".github/workflows/teaser-price.yml").read_text()
    script = f[f.index("run: |"):f.index("- name: Say what happened")]
    assert "${{" not in script and "records_check.py" in script and "\nconcurrency:" not in f and "timeout-minutes" in f


def test_the_boards_price_is_the_better_one_on_file(files):
    root, p = files
    assert P.board_price(root, NOW) is None
    P.add({"teaser": "CHECK", "fanduel_price": "-134", "draftkings_price": "-135"}, root, p, NOW)
    b = P.board_price(root, NOW)
    assert (b["price"], b["book"]) == (-134, "fanduel") and [(x["book"], x["price"], x["at"]) for x in b["books"]] == [("fanduel", -134, "2026-12-30 12:00"), ("draftkings", -135, "2026-12-30 12:00")]
    P.add({"teaser": "CHECK", "draftkings_price": "+100"}, root, p, NOW + dt.timedelta(days=40))
    assert P.board_price(root, NOW + dt.timedelta(days=41))["price"] == 100
    late = P.board_price(root, NOW + dt.timedelta(days=50))
    assert [x["book"] for x in late["books"]] == ["draftkings"]                                    # FanDuel's lapsed
    assert P.board_price(root, NOW + dt.timedelta(days=90)) is None


def test_alerts_and_the_page_use_the_boards_price():
    import run_market as RM
    t, e = {"line": 8.5, "prob": 0.745, "wong": True, "clears": True}, {"market": "Spread", "side": "home"}
    assert RM._tease_txt(t, e) == "6-pt tease to +8.5 (74%, Wong, clears -120)"
    assert RM._tease_txt(t, {**e, "tease_px": -134}) == "6-pt tease to +8.5 (74%, Wong)"
    assert RM._tease_txt({**t, "prob": 0.76}, {**e, "tease_px": -134}).endswith("clears -134)")
    page = (ROOT / "site/template.html").read_text()
    assert "73.9" not in page and "0.739" not in page and "tz.clears" not in page and page.count("TBE") > 5
