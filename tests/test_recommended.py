"""The Recommended list (nflmodel/recommended.py): the rules as approved on Nov 20, 2026."""
import datetime as dt
import json

import pandas as pd
import pytest

from nflmodel import recommended as R

NOW = dt.datetime(2026, 11, 23, 12, 0, tzinfo=dt.timezone.utc)
KO = pd.Timestamp("2026-11-29T18:00Z")


def quote(book, line, odds, ev_line=None):
    return {"book": book, "line": line, "odds": odds, "odds_net": odds, "ev_line": ev_line}


def bet(market, side, books, gap=0.0, opener_gap=None):
    return {"market": market, "side": side, "pick": "x", "books": books, "gap": gap, "opener_gap": opener_gap}


def game(gid, margin, total, bets, week=12, mtotal=44.5, **kw):
    away, home = gid.split("_")[2:4]
    kw.setdefault("anchor", "pinnacle")                   # the sharp book priced it, unless a test says not
    return {"id": gid, "week": week, "home": home, "away": away, "market": {"spread": 3.0, "total": mtotal},
            "model": {"margin": margin, "total": total}, "opening_spread": 3.0, "opening_total": mtotal, "bets": bets, **kw}


@pytest.fixture(autouse=True)
def teaser_price_ok(monkeypatch, request):
    """Both books' teaser price qualifies, except in the tests of the price itself."""
    if "real_price" not in request.keywords:
        monkeypatch.setattr(R, "teaser_books", lambda now=None: R.SPORTSBOOKS)


def test_opener_pick_takes_the_better_book_and_needs_two_points_there():
    # home favoured by 3 at the open, the model says 6: home -3 at FanDuel is 3 points off, DraftKings' -4.5 only 1.5
    g = game("2026_12_AAA_BBB", 6.0, 44.0, [
        bet("Spread", "home", [quote("draftkings", -4.5, -110), quote("fanduel", -3.0, -112), quote("betmgm", -2.5, -110)], opener_gap=3.0),
        bet("Spread", "away", [quote("draftkings", 4.5, -110)], opener_gap=-3.0)])
    got = R.opener_picks(g, "nfl")
    assert [(t, b["side"], q["book"]) for t, b, q, _ in got] == [("nfl_spread_open", "home", "fanduel")]
    # every book has moved to within 2 points of the model: no pick, though it was 3 off the opener
    g2 = game("2026_12_AAA_BBB", 6.0, 44.0, [bet("Spread", "home", [quote("draftkings", -4.5, -110)], opener_gap=3.0)])
    assert R.opener_picks(g2, "nfl") == []
    # another book alone never makes a pick
    g3 = game("2026_12_AAA_BBB", 6.0, 44.0, [bet("Spread", "home", [quote("betmgm", -3.0, -110)], opener_gap=3.0)])
    assert R.opener_picks(g3, "nfl") == []


def test_college_rules_week_five_and_totals_at_three():
    books = [quote("draftkings", -3.0, -110)]
    early = game("2026_05_AAA_BBB", 6.0, 50.0, [bet("Spread", "home", books, opener_gap=3.0)], week=4)
    later = game("2026_05_AAA_BBB", 6.0, 50.0, [bet("Spread", "home", books, opener_gap=3.0)], week=5)
    assert R.opener_picks(early, "cfb") == [] and len(R.opener_picks(later, "cfb")) == 1
    tot = game("2026_02_CCC_DDD", 0.0, 51.5, [bet("Total", "over", [quote("fanduel", 48.5, -110)], opener_gap=3.0),
                                    bet("Total", "under", [quote("fanduel", 48.5, -110)], opener_gap=-3.0)], week=2, mtotal=48.5)
    assert [(t, b["side"]) for t, b, _, _ in R.opener_picks(tot, "cfb")] == [("cfb_total_open", "over")]
    assert R.opener_picks(tot, "nfl") == []                    # NFL totals are not a track
    final = game("2026_18_AAA_BBB", 6.0, 44.0, [bet("Spread", "home", books, opener_gap=3.0)], final_week=True)
    assert R.opener_picks(final, "nfl") == []


def test_price_pick_needs_one_of_the_two_books_and_the_model_on_its_side():
    b_ok = bet("Spread", "home", [quote("draftkings", -3.0, -105, ev_line=0.02), quote("betmgm", -3.0, 100, ev_line=0.05)], gap=0.5)
    b_no = bet("Total", "over", [quote("fanduel", 44.5, -105, ev_line=0.02)], gap=-0.5)       # the model is on the other side
    b_thin = bet("Moneyline", "home", [quote("fanduel", None, -150, ev_line=0.005)], gap=0.5)
    got = R.price_picks(game("2026_12_AAA_BBB", 3.5, 44.0, [b_ok, b_no, b_thin]))
    assert [(b["market"], q["book"]) for _, b, q, _ in got] == [("Spread", "draftkings")]


def test_price_pick_needs_a_pinnacle_line():
    # fix H3 (Dec 13, 2026): on a consensus-anchored game ev_line is against an average nobody can bet
    b_ok = bet("Moneyline", "away", [quote("fanduel", None, -370, ev_line=0.02)], gap=0.5)
    assert R.price_picks(game("2026_15_SEA_PHI", -8.8, 44.0, [b_ok], anchor="consensus")) == []
    bare = game("2026_15_SEA_PHI", -8.8, 44.0, [b_ok]); bare.pop("anchor")
    assert R.price_picks(bare) == []                                                        # no anchor recorded: consensus
    assert len(R.price_picks(game("2026_15_SEA_PHI", -8.8, 44.0, [b_ok], anchor="pinnacle"))) == 1
    # the opener tracks are not affected by the anchor
    g = game("2026_12_AAA_BBB", 6.0, 44.0, [bet("Spread", "home", [quote("fanduel", -3.0, -112)], opener_gap=3.0)], anchor="consensus")
    assert len(R.opener_picks(g, "nfl")) == 1


def test_record_is_written_once_and_never_changes(tmp_path):
    g = game("2026_12_AAA_BBB", 6.0, 44.0, [bet("Spread", "home", [quote("fanduel", -3.0, -112)], opener_gap=3.0)])
    assert R.record_games([g], "nfl", 2026, {g["id"]: KO}, "b1", NOW, tmp_path) == 1
    g["bets"][0]["books"] = [quote("draftkings", -2.5, -105)]                       # a better number later: the pick stays as published
    assert R.record_games([g], "nfl", 2026, {g["id"]: KO}, "b2", NOW + dt.timedelta(hours=5), tmp_path) == 0
    assert R.record_games([g], "nfl", 2026, {g["id"]: KO}, "b3", KO.to_pydatetime() + dt.timedelta(hours=1), tmp_path) == 0
    row = pd.read_csv(R.picks_path("nfl", tmp_path)).iloc[0]
    assert (row["book"], row["line"], row["odds"], row["pick"], row["built"]) == ("fanduel", -3.0, -112.0, "BBB -3", "b1")
    late = game("2026_12_CCC_DDD", 6.0, 44.0, [bet("Spread", "home", [quote("fanduel", -3.0, -112)], opener_gap=3.0)])
    assert R.record_games([late], "nfl", 2026, {late["id"]: KO}, "b4", KO.to_pydatetime(), tmp_path) == 0     # kicked off: nothing


def test_teasers_pair_two_games_at_one_book_and_grade_at_minus_120(tmp_path):
    def dog(gid, mtotal=44.5):
        return game(gid, 0.0, 44.0, [bet("Spread", "away", [quote("fanduel", 2.5, -110), quote("draftkings", 3.0, -115)]),
                                     bet("Spread", "home", [quote("fanduel", -2.5, -110)])], mtotal=mtotal)
    gs = [dog("2026_12_AAA_BBB"), dog("2026_12_CCC_DDD"), dog("2026_12_EEE_FFF"), dog("2026_12_GGG_HHH", mtotal=50.5)]
    kick = {g["id"]: KO for g in gs}
    assert R.record_games(gs, "nfl", 2026, kick, "b1", NOW, tmp_path) == 1          # three legs: one pair, one left over; 50.5 is out
    row = pd.read_csv(R.picks_path("nfl", tmp_path)).iloc[0]
    legs = json.loads(row["legs"])
    assert row["book"] == "fanduel" and row["odds"] == -120 and [l["teased"] for l in legs] == [8.5, 8.5]
    assert row["pick"] == "AAA +8.5 and CCC +8.5"
    assert R.record_games(gs, "nfl", 2026, kick, "b2", NOW, tmp_path) == 0          # the used games are not paired again
    scores = {"2026_12_AAA_BBB": (27, 20), "2026_12_CCC_DDD": (24, 20)}             # AAA lost by 7, CCC by 4: both inside +8.5
    assert R.grade_games("nfl", scores, root=tmp_path) == 1
    res = pd.read_csv(R.results_path("nfl", tmp_path)).iloc[0]
    assert res["result"] == "W" and abs(res["units"] - 0.8333) < 1e-4


def test_a_held_track_publishes_nothing_new_but_keeps_and_grades_its_picks(tmp_path, monkeypatch):
    props = tmp_path / "props"
    props.mkdir()
    row = {"g": "2026_12_AAA_BBB", "t": "AAA", "alt": False, "snap": "flag", "ko": "2026-11-29T18:00:00Z", "cL": None, "cfo": None, "res": None,
           "id": "p1", "n": "One", "pos": "WR", "s": "rec_yds", "L": 54.5, "po": 0.30, "pu": 0.70, "bk": {"fanduel": [-110, -110]}}
    f = props / "2026_w12.json"
    f.write_text(json.dumps({"props": [row]}))
    monkeypatch.setattr(R, "HELD", set())
    assert R.record_props(2026, "b1", NOW, tmp_path, props) == 1                     # published before the track was stopped
    monkeypatch.setattr(R, "HELD", {"nfl_prop_under"})
    f.write_text(json.dumps({"props": [{**row, "res": "loss"}, {**row, "id": "p2", "n": "Two"}]}))
    assert R.STATUS["nfl_prop_under"] == "held" and R.record_props(2026, "b2", NOW, tmp_path, props) == 0
    assert R.grade_props(2026, NOW, tmp_path, props) == 1
    tr = {t["key"]: t for t in R.summary("nfl", tmp_path, NOW)["tracks"]}["nfl_prop_under"]
    assert (tr["status"], tr["n"], tr["w"]) == ("held", 1, 1)


def test_prop_unders_rule_grade_and_rolling_total(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "HELD", set())                                            # the rule itself, as it will run once the track starts
    props = tmp_path / "props"
    props.mkdir()
    base = {"g": "2026_12_AAA_BBB", "t": "AAA", "alt": False, "snap": "flag", "ko": "2026-11-29T18:00:00Z", "cL": None, "cfo": None, "res": None}
    rows = [
        {**base, "id": "p1", "n": "One", "pos": "WR", "s": "rec_yds", "L": 54.5, "po": 0.30, "pu": 0.70, "bk": {"draftkings": [-110, -114], "fanduel": [-108, -118], "betmgm": [-110, 105]}},
        {**base, "id": "p2", "n": "Two", "pos": "QB", "s": "rush_yds", "L": 20.5, "po": 0.20, "pu": 0.80, "bk": {"fanduel": [-110, -110]}},      # a quarterback's rushing: not in the rule
        {**base, "id": "p3", "n": "Three", "pos": "RB", "s": "carries", "L": 15.5, "po": 0.40, "pu": 0.60, "bk": {"fanduel": [-110, -110]}},     # over chance 40%: not below 35%
        {**base, "id": "p4", "n": "Four", "pos": "RB", "s": "rush_yds", "L": 61.5, "po": 0.30, "pu": 0.70, "bk": {"fanduel": [-115, 100]}},
        {**base, "id": "p5", "n": "Five", "pos": "WR", "s": "receptions", "L": 4.5, "po": 0.30, "pu": 0.70, "alt": True, "bk": {"fanduel": [-110, -110]}},
    ]
    f = props / "2026_w12.json"
    f.write_text(json.dumps({"season": 2026, "week": 12, "props": rows}))
    assert R.record_props(2026, "b1", NOW, tmp_path, props) == 2
    picks = pd.read_csv(R.picks_path("nfl", tmp_path))
    assert list(picks["label"]) == ["One (AAA), receiving yards", "Four (AAA), rushing yards"]
    assert list(picks["book"]) == ["draftkings", "fanduel"] and list(picks["odds"]) == [-114.0, 100.0]
    assert R.record_props(2026, "b2", NOW, tmp_path, props) == 0
    rows[0]["res"], rows[3]["res"] = "loss", "win"                                   # the over lost: the under won; and the reverse
    f.write_text(json.dumps({"season": 2026, "week": 12, "props": rows}))
    assert R.grade_props(2026, NOW, tmp_path, props) == 2 and R.grade_props(2026, NOW, tmp_path, props) == 0
    s = R.summary("nfl", tmp_path, NOW)
    tr = {t["key"]: t for t in s["tracks"]}["nfl_prop_under"]
    assert (tr["w"], tr["l"], tr["to_go"]) == (1, 1, 98)
    assert abs(s["all"]["dollars"] - (8.77 - 10.0)) < 0.01                            # $10 at -114 wins $8.77; the other loses $10
    assert s["weeks"][0]["running"] == s["all"]["dollars"]


def test_a_bet_on_two_tracks_counts_once_in_the_totals(tmp_path):
    g = game("2026_12_AAA_BBB", 6.0, 44.0, [bet("Spread", "home", [quote("fanduel", -3.0, -110, ev_line=0.03)], gap=3.0, opener_gap=3.0)])
    assert R.record_games([g], "nfl", 2026, {g["id"]: KO}, "b1", NOW, tmp_path) == 2    # the opener track and the price track
    assert R.grade_games("nfl", {g["id"]: (30, 20)}, root=tmp_path) == 2
    s = R.summary("nfl", tmp_path, NOW)
    assert s["all"]["graded"] == 1 and abs(s["all"]["dollars"] - 9.09) < 0.01
    assert sorted(t["w"] for t in s["tracks"]) == [0, 0, 1, 1] and sum(p["dup"] for p in s["picks"]) == 1


def test_page_file_is_a_script_the_page_can_read_from_disk(tmp_path):
    path = R.write("cfb", tmp_path, tmp_path / "out", NOW)
    body = path.read_text()
    assert body.startswith("window.RECOMMENDED=window.RECOMMENDED||{};window.RECOMMENDED.cfb=")
    d = json.loads(body.split("window.RECOMMENDED.cfb=", 1)[1].rstrip().rstrip(";"))
    assert [t["key"] for t in d["tracks"]] == ["cfb_spread_open", "cfb_total_open"] and d["picks"] == [] and d["unit"] == 10


def test_every_track_starts_on_trial_and_the_rules_are_the_approved_ones():
    assert set(R.STATUS.values()) == {"trial", "held"} and R.HELD == {"nfl_prop_under"} and len(R.TRACKS) == 6
    assert (R.OPEN_GAP, R.TOTAL_GAP, R.CFB_FROM_WEEK, R.DOG, R.MAX_TOTAL, R.TEASER_ODDS, R.NEED, R.UNIT) == (2.0, 3.0, 5, (1.5, 2.5), 49.5, -120.0, 100, 10.0)
    assert R.MY_BOOKS == ("draftkings", "fanduel", "kalshi") and R.SPORTSBOOKS == ("draftkings", "fanduel")
    assert (R.RULES_FROM, R.OPEN_PRICE_MIN, R.TEASER_SAME_WEEK) == ("2026-12-03", -120.0, True)      # the Dec 3, 2026 changes, dated on the page
    rules = {k: rule for k, _, _, rule, _ in R.TRACKS}
    assert all("From Dec 3, 2026: never at a price worse than -120." in rules[k] for k in ("cfb_spread_open", "cfb_total_open", "nfl_spread_open"))
    assert "From Dec 3, 2026: both teams play in the same week." in rules["nfl_wong_teaser"]


def test_opener_pick_is_never_worse_than_minus_120():
    """From Dec 3, 2026: the book with the biggest gap is skipped when its price is past the limit,
    another book that still meets the rule is taken, and with none there is no pick."""
    # the model says 6: Kalshi's -2.5 is the biggest gap but costs -143 after its fee; FanDuel's -3 at -112 still qualifies
    q_k = dict(quote("kalshi", -2.5, -135), odds_net=-142.7)
    g = game("2026_12_AAA_BBB", 6.0, 44.0, [bet("Spread", "home", [q_k, quote("fanduel", -3.0, -112)], opener_gap=3.0)])
    assert [(q["book"], q["odds"]) for _, _, q, _ in R.opener_picks(g, "nfl")] == [("fanduel", -112)]
    assert R.opener_picks(game("2026_12_AAA_BBB", 6.0, 44.0, [bet("Spread", "home", [q_k], opener_gap=3.0)]), "nfl") == []
    at = lambda odds: R.opener_picks(game("2026_12_AAA_BBB", 6.0, 44.0, [bet("Spread", "home", [quote("fanduel", -3.0, odds)], opener_gap=3.0)]), "nfl")
    assert len(at(-120)) == 1 and at(-121) == [] and len(at(105)) == 1                 # -120 itself is allowed
    tot = game("2026_12_AAA_BBB", 0.0, 50.0, [bet("Total", "over", [quote("draftkings", 46.5, -125)], opener_gap=3.5)], week=8)
    assert R.opener_picks(tot, "cfb") == []                                             # college totals too


def test_teaser_legs_pair_only_within_a_week(tmp_path):
    """From Dec 3, 2026: a leg waits for a partner in its own week; legs of different weeks never pair."""
    def dog(gid, week):
        return game(gid, 0.0, 44.0, [bet("Spread", "away", [quote("fanduel", 2.5, -110)])], week=week)
    gs = [dog("2026_13_AAA_BBB", 13), dog("2026_14_CCC_DDD", 14), dog("2026_14_EEE_FFF", 14)]
    kick = {gs[0]["id"]: KO, gs[1]["id"]: KO + pd.Timedelta(days=6), gs[2]["id"]: KO + pd.Timedelta(days=6)}
    assert R.record_games(gs, "nfl", 2026, kick, "b1", NOW, tmp_path) == 1
    row = pd.read_csv(R.picks_path("nfl", tmp_path)).iloc[0]
    assert row["pick"] == "CCC +8.5 and EEE +8.5" and int(row["week"]) == 14          # not AAA (week 13) with CCC (week 14)
    assert R.record_games(gs[:1] + [dog("2026_14_GGG_HHH", 14)], "nfl", 2026, {gs[0]["id"]: KO, "2026_14_GGG_HHH": KO}, "b2", NOW, tmp_path) == 0
    assert R.record_games(gs[:1] + [dog("2026_13_III_JJJ", 13)], "nfl", 2026, {gs[0]["id"]: KO, "2026_13_III_JJJ": KO}, "b3", NOW, tmp_path) == 1


def test_kalshi_counts_on_game_lines_at_its_price_after_the_fee_but_not_for_teasers_or_props():
    # Kalshi's -3 is 3 points off the model like FanDuel's, and pays better after the fee: it is the pick
    k = {**quote("kalshi", -3.0, -104), "odds_net": -109.0}
    g = game("2026_12_AAA_BBB", 6.0, 44.0, [bet("Spread", "home", [quote("draftkings", -4.5, -110), quote("fanduel", -3.0, -112), k], opener_gap=3.0)])
    (_, _, q, _), = R.opener_picks(g, "nfl")
    assert q["book"] == "kalshi"
    # a Wong underdog line that only Kalshi has is not a teaser leg; the sportsbooks' still are
    dog = game("2026_12_CCC_DDD", 0.0, 44.0, [bet("Spread", "away", [quote("kalshi", 2.5, -105)], opener_gap=0.0)])
    assert R.teaser_legs(dog) == {}
    dog2 = game("2026_12_CCC_DDD", 0.0, 44.0, [bet("Spread", "away", [quote("kalshi", 2.5, -105), quote("fanduel", 2.5, -110)], opener_gap=0.0)])
    assert list(R.teaser_legs(dog2)) == ["fanduel"]


# ---------------------------------------------------------------- closing line value (fix B3, Dec 5, 2026)

def test_a_teaser_records_each_legs_close_and_clv_at_minus_120(tmp_path):
    from nflmodel import bets as B
    legs = [{"game_id": "g1", "side": "away", "team": "AAA", "line": 2.5, "teased": 8.5},
            {"game_id": "g2", "side": "away", "team": "CCC", "line": 1.5, "teased": 7.5}]
    close = {g: {"spread_line": sl, "home_spread_odds": -110, "away_spread_odds": -110, "close_book": "pinnacle"}
             for g, sl in (("g1", 1.0), ("g2", 3.5))}
    curve = lambda df: {"pm": [[0.5, 0.5]], "margins": [0.0, 20.0]}    # noqa: E731
    orig = B._side_prob
    B._side_prob = lambda cv, i, mk, side, line: (0.8, 0.0)
    try:
        cv, rows = R.teaser_close(legs, -120, close, curve)
        assert R.teaser_close(legs, -120, {"g1": close["g1"]}, curve) is None   # a leg with no close: nothing recorded
        assert R.teaser_close(legs, -120, None, curve) is None
    finally:
        B._side_prob = orig
    assert cv["close_prob"] == 0.64 and abs(cv["clv"] - (0.64 * (1 + 100 / 120) - 1)) < 1e-4
    assert cv["close_book"] == "pinnacle" and cv["close_novig"] is None and cv["close_line"] is None
    assert [r["close_line"] for r in rows] == [1.0, 3.5]                    # away side: the stored home-favoured line as is
    assert rows[0]["close_novig"] == 0.5 and rows[0]["leg_close_prob"] == 0.8


def test_grading_a_teaser_writes_its_legs_and_the_page_shows_them(tmp_path, monkeypatch):
    legs = [{"game_id": "g1", "side": "away", "team": "AAA", "line": 2.5, "teased": 8.5, "kickoff": "2026-11-29T18:00Z"},
            {"game_id": "g2", "side": "home", "team": "DDD", "line": 1.5, "teased": 7.5, "kickoff": "2026-11-29T18:00Z"}]
    R._append(R.picks_path("nfl", tmp_path), [{"row_id": "nfl_wong_teaser|g1+g2", "track": "nfl_wong_teaser", "league": "nfl", "at": "2026-11-23 12:00",
              "season": 2026, "week": 12, "game_id": "g1", "data_id": "g1", "kickoff": "2026-11-29T18:00Z", "label": "x", "market": "Teaser",
              "side": "pair", "pick": "AAA +8.5 and DDD +7.5", "book": "fanduel", "line": None, "odds": -120, "model": None, "opener": None,
              "legs": json.dumps(legs), "built": "b"}], R.COLS)
    monkeypatch.setattr(R, "teaser_close", lambda lg, o, c, cu: ({"close_line": None, "close_prob": 0.6, "clv": 0.1, "close_book": "pinnacle", "close_novig": None},
                        [{"game_id": "g1", "team": "AAA", "side": "away", "line": 2.5, "teased": 8.5, "close_line": 1.0, "leg_close_prob": 0.8, "close_book": "pinnacle", "close_novig": 0.5},
                         {"game_id": "g2", "team": "DDD", "side": "home", "line": 1.5, "teased": 7.5, "close_line": 3.5, "leg_close_prob": 0.75, "close_book": "pinnacle", "close_novig": 0.5}]))
    assert R.grade_games("nfl", {"g1": (20, 24), "g2": (20, 24)}, close={"g1": {}}, curve=lambda df: None, root=tmp_path) == 1
    res = pd.read_csv(R.results_path("nfl", tmp_path)).iloc[0]
    assert res["clv"] == 0.1 and res["close_book"] == "pinnacle"
    assert len(pd.read_csv(R.teaser_legs_path(tmp_path))) == 2
    s = R.summary("nfl", tmp_path, NOW)
    t = next(t for t in s["tracks"] if t["key"] == "nfl_wong_teaser")
    assert t["clv"] == 0.1 and t["clv_n"] == 1 and t["clv_of"] == 1 and t["legs_close"] == 0.775
    p = s["picks"][0]
    assert p["close_legs"] == [{"team": "AAA", "line": 2.5, "close": 1.0, "p": 0.8}, {"team": "DDD", "line": 1.5, "close": 3.5, "p": 0.75}]


def test_a_prop_under_close_is_the_books_no_vig_at_the_same_line_only():
    same = R.prop_close({"cL": 42.5, "cfo": 0.45}, 42.5, -114)
    assert same["close_novig"] == 0.55 and same["close_book"] == R.PROP_CLOSE_BOOK
    assert abs(same["clv"] - (0.55 * (1 + 100 / 114) - 1)) < 1e-4
    moved = R.prop_close({"cL": 41.5, "cfo": 0.5}, 42.5, -114)
    assert moved["close_line"] == 41.5 and moved["clv"] is None and moved["close_novig"] is None
    assert R.prop_close({"cL": None, "cfo": None}, 42.5, -114)["close_line"] is None


def _flag_fixture(tmp_path):
    """Two graded NFL price picks, one flagged outside the rule (decision H-D5)."""
    cols = R.COLS
    rows = []
    for gid, side, odds in [("2026_14_AAA_BBB", "home", -110.0), ("2026_14_CCC_DDD", "away", -110.0)]:
        rows.append({"row_id": f"nfl_price_agree|{gid}|Spread|{side}", "track": "nfl_price_agree", "league": "nfl",
                     "at": "2026-12-07 00:49", "season": 2026, "week": 14, "game_id": gid, "data_id": gid,
                     "kickoff": "2026-12-13T18:00Z", "label": gid, "market": "Spread", "side": side, "pick": "x",
                     "book": "fanduel", "line": 3.0, "odds": odds, "model": 1.0, "opener": 3.0, "legs": None,
                     "built": "2026-12-07 00:49 UTC"})
    pd.DataFrame(rows, columns=cols).to_csv(R.picks_path("nfl", tmp_path), index=False)
    res = [{"row_id": rows[0]["row_id"], "result": "W", "units": 0.9091, "clv": 0.05},
           {"row_id": rows[1]["row_id"], "result": "L", "units": -1.0, "clv": -0.02}]
    pd.DataFrame(res).reindex(columns=R.RES_COLS).to_csv(R.results_path("nfl", tmp_path), index=False)
    return rows


def test_flagged_pick_stays_in_totals_but_leaves_the_judged_track_record(tmp_path):
    rows = _flag_fixture(tmp_path)
    before = R.summary("nfl", tmp_path, NOW)
    t0 = next(t for t in before["tracks"] if t["key"] == "nfl_price_agree")
    assert (t0["w"], t0["l"], t0["flagged"]) == (1, 1, 0) and "all_picks" not in t0
    assert all(p["flag"] is None for p in before["picks"])          # no file: nothing changes
    pd.DataFrame([{"row_id": rows[1]["row_id"], "rule": "H3", "reason": "consensus", "certainty": "certain",
                   "flagged_on": "2026-12-15"}]).to_csv(R.flags_path(tmp_path), index=False)
    s = R.summary("nfl", tmp_path, NOW)
    t = next(t for t in s["tracks"] if t["key"] == "nfl_price_agree")
    # judged record: the flagged loss is out; the footnote's figures keep it
    assert (t["w"], t["l"], t["graded"], t["clv_n"], t["flagged"]) == (1, 0, 1, 1, 1)
    assert (t["all_picks"]["w"], t["all_picks"]["l"]) == (1, 1)
    assert t["to_go"] == R.NEED - 1
    # the rolling total, the weeks and the season record keep every published pick
    assert s["all"] == before["all"] and s["weeks"] == before["weeks"]
    flags = {p["id"]: p["flag"] for p in s["picks"]}
    assert flags[rows[1]["row_id"]] == {"rule": "H3", "certainty": "certain"}
    assert flags[rows[0]["row_id"]] is None                          # an unflagged pick is unaffected
    # other tracks carry no flags
    assert all(x["flagged"] == 0 for x in s["tracks"] if x["key"] != "nfl_price_agree")
    json.dumps(R._clean(s), allow_nan=False)


def test_the_eight_h_d5_flags_are_published_nfl_price_picks():
    flags = R.rule_flags()
    assert len(flags) == 8 and {f["rule"] for f in flags.values()} == {"H3"}
    assert sorted(f["certainty"] for f in flags.values()).count("certain") == 5
    picks = R._read(R.picks_path("nfl"), R.COLS).set_index("row_id")
    assert all(rid in picks.index and picks.loc[rid, "track"] == "nfl_price_agree" for rid in flags)


def test_page_tags_flagged_picks_and_footnotes_the_track():
    html = (R.ROOT / "docs" / "recommended" / "index.html").read_text()
    assert "Outside the rule (${esc(p.flag.rule)})" in html and "flagTag(p)" in html and "flagNote(t)" in html


def test_track_cards_lead_with_clv_and_color_it_only_past_one_se():
    """Review item I18 (Dec 22, 2026)."""
    import shutil
    import subprocess
    html = (R.ROOT / "docs" / "recommended" / "index.html").read_text()
    edge = html[html.index('<article class="eg-card eg-trk'):]
    assert edge.index("clvBig(t)") < edge.index("money(t.dollars)")
    paper = html[html.index('<section class="track">'):]
    assert paper.index("clvBig(t)") < paper.index("money(t.dollars)")
    if not shutil.which("node"):
        return
    fns = "\n".join(line for line in html.splitlines()
                    if line.startswith(("const spct =", "const pm =", "const clvTone =", "const clvBig =", "const clvSub =")))
    cases = [{"graded": 46, "clv": 0.0394, "clv_se": 0.0181, "clv_n": 46, "clv_of": 46},
             {"graded": 50, "clv": -0.0134, "clv_se": 0.02, "clv_n": 50, "clv_of": 50},
             {"graded": 90, "clv": -0.03, "clv_se": 0.01, "clv_n": 80, "clv_of": 90},
             {"graded": 36, "clv": None, "clv_se": None, "clv_n": 0, "clv_of": 36},
             {"graded": 0, "clv": None, "clv_se": None, "clv_n": 0, "clv_of": 0}]
    out = subprocess.run(["node", "-e", fns + "\nconsole.log(JSON.stringify(" + json.dumps(cases)
                          + ".map((t) => [clvTone(t), clvBig(t), clvSub(t)])))"], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [["good", "+3.9% ± 1.8%", "on 46 picks"], ["", "−1.3% ± 2.0%", "on 50 picks"],
                               ["bad", "−3.0% ± 1.0%", "80 of 90 picks had a close"],
                               ["", "None recorded", "0 of 36 picks had a close"], ["", "—", "no graded picks yet"]]


@pytest.mark.real_price
def test_a_teaser_needs_a_checked_price_of_minus_120_or_better(tmp_path, monkeypatch):
    """From Dec 30, 2026 (Ryan). Published only at a book whose price on file qualifies."""
    from nflmodel import teaserprices as TP
    monkeypatch.setattr(TP, "DIR", tmp_path)
    now = dt.datetime(2027, 1, 5, 21, tzinfo=dt.timezone.utc)
    ko = pd.Timestamp("2027-01-10T18:00Z")

    def publish(name, *rows):
        pd.DataFrame([{"at": at, "row_id": "price_check", "book": b, "price": p, "matches_pick": 0} for at, b, p in rows], columns=TP.COLS).to_csv(tmp_path / "nfl_prices.csv", index=False)
        root = tmp_path / name
        root.mkdir()
        gs = [game(g, 0.0, 44.0, [bet("Spread", "away", [quote("fanduel", 2.5, -110), quote("draftkings", 2.5, -110)])], week=18) for g in ("2026_18_AAA_BBB", "2026_18_CCC_DDD")]
        n = R.record_games(gs, "nfl", 2026, {g["id"]: ko for g in gs}, "b1", now, root)
        note = {t["key"]: t for t in R.summary("nfl", root, now)["tracks"]}["nfl_wong_teaser"]["price_note"]
        return [(r.book, r.odds) for r in pd.read_csv(R.picks_path("nfl", root)).itertuples()] if n else [], note["open"], note["books"]
    day = "2026-12-30 11:15"
    assert publish("none") == ([], [], [])
    got = publish("real", (day, "fanduel", -134), (day, "draftkings", -135))
    assert got[:2] == ([], []) and [b["price"] for b in got[2]] == [-134, -135]
    assert publish("one", (day, "fanduel", -134), (day, "draftkings", -120))[:2] == ([("draftkings", -120.0)], ["draftkings"])     # FanDuel is the tie-break, but doesn't qualify
    assert publish("just", (day, "fanduel", -121))[0] == [] and publish("plus", (day, "fanduel", 100))[0] == [("fanduel", -120.0)]
    assert publish("old", ("2026-11-01 11:15", "fanduel", -110))[:2] == ([], [])                                                  # over 45 days
    assert publish("later", (day, "fanduel", -110), ("2027-01-04 11:15", "fanduel", -130))[0] == []                                # the last reading counts
    (tmp_path / "nfl_prices.csv").write_text("broken")
    assert R.teaser_books(now) == () and R.teaser_price_note(now) is None
    assert "From Dec 30, 2026: only at a book" in {k: rule for k, _, _, rule, _ in R.TRACKS}["nfl_wong_teaser"]


def test_nfl_opener_track_says_when_the_board_holds_it(monkeypatch):
    """F42 (Dec 30, 2026): the note follows the board's own opener rule, and only NFL spreads decide it."""
    def rule(spread, total="tracked"):
        return lambda games, data: {"since": "2026-12-19", "Spread": {"state": spread}, "Total": {"state": total}}
    monkeypatch.setattr(R.SH, "apply_opener_rule", rule("tracked", "staked"))
    assert R.opener_stake_hold() == {"since": "2026-12-19"}
    monkeypatch.setattr(R.SH, "apply_opener_rule", rule("staked"))
    assert R.opener_stake_hold() is None
    def boom(games, data):
        raise OSError("no ledger")
    monkeypatch.setattr(R.SH, "apply_opener_rule", boom)
    assert R.opener_stake_hold() is None                      # a note never stops the record
    monkeypatch.setattr(R.SH, "apply_opener_rule", rule("tracked"))
    monkeypatch.setattr(R.C, "OPENER_STAKE_RULE", None)
    assert R.opener_stake_hold() is None


def test_only_the_nfl_opener_track_carries_the_hold_note(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "opener_stake_hold", lambda: {"since": "2026-12-19"})
    for lg in ("nfl", "cfb"):
        have = {t["key"] for t in R.summary(lg, tmp_path)["tracks"] if t.get("stake_hold")}
        assert have == ({"nfl_spread_open"} if lg == "nfl" else set())
