import datetime as dt

from nflmodel import exchdepth as X

NOW = dt.datetime(2026, 12, 6, 15, 0, tzinfo=dt.timezone.utc)


def test_cost_walks_the_book():
    # 5 contracts at 0.40 ($2), then 0.45: $10 needs 5 + 8/0.45 contracts
    lv = [(0.45, 100), (0.40, 5)]
    c = X.cost(lv, 10)
    assert abs(c - 10 / (5 + 8 / 0.45)) < 1e-4
    assert X.cost([(0.40, 5)], 10) is None          # book too thin
    assert X.cost([], 10) is None


def test_pm_book_levels_and_row():
    book = {"marketData": {"offers": [{"px": {"value": "0.62"}, "qty": "10"}, {"px": {"value": "0.65"}, "qty": "500"}],
                           "bids": [{"px": {"value": "0.58"}, "qty": "3"}]}}
    yes, no = X.pm_book_levels(book)
    r = X._row("s", "polymarket_us", "nfl", "e", "m", "t", "T", 1.5, yes, no)
    assert r["yes_ask"] == 0.62 and r["yes_ask_qty"] == 10
    assert r["yes_cost_10"] > 0.62 and r["yes_cost_20"] > r["yes_cost_10"]
    assert r["no_ask"] == 0.42 and r["no_cost_10"] is None       # 3 contracts at 0.42 is $1.26


def test_pm_scope():
    gl = {"sportsMarketType": "football_team_full_game_spread"}
    prop = {"sportsMarketType": "football_player_receiving_yards", "bestAskQuote": {"value": "0.80"},
            "bestBidQuote": {"value": "0.75"}}
    longshot = {"sportsMarketType": "football_player_receiving_yards", "bestAskQuote": {"value": "0.20"},
                "bestBidQuote": {"value": "0.03"}}
    other = {"sportsMarketType": "basketball_game_race_to_points"}
    assert X.pm_in_scope(gl) and X.pm_in_scope(prop)
    assert not X.pm_in_scope(longshot) and not X.pm_in_scope(other)


def test_kalshi_uses_top_of_book_or_fetches_the_book():
    deep = {"ticker": "A", "event_ticker": "E", "title": "x", "occurrence_datetime": "2026-12-06T18:00:00Z",
            "yes_ask_dollars": "0.55", "yes_ask_size_fp": "500", "yes_bid_dollars": "0.53", "yes_bid_size_fp": "400"}
    thin = {**deep, "ticker": "B", "yes_ask_size_fp": "2"}
    late = {**deep, "ticker": "C", "occurrence_datetime": "2026-12-10T18:00:00Z"}
    calls = []

    def getter(path, params=None):
        calls.append(path)
        if path == "/markets":
            return {"markets": [deep, thin, late]} if params["series_ticker"] == "KXNFLGAME" else {}
        return {"orderbook_fp": {"no_dollars": [["0.43", "2"], ["0.40", "900"]], "yes_dollars": [["0.53", "400"]]}}

    rows = X.kalshi("nfl", NOW, getter)
    assert [r["market"] for r in rows] == ["A", "B"]            # C is outside the window
    a, b = rows
    assert a["yes_cost_10"] == 0.55 and a["no_ask"] == 0.47
    assert b["yes_ask"] == 0.57 and b["yes_ask_qty"] == 2 and b["yes_cost_10"] > 0.57
    assert sum(p.endswith("/orderbook") for p in calls) == 1


def test_store(tmp_path):
    r = X._row("2026-12-06 15:00", "kalshi", "nfl", "E", "A", "S", "T", None, [(0.5, 100)], [(0.52, 100)])
    assert X.store([r, r], tmp_path) == 2
    assert X.store([r], tmp_path) == 1
    import pandas as pd
    assert len(pd.read_csv(tmp_path / "kalshi" / "nfl" / "2026-12-06.csv.gz")) == 3


def test_polymarket_parallel_matches_serial():
    start = (NOW + dt.timedelta(hours=3)).isoformat().replace("+00:00", "Z")
    mk = [{"slug": f"m{i}", "sportsMarketType": "football_team_full_game_spread", "title": f"t{i}", "line": i}
          for i in range(12)]

    def getter(path, params=None):
        if path.startswith("/v2/leagues"):
            return {"events": [{"id": 1, "startTime": start}]} if not (params or {}).get("offset") else {"events": []}
        if path.startswith("/v1/events/"):
            return {"event": {"slug": "g", "markets": mk}}
        i = int(path.split("/")[3][1:])
        return {"marketData": {"offers": [{"px": {"value": str(0.5 + i / 100)}, "qty": "100"}], "bids": []}}

    a = X.polymarket("nfl", NOW, getter, workers=1)
    b = X.polymarket("nfl", NOW, getter, workers=5)
    assert a == b and len(a) == 12 and a[3]["yes_ask"] == 0.53


def test_college_basketball_window_is_12_hours():
    assert X.window_hours("cbb") == 12 and X.window_hours("nba") == 24 and X.window_hours("nfl") == 24
    base = {"event_ticker": "E", "title": "x", "yes_ask_dollars": "0.55", "yes_ask_size_fp": "500",
            "yes_bid_dollars": "0.53", "yes_bid_size_fp": "400"}
    soon = {**base, "ticker": "A", "occurrence_datetime": "2026-12-07T05:00:00Z"}     # 14 h out: listed time + 4
    later = {**base, "ticker": "B", "occurrence_datetime": "2026-12-07T08:00:00Z"}    # 17 h out
    getter = lambda path, params=None: {"markets": [soon, later]} if params["series_ticker"] == "KXNCAAMBGAME" else {}
    assert [r["market"] for r in X.kalshi("cbb", NOW, getter)] == ["A"]
    assert [r["market"] for r in X.kalshi("nba", NOW, lambda p, q=None: {"markets": [soon, later]} if q["series_ticker"] == "KXNBAGAME" else {})] == ["A", "B"]
