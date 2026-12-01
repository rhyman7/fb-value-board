import datetime as dt

from nflmodel import polymarketus as PM

EVENT = {"id": 7, "slug": "nfl-was-ten-2026-12-06", "title": "WAS Commanders vs. TEN Titans", "startTime": "2026-12-06T18:00:00Z",
         "markets": [
             {"id": 1, "slug": "ml", "title": "WAS vs TEN", "sportsMarketType": "football_team_full_game_winner", "line": None,
              "bestBidQuote": {"value": "0.6975"}, "bestAskQuote": {"value": "0.7000"}, "feeCoefficient": 0.11,
              "marketSides": [{"long": True, "team": {"abbreviation": "was"}}, {"long": False, "team": {"abbreviation": "ten"}}]},
             {"id": 2, "slug": "rec", "title": "Bucky Irving 15+ receiving yards", "sportsMarketType": "football_player_receiving_yards",
              "line": 15, "bestBidQuote": {"value": "0.46"}, "bestAskQuote": {"value": "0.47"}, "feeCoefficient": 0.11,
              "marketSides": [{"long": True, "team": {"abbreviation": "tb"}}]},
             {"id": 3, "slug": "q1", "title": "Tie in 1st quarter", "sportsMarketType": "football_team_first_quarter_winner",
              "bestBidQuote": {"value": "0.1"}, "bestAskQuote": {"value": "0.2"}, "marketSides": []},
             {"id": 4, "slug": "tot", "title": "Over 19.5 total points", "sportsMarketType": "football_team_full_game_total", "line": 19.5,
              "bestBidQuote": None, "bestAskQuote": {"value": "0.99"}, "marketSides": [{"long": True}]},
         ]}


def test_flatten_keeps_lines_and_props_and_prices_both_sides():
    rows = {r["market_id"]: r for r in PM.flatten(EVENT, "nfl", "2026-12-01 12:00")}
    assert set(rows) == {"1", "2", "4"}                       # the quarter market is dropped
    assert rows["1"]["yes_ask"] == 0.70 and rows["1"]["no_ask"] == 0.3025 and rows["1"]["team"] == "WAS"
    assert rows["2"]["player"] == "Bucky Irving" and rows["2"]["line"] == 15 and rows["2"]["no_ask"] == 0.54
    assert rows["4"]["no_ask"] is None                        # no bid: the No side can't be bought


def test_store_keeps_only_changes(tmp_path):
    r1 = PM.flatten(EVENT, "nfl", "2026-12-01 12:00")
    assert PM.store(r1, "nfl", tmp_path) == 3
    r2 = PM.flatten(EVENT, "nfl", "2026-12-01 18:00")
    assert PM.store(r2, "nfl", tmp_path) == 0
    r2[1]["yes_ask"] = 0.49
    assert PM.store(r2, "nfl", tmp_path) == 1
    assert len(PM.last_prices("nfl", tmp_path)) == 3


def test_snapshot_uses_window_and_details(tmp_path):
    now = dt.datetime(2026, 12, 1, 12, tzinfo=dt.timezone.utc)
    listing = {"events": [{"id": 7, "startTime": "2026-12-06T18:00:00Z"}, {"id": 8, "startTime": "2026-12-20T18:00:00Z"},
                          {"id": 9, "startTime": "2026-11-30T18:00:00Z"}]}

    def getter(path, params=None):
        return listing if path.startswith("/v2/leagues") else {"event": EVENT}
    assert PM.snapshot("nfl", now, tmp_path, getter) == 3     # only game 7 is in the 8-day window
