"""market.snapshot_tt_close: closing college team totals, record only (audit item U17)."""
import datetime as dt

import pandas as pd

from nflmodel import market as M

NOW = dt.datetime(2026, 12, 19, 16, 40, tzinfo=dt.timezone.utc)


def ev(i, minutes, home="Home U", away="Away U"):
    t = (NOW + dt.timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"id": i, "commence_time": t, "home_team": home, "away_team": away}


class Client:
    ready, remaining, used_this_run, last_cost = True, None, 0, 0

    def __init__(self, events):
        self._events, self.calls = events, []

    def events(self, sport):
        return self._events

    def event_odds(self, event_id, markets, books=None, sport=None):
        self.calls.append((event_id, tuple(markets), tuple(books)))
        self.last_cost = 1
        e = next(x for x in self._events if x["id"] == event_id)
        oc = [{"name": n, "description": t, "point": 24.5, "price": -110}
              for t in (e["home_team"], e["away_team"]) for n in ("Over", "Under")]
        return {**e, "bookmakers": [{"key": "draftkings", "markets": [{"key": "team_totals", "last_update": e["commence_time"],
                                                                      "outcomes": oc}]}]}


def board(tmp_path, ids):
    root = tmp_path / "market"
    root.mkdir()
    pd.DataFrame([{c: None for c in M.COLS} | {"snapshot": "2026-12-19 15:00", "league": "cfb", "event_id": i,
                                                "book": "pinnacle", "market": "spreads", "side": "home", "line": -3.5,
                                                "price": -110} for i in ids], columns=M.COLS).to_csv(root / "cfb_2026-12.csv", index=False)
    return root


def test_logs_board_games_due_once(tmp_path):
    events = [ev("a", 20), ev("b", 40), ev("c", 90), ev("fcs", 25)]   # c too late; fcs not on the board
    c = Client(events)
    out = tmp_path / "tt"
    n = M.snapshot_tt_close(c, "cfb", now=NOW, root=out, market_root=board(tmp_path, ["a", "b", "c"]))
    assert n == 8 and [x[0] for x in c.calls] == ["a", "b"]
    assert c.calls[0][1] == ("team_totals",) and c.calls[0][2] == tuple(M.TT_CLOSE_BOOKS)
    d = pd.read_csv(out / "cfb_2026.csv")
    assert set(d.side) == {"home_over", "home_under", "away_over", "away_under"}
    assert set(d.minutes_before) == {20.0, 40.0} and set(d.shakedown) == {1}
    # a second run in the same window fetches nothing again
    c2 = Client(events)
    assert M.snapshot_tt_close(c2, "cfb", now=NOW, root=out, market_root=tmp_path / "market") == 0 and c2.calls == []


def test_season_file_and_shakedown_flag():
    assert M.tt_close_path("cfb", "2027-01-19T00:30:00Z").name == "cfb_2026.csv"
    assert M.tt_close_path("cfb", "2027-08-29T16:00:00Z").name == "cfb_2027.csv"
    assert pd.Timestamp("2027-08-29T16:00:00Z") >= pd.Timestamp(M.TT_CLOSE_FROM, tz="UTC")
