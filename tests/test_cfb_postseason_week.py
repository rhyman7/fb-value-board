"""Fix H1 (Dec 13, 2026): college bowls and playoff games are week config.POSTSEASON_WEEK (20)
on the board, the archive, Recommended and the touchdown tracker, and the ESPN/CFBD line calls
ask for the postseason. Plus the one-time relabel of the records written before the fix."""
import csv
import json
from collections import namedtuple

import pandas as pd

from cfbmodel import archive, board, cfbd, config as C, espn, pipeline, relabel_postseason as RL, tdtracker
from nflmodel import recommended as R

Row = namedtuple("Row", "season week postseason")


def test_board_week_maps_postseason_only():
    assert C.POSTSEASON_WEEK == 20
    assert C.board_week(1, 1) == 20
    assert C.board_week(1, 0) == 1 and C.board_week(15, 0) == 15
    assert list(C.board_week(pd.Series([1, 14, 1]), pd.Series([1, 0, 1]))) == [20, 14, 20]


def test_a_bowl_gets_week_20_and_its_id_on_the_board():
    assert board.board_key(Row(2026, 1, 1), "CIN", "ALA") == ("2026_20_CIN_ALA", 20)
    assert board.board_key(Row(2026, 1, 0), "CIN", "ALA") == ("2026_01_CIN_ALA", 1)


def _game(gid, week, key="2026_20_CIN_ALA"):
    return {"id": key, "game_id": gid, "week": week, "away": "CIN", "home": "ALA", "bets": []}


def test_a_bowl_is_archived_in_week_20(tmp_path):
    games = pd.DataFrame({"game_id": [401874295], "kickoff": [pd.Timestamp("2026-12-19T01:00Z")]})
    out = {"meta": {"generated": "2026-12-13 12:00 UTC"}, "slate": {"games": [_game(401874295, 20)]}, "players": {}}
    n = archive.snapshot(out, games, now=pd.Timestamp("2026-12-13T12:00Z"), root=tmp_path)
    assert n == 1
    assert [p.name for p in tmp_path.glob("*.json")] == ["2026_w20.json"]
    d = json.loads((tmp_path / "2026_w20.json").read_text())
    assert d["week"] == 20 and d["games"]["2026_20_CIN_ALA"]["week"] == 20


def test_a_bowl_can_get_a_cfb_spread_open_pick_at_week_20():
    q = {"book": "draftkings", "line": -13.5, "odds": -110}
    bet = {"market": "Spread", "side": "home", "opener_gap": 3.0, "pick": "ALA -13.5", "books": [q]}
    g = {**_game(1, 20), "bets": [bet], "model": {"margin": 16.0, "total": 50.0}}
    assert "cfb_spread_open" in [t for t, *_ in R.opener_picks(g, "cfb")]
    assert "cfb_spread_open" not in [t for t, *_ in R.opener_picks({**g, "week": 1}, "cfb")]   # the week >= 5 gate


def test_recommended_rows_carry_week_20():
    g = _game(401874295, 20)
    q = {"book": "draftkings", "line": -13.5, "odds": -110}
    row = R._row("cfb_spread_open", "cfb", "2026-12-13 12:00", 2026, g, "2026-12-19T01:00Z",
                 {"market": "Spread", "side": "home", "pick": "ALA -13.5", "books": [q]}, q, "2026-12-13 12:00 UTC")
    assert row["week"] == 20 and row["row_id"] == "cfb_spread_open|2026_20_CIN_ALA|Spread|home"


def test_touchdown_tracker_box_scores_use_week_20(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CACHE", tmp_path)
    pd.DataFrame({"game_id": [1, 2], "week": [14, 1], "postseason": [0, 1]}).to_csv(tmp_path / "games_2026.csv", index=False)
    pd.DataFrame({"game_id": [1, 2], "player_id": ["a", "a"]}).to_csv(tmp_path / "player_games_2026.csv", index=False)
    b = tdtracker._box(2026).set_index("game_id")
    assert b.loc[1, "week"] == 14 and b.loc[2, "week"] == 20


def test_upcoming_weeks_split_regular_and_postseason():
    g = pd.DataFrame({"season": 2026, "week": [1, 15, 1, 1], "postseason": [0, 0, 1, 1],
                      "played": [True, False, False, False]})
    assert pipeline.upcoming_weeks(g, 2026) == ([15], [1])


def test_the_line_calls_ask_for_the_postseason():
    calls = []
    fetch = lambda weeks, postseason=False: calls.append((list(weeks), postseason)) or pd.DataFrame({"game_id": [len(calls)]})
    out = pipeline.lines_for(fetch, [15], [1])
    assert calls == [([15], False), ([1], True)] and len(out) == 2
    calls.clear()
    pipeline.lines_for(fetch, [], [1])
    assert calls == [([1], True)]


def test_espn_and_cfbd_urls_for_the_postseason(monkeypatch):
    seen = []

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"events": []}' if "espn" in seen[-1] else b"[]"

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=30: seen.append(req.full_url) or Resp())
    espn.current_lines([1], postseason=True)
    assert "seasontype=3" in seen[-1] and "week=1" in seen[-1]
    monkeypatch.setenv(cfbd.ENV, "x")
    cfbd.current_lines(2026, [1], postseason=True)
    assert "seasonType=postseason" in seen[-1] and "week=1" in seen[-1]


def _tree(tmp_path):
    (tmp_path / "docs/cfb/archive").mkdir(parents=True)
    (tmp_path / "data/cfb/cache").mkdir(parents=True)
    (tmp_path / "data/recommended").mkdir(parents=True)
    (tmp_path / "data/market").mkdir(parents=True)
    pd.DataFrame({"game_id": [10, 20], "postseason": [0, 1]}).to_csv(tmp_path / "data/cfb/cache/games_2026.csv", index=False)
    arch = {"season": 2026, "week": 1,
            "games": {"2026_01_AA_BB": {"id": "2026_01_AA_BB", "game_id": 10, "week": 1},
                      "2026_01_CIN_ALA": {"id": "2026_01_CIN_ALA", "game_id": 20, "week": 1}},
            "players": {"2026_01_AA_BB": [], "2026_01_CIN_ALA": [{"game": "2026_01_CIN_ALA", "week": 20}]},
            "teams": {"2026_01_AA_BB": [], "2026_01_CIN_ALA": []},
            "results": {"2026_01_AA_BB": {}}, "actuals": {"2026_01_AA_BB": {}}}
    (tmp_path / "docs/cfb/archive/2026_w01.json").write_text(json.dumps(arch))
    rows = [["row_id", "track", "week", "game_id", "legs"],
            ["cfb_total_open|2026_01_CIN_ALA|Total|over", "cfb_total_open", "1", "2026_01_CIN_ALA", '[{"g": "2026_01_CIN_ALA"}]'],
            ["cfb_total_open|2026_01_AA_BB|Total|over", "cfb_total_open", "1", "2026_01_AA_BB", ""]]
    with open(tmp_path / "data/recommended/cfb_picks.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    (tmp_path / "data/market/gaps_state.json").write_text('{"cfb|2026_01_CIN_ALA|Total|over": "Live"}')


def test_relabel_moves_only_the_bowls_once(tmp_path):
    _tree(tmp_path)
    rec = RL.college(tmp_path, verbose=False)
    assert rec["map"] == {"2026_01_CIN_ALA": "2026_20_CIN_ALA"}
    picks = pd.read_csv(tmp_path / "data/recommended/cfb_picks.csv", dtype=str)
    assert list(picks.row_id) == ["cfb_total_open|2026_20_CIN_ALA|Total|over", "cfb_total_open|2026_01_AA_BB|Total|over"]
    assert list(picks.week) == ["20", "1"] and '"2026_20_CIN_ALA"' in picks.legs[0]
    w01 = json.loads((tmp_path / "docs/cfb/archive/2026_w01.json").read_text())
    w20 = json.loads((tmp_path / "docs/cfb/archive/2026_w20.json").read_text())
    assert list(w01["games"]) == ["2026_01_AA_BB"] and "2026_01_AA_BB" in w01["results"]
    assert w20["week"] == 20 and w20["games"]["2026_20_CIN_ALA"]["week"] == 20
    assert w20["players"]["2026_20_CIN_ALA"][0]["game"] == "2026_20_CIN_ALA"
    assert RL.college(tmp_path, verbose=False) is None                 # the marker: never again
    RL.market(tmp_path, verbose=False)
    assert "2026_20_CIN_ALA" in (tmp_path / "data/market/gaps_state.json").read_text()
    assert RL.market(tmp_path, verbose=False) is None


def test_market_relabel_waits_for_the_college_build(tmp_path):
    _tree(tmp_path)
    assert RL.market(tmp_path, verbose=False) is None
    assert "2026_01_CIN_ALA" in (tmp_path / "data/market/gaps_state.json").read_text()
