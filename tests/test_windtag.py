"""The tracked wind-under prop tag (nflmodel/windtag.py, Dec 2, 2026)."""
import json

import pandas as pd

from nflmodel import windtag as W


def _setup(tmp_path, monkeypatch, wind_rows, roof="outdoors"):
    slate = {"slate": {"games": [{"id": "2026_13_JAX_CHI", "roof": roof, "kickoff": "2026-12-06T18:00Z"}]}}
    (tmp_path / "data.json").write_text(json.dumps(slate))
    pd.DataFrame(wind_rows, columns=["game_id", "fetched", "wind_mph"]).to_csv(tmp_path / "wind_log.csv", index=False)
    monkeypatch.setattr(W, "SLATE", tmp_path / "data.json")
    monkeypatch.setattr(W, "WIND_LOG", tmp_path / "wind_log.csv")
    monkeypatch.setattr(W, "LOG", tmp_path / "wind_tag_log.csv")


def _rec():
    rows = []
    for pid, name, pos, stat, market, line in [("1", "QB A", "QB", "pass_yds", "player_pass_yds", 224.5),
                                               ("1", "QB A", "QB", "pass_yds", "player_pass_yds_alternate", 199.5),
                                               ("2", "WR B", "WR", "rec_yds", "player_reception_yds", 58.5),
                                               ("3", "RB C", "RB", "rush_yds", "player_rush_yds", 61.5),
                                               ("4", "RB D", "RB", "rec_yds", "player_reception_yds", 20.5)]:
        rows.append({"game_id": "2026_13_JAX_CHI", "player_id": pid, "player": name, "team": "CHI", "pos": pos, "stat": stat,
                     "market": market, "line": line, "commence": "2026-12-06T18:00:00Z"})
    return pd.DataFrame(rows)


def test_only_game_day_forecasts_in_the_band_tag(tmp_path, monkeypatch):
    # the day before: no tag; game morning 14 mph: tag
    _setup(tmp_path, monkeypatch, [("2026_13_JAX_CHI", "2026-12-05 15:00", 16.0)])
    assert W.game_day_wind(pd.Timestamp("2026-12-06 13:00", tz="UTC")) == {}
    _setup(tmp_path, monkeypatch, [("2026_13_JAX_CHI", "2026-12-05 15:00", 16.0), ("2026_13_JAX_CHI", "2026-12-06 12:00", 14.0)])
    assert W.game_day_wind(pd.Timestamp("2026-12-06 13:00", tz="UTC")) == {"2026_13_JAX_CHI": 14.0}
    # 20 mph is outside the band, and a dome never tags
    _setup(tmp_path, monkeypatch, [("2026_13_JAX_CHI", "2026-12-06 12:00", 20.0)])
    assert W.game_day_wind(pd.Timestamp("2026-12-06 13:00", tz="UTC")) == {}
    _setup(tmp_path, monkeypatch, [("2026_13_JAX_CHI", "2026-12-06 12:00", 14.0)], roof="dome")
    assert W.game_day_wind(pd.Timestamp("2026-12-06 13:00", tz="UTC")) == {}


def test_update_logs_main_lines_of_the_two_pieces_once(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [("2026_13_JAX_CHI", "2026-12-06 12:00", 14.0)])
    now = pd.Timestamp("2026-12-06 13:00", tz="UTC")
    log = W.update(_rec(), now)
    assert sorted(zip(log["player"], log["stat"])) == [("QB A", "pass_yds"), ("WR B", "rec_yds")]
    assert len(W.update(_rec(), now)) == 2          # a second run adds nothing
    assert W.tags()[("2026_13_JAX_CHI", "1", "pass_yds")] == 14.0


def test_grade_takes_the_best_under_and_scores_it(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [("2026_13_JAX_CHI", "2026-12-06 12:00", 14.0)])
    log = W.update(_rec(), pd.Timestamp("2026-12-06 13:00", tz="UTC"))
    plog = pd.DataFrame([
        {"row_id": "a", "time": "2026-12-06 17:00", "snapshot": "close", "game_id": "2026_13_JAX_CHI", "player_id": "1",
         "market": "player_pass_yds", "line": 224.5, "books": json.dumps({"draftkings": [-110, -110]})},
        {"row_id": "b", "time": "2026-12-06 17:00", "snapshot": "close", "game_id": "2026_13_JAX_CHI", "player_id": "1",
         "market": "player_pass_yds", "line": 226.5, "books": json.dumps({"fanduel": [-105, -115]})},
        {"row_id": "c", "time": "2026-12-03 12:00", "snapshot": "flag", "game_id": "2026_13_JAX_CHI", "player_id": "2",
         "market": "player_reception_yds", "line": 58.5, "books": json.dumps({"draftkings": [-110, -110], "fanduel": [-112, 100]})},
    ])
    res = pd.DataFrame([{"row_id": "a", "actual": 180.0, "result": "loss"}, {"row_id": "c", "actual": 70.0, "result": "win"}])
    g = W.grade(log, plog, res).set_index("player")
    assert g.loc["QB A", "close_line"] == 226.5 and g.loc["QB A", "graded_at"] == "close"
    assert round(g.loc["QB A", "profit"], 4) == round(100 / 115, 4)
    assert g.loc["WR B", "graded_at"] == "flag" and g.loc["WR B", "close_under"] == 100 and g.loc["WR B", "profit"] == -1.0
    r = W.record(g.reset_index())
    assert r["pass_yds"]["w"] == 1 and r["rec_yds"]["l"] == 1
