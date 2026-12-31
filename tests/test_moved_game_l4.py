"""Outstanding tracker L4 (Dec 31, 2026): a game moved to another week gets a new game id; its bets count once."""
import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from nflmodel import bestbets as B, ledger as L, sheet as S

ROOT = Path(__file__).resolve().parents[1]
KO = pd.Timestamp("2026-11-15T18:00Z")


@pytest.fixture(autouse=True)
def clock():
    L.set_clock()
    yield
    L.set_clock()


def _at(h):
    return dt.datetime(2026, 11, 14, h, tzinfo=dt.timezone.utc)


def _game(week, *sides):
    bets = [{"market": "Spread", "side": s, "pick": s, "tier": "price", "stake": 0.01, "ev": 0.03, "odds": -110, "best": 0, "beats_sharp": "draftkings",
             "books": [{"book": "draftkings", "line": 2.5, "odds": -110, "odds_net": -110, "ev": 0.03, "ev_line": 0.02, "stake": 0.01, "mine": True}]} for s in sides]
    return {"id": f"2026_{week}_A_B", "game_id": 77, "week": week, "anchor": "pinnacle", "market": {"spread": 2.5, "total": 49.5},
            "model": {"margin": 1.0, "total": 50.0}, "bets": bets}


def _build(tmp_path, h, game):
    ko = {game["id"]: KO}
    L.record([game], 2026, ko, tmp_path / "ledger.csv", _at(h))
    L.track([game], ko, tmp_path / "ledger.csv", _at(h))
    B.record([game], 2026, ko, tmp_path / "bestbets.csv", "cfb", _at(h))


def _res(p, ids):
    pd.DataFrame([{**{c: None for c in L.RES_COLS}, "row_id": r, "result": "W", "units": 1.0, "clv": 0.01} for r in ids]).to_csv(p, index=False)


def test_a_game_that_moves_and_moves_back_leaves_nothing_behind(tmp_path):
    _build(tmp_path, 8, _game(11, "home"))
    _build(tmp_path, 14, _game(12, "home", "away"))
    _build(tmp_path, 21, _game(11, "home"))
    f = B.final(tmp_path / "bestbets.csv", _at(8) + dt.timedelta(days=5))
    assert list(f["row_id"]) == ["2026_11_A_B|Spread|home"]
    df = B._read(tmp_path / "bestbets.csv")                              # the old id's bets are written off the card
    assert set(B._last(df).query("on_card == 0")["row_id"]) == {"2026_12_A_B|Spread|home", "2026_12_A_B|Spread|away"}
    _res(tmp_path / "r.csv", L._read(tmp_path / "ledger.csv", L.COLS)["row_id"])
    s = L.summary(tmp_path / "ledger.csv", tmp_path / "r.csv")
    assert (s["all"]["n"], s["kept"]["n"], s["withdrawn"]["n"]) == (2, 1, 1)   # home once and kept; away flagged under week 12, then gone
    assert S.price_release_stat(tmp_path / "ledger.csv", tmp_path / "r.csv")["n"] == 2


def test_a_game_that_moves_for_good_keeps_its_bet_and_first_listing(tmp_path):
    _build(tmp_path, 8, _game(11, "home"))
    g = _game(12, "home")
    g["bets"][0]["books"][0]["line"] = 1.5
    _build(tmp_path, 14, g)
    later = _at(8) + dt.timedelta(days=5)
    f = B.first(tmp_path / "bestbets.csv", later)
    assert list(f["row_id"]) == ["2026_12_A_B|Spread|home"] and float(f["line"][0]) == 2.5 and f["first_at"][0].endswith("08:00")
    _res(tmp_path / "r.csv", L._read(tmp_path / "ledger.csv", L.COLS)["row_id"])
    s = L.summary(tmp_path / "ledger.csv", tmp_path / "r.csv")
    assert (s["all"]["n"], s["kept"]["n"]) == (1, 1) and s["rows"][0]["flagged_at"].endswith("08:00")


def test_an_old_log_with_no_exit_entry_still_counts_once():
    """The college log's real case: Ole Miss at Oklahoma, filed under week 12 for six hours on Nov 14, 2026."""
    d = ROOT / "data" / "cfb"
    now = dt.datetime(2026, 11, 20, tzinfo=dt.timezone.utc)
    f = B.final(d / "bestbets.csv", now)
    assert list(f[f["data_id"] == "401856887"]["row_id"]) == ["2026_11_MISS_OU|Spread|away"]
    rows = [r for r in L.summary(d / "ledger.csv", d / "ledger_results.csv")["rows"] if r["data_id"] == "401856887"]
    assert len(rows) == 3 and len({(r["market"], r["side"]) for r in rows}) == 3


def test_best_bets_reads_the_schedules_kickoff(tmp_path):
    _build(tmp_path, 8, _game(11, "home"))
    L.set_clock({"77": "2026-11-14T09:00Z"})                             # kicked off well before the saved time
    f = B.final(tmp_path / "bestbets.csv", _at(10))
    assert len(f) == 1 and f["kickoff"][0] == "2026-11-14T09:00Z"
    L.set_clock({"77": "2026-11-20T18:00Z"})
    assert B.final(tmp_path / "bestbets.csv", KO.to_pydatetime() + dt.timedelta(days=1)).empty   # moved later: still pending


# ---- the weekly archive and the college prop log (the three follow-ups, same day) ----

def _slate(week):
    return {"id": f"2026_{week}_A_B", "game_id": 77, "week": week, "away": "A", "home": "B", "bets": [],
            "market": {"spread": 2.5, "total": 49.5}, "model": {}, "proj": {"margin": 1.0, "total": 50.0}}


def _snap(root, week, now, ko=KO, stamp=None):
    from cfbmodel import archive as A
    games = pd.DataFrame({"game_id": [77], "kickoff": [ko]})
    out = {"meta": {"generated": stamp or now.strftime("%Y-%m-%d %H:%M UTC")}, "slate": {"games": [_slate(week)]}}
    A.snapshot(out, games, pd.Timestamp(now), root)


def _held(root):
    import json
    return {f.name: list(json.loads(f.read_text())["games"]) for f in sorted(root.glob("*_w*.json"))}


def test_a_moved_game_is_saved_in_one_week_only(tmp_path):
    _snap(tmp_path, 11, _at(8))
    _snap(tmp_path, 12, _at(14))
    assert _held(tmp_path) == {"2026_w11.json": [], "2026_w12.json": ["2026_12_A_B"]}
    _snap(tmp_path, 11, _at(21))
    assert _held(tmp_path) == {"2026_w11.json": ["2026_11_A_B"], "2026_w12.json": []}


def test_a_copy_past_its_own_kickoff_stays_but_is_never_graded(tmp_path):
    import json
    from cfbmodel import archive as A
    _snap(tmp_path, 11, _at(8), ko=pd.Timestamp("2026-11-14T12:00Z"))
    _snap(tmp_path, 12, _at(14))                                          # moved after the first kickoff time passed
    assert _held(tmp_path) == {"2026_w11.json": ["2026_11_A_B"], "2026_w12.json": ["2026_12_A_B"]}
    games = pd.DataFrame({"game_id": [77], "kickoff": [KO], "home_score": [24.0], "away_score": [17.0]})
    assert A.grade(games, None, tmp_path) == 1
    assert [bool(json.loads(f.read_text())["results"]) for f in sorted(tmp_path.glob("*_w*.json"))] == [False, True]


def test_no_game_is_archived_twice():
    from cfbmodel import archive as A
    assert A.moved_copies() == set()


def test_college_prop_lines_of_a_moved_game_count_once(tmp_path, monkeypatch):
    import json
    from nflmodel import cfbpropboard as CB
    monkeypatch.setattr(CB, "ARCHIVE", tmp_path)
    log = pd.DataFrame({"event_id": ["e", "e", "x"], "game_id": ["2026_11_A_B", "2026_12_A_B", "2026_12_C_D"], "week": [11, 12, 12],
                        "logged": ["2026-11-13 10:00", "2026-11-14 10:00", "2026-11-14 10:00"], "player_id": "1", "market": "m", "line": 1.5})
    assert list(CB.one_game(log)["game_id"]) == ["2026_12_A_B", "2026_12_A_B", "2026_12_C_D"]     # nothing archived: the id logged last
    (tmp_path / "2026_w11.json").write_text(json.dumps({"games": {"2026_11_A_B": {}}}))
    x = CB.one_game(log).drop_duplicates(CB.KEY, keep="first")
    assert list(zip(x["game_id"], x["week"], x["logged"])) == [("2026_11_A_B", 11, "2026-11-13 10:00"), ("2026_12_C_D", 12, "2026-11-14 10:00")]
    assert list(log["game_id"])[1] == "2026_12_A_B"
