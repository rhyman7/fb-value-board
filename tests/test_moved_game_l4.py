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
