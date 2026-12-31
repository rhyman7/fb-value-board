"""College bowls are left out of every record, test and backtest (Ryan, Dec 20, 2026; nflmodel/bowls.py)."""
import json

import pandas as pd

from nflmodel import bowls


def test_playoff_rule_all_eras():
    assert bowls.playoff_note("College Football Playoff Quarterfinal at the Rose Bowl")
    assert bowls.playoff_note("Chick-fil-A Peach Bowl - CFP Semifinal")
    assert bowls.playoff_note("Allstate Sugar Bowl - Semifinal")
    assert bowls.playoff_note("CFP NATIONAL CHAMPIONSHIP PRES. BY AT&T")
    assert not bowls.playoff_note("Union Home Mortgage Gasparilla Bowl")
    assert not bowls.playoff_note("Frisco Football Classic")


def test_postseason_list_counts():
    t = bowls.read()
    by = t.groupby(["season", "kind"]).size().unstack()
    assert all(by.loc[str(s), "cfp"] == 3 for s in range(2014, 2024))
    assert all(by.loc[str(s), "cfp"] == 11 for s in range(2024, 2027))
    assert set(t["kind"]) == {"bowl", "cfp"}
    assert t["game_id"].is_unique


def test_lookups():
    assert bowls.is_bowl("401874403") and bowls.is_bowl(401874403) and bowls.is_bowl("401874403.0")
    assert not bowls.is_bowl("401874295")                 # CFP first round, Indiana at BYU
    assert not bowls.is_bowl("2026_15_MIA_GB")            # an NFL id never matches
    s = bowls.is_bowl(pd.Series(["401874403", "401874295", None]))
    assert s.tolist() == [True, False, False]
    x = pd.DataFrame({"data_id": ["401874403", "401874295"], "v": [1, 2]})
    assert bowls.drop_bowls(x)["v"].tolist() == [2]
    assert bowls.round_of("401874295") == "First Round" and bowls.round_of("401874403") == "Bowl"
    assert bowls.round_of("123") is None


def test_parlays_all_bowl_only(monkeypatch):
    monkeypatch.setattr(bowls, "key_map", lambda: {"B1": "401874403", "P1": "401874295"})
    leg = lambda g: {"g": g}
    assert bowls.all_bowl_legs(json.dumps([leg("B1")]))
    assert not bowls.all_bowl_legs(json.dumps([leg("B1"), leg("P1")]))   # a mixed parlay counts as is
    assert not bowls.all_bowl_legs(json.dumps([leg("2026_15_MIA_GB")]))
    assert not bowls.all_bowl_legs("not json")


def test_refresh_adds_only_new_or_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(bowls, "PATH", tmp_path / "postseason.csv")
    sched = pd.DataFrame({"id": [1, 2, 3], "season_type": [2, 3, 3],
                          "notes_headline": ["SEC Championship", "Myrtle Beach Bowl", "College Football Playoff First Round Game"]})
    assert bowls.refresh(2026, fetch=lambda: sched) == 2
    t = bowls.read()
    assert dict(zip(t["game_id"], t["kind"])) == {"2": "bowl", "3": "cfp"}
    assert bowls.refresh(2026, fetch=lambda: sched) == 0
    assert bowls.refresh(2026, fetch=lambda: (_ for _ in ()).throw(OSError("down"))) == 0


def test_past_weeks_leaves_bowls_out(tmp_path):
    """The college weekly record (cfbmodel/archive.py) missed the Dec 20 rule until Dec 31, 2026."""
    from cfbmodel import archive as A
    game = lambda i, e: {"id": i, "game_id": e, "home": "H", "away": "A", "proj": {"margin": 3.0, "total": 44.0}, "bets": [],
                         "market": {"spread": 2.5, "total": 44.5}, "frozen_at": "x", "backfilled": False}
    d = {"season": 2026, "week": 20, "games": {"b": game("b", 401874403), "p": game("p", 401874295)}, "players": {"b": [], "p": []}, "teams": {},
         "results": {k: {"home_score": 24, "away_score": 17, "bets": []} for k in "bp"}, "actuals": {}}
    A._save(tmp_path / "2026_w20.json", d)
    row = A.write_index(tmp_path)[0]
    assert (row["games"], row["graded"], row["winners"], row["bowls"]) == (1, 1, [1, 0], ["b"])
    assert set(json.loads((tmp_path / "2026_w20.json").read_text())["games"]) == {"b", "p"}   # the archive itself keeps them
