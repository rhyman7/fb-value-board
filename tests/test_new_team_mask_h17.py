"""Fix H17 (review F-18, Dec 15, 2026): roles.features' new_team flag reads the played/active mask from
the sorted frame, so it is right whatever order the input rows come in."""
import numpy as np
import pandas as pd

from nflmodel import roles


def _R(table):
    ids = table[["game_id", "player_id"]]
    return {
        "snaps": ids.assign(offense_snaps=30.0, offense_pct=0.5),
        "ctx_player": ids.assign(team=table["team"], car_close=1.0, tgt_close=1.0),
        "ctx_team": table.drop_duplicates(["game_id", "team"])[["game_id", "team"]].assign(
            team_car_close=10.0, team_db_close=10.0, plays=60.0, n_neutral=40.0, pass_neutral=0.55),
        "depth": pd.DataFrame(columns=["season", "week", "team", "player_id", "depth"]),
        "bio": pd.DataFrame({"player_id": ["a", "b"], "birth_date": ["1998-01-01"] * 2, "draft_pick": [10, 50],
                             "rookie_season": [2020, 2020]}),
    }


def _table():
    # player a: DET weeks 1-2, sat out week 3 (still DET), then MIN weeks 4-5 -> new team at week 4 only
    # player b: GB weeks 1-5, inactive in week 2
    rows = []
    for w in range(1, 6):
        rows.append(dict(player_id="a", team="DET" if w <= 3 else "MIN", week=w, active=0 if w == 3 else 1))
        rows.append(dict(player_id="b", team="GB", week=w, active=0 if w == 2 else 1))
    t = pd.DataFrame(rows)
    t["season"], t["t"], t["played"], t["group"] = 2026, t["week"].astype(float), 1, "WR"
    t["opp"] = "X"
    t["game_id"] = "2026_" + t["week"].astype(str).str.zfill(2) + "_" + t["team"]
    return t


def _new_team(table):
    f = roles.features(table, _R(table))[["game_id", "player_id", "new_team"]]
    f = f.merge(table[["game_id", "player_id", "week"]], on=["game_id", "player_id"])
    return f.set_index(["player_id", "week"])["new_team"].sort_index()


def test_new_team_flags_the_first_game_with_a_new_team():
    nt = _new_team(_table())
    assert nt.loc[("a", 4)] == 1.0 and nt.loc[("a", [1, 2, 3, 5])].eq(0).all() and nt.loc["b"].eq(0).all()


def test_new_team_does_not_depend_on_row_order():
    t = _table()
    shuffled = t.sample(frac=1, random_state=3).reset_index(drop=True)          # unsorted, as the projection frame is
    assert _new_team(shuffled).equals(_new_team(t))
    by_week = t.sort_values(["week", "player_id"]).reset_index(drop=True)
    assert _new_team(by_week).equals(_new_team(t))
