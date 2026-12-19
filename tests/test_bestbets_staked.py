"""Review item B9 (Dec 19, 2026): the Best Bets record's headline counts bets with a stake."""
import datetime as dt

import pandas as pd

from nflmodel import bestbets as B
from nflmodel import ledger as L


def test_summary_splits_staked_and_no_stake(tmp_path):
    path, res = tmp_path / "bb.csv", tmp_path / "bbr.csv"
    base = {"season": 2026, "week": 14, "market": "Spread", "side": "home", "tier": "model", "book": "draftkings",
            "line": -3.0, "odds": -110, "odds_net": -110, "ev": 0.03, "anchor_spread": 3, "anchor_total": 44, "on_card": 1,
            "kickoff": "2026-12-06T18:00Z", "at": "2026-12-05 10:00", "claim_ev": None, "claim_basis": None}
    rows = [{**base, "row_id": f"g{i}|Spread|home", "game_id": f"g{i}", "data_id": f"g{i}", "pick": f"T{i} -3", "stake": st}
            for i, st in enumerate([0.01, 0.02, 0.0, 0.0, 0.0])]
    pd.DataFrame(rows).reindex(columns=B.COLS).to_csv(path, index=False)
    out = [{"row_id": r["row_id"], "graded_at": "2026-12-07 10:00", "home_score": 1, "away_score": 0,
            "result": res_, "units": u, "close_line": None, "close_prob": None, "clv": c, "close_book": None, "close_novig": None}
           for r, res_, u, c in zip(rows, ["W", "L", "W", "W", "W"], [0.9091, -1, 0.9091, 0.9091, 0.9091], [0.01, -0.01, -0.03, -0.03, -0.03])]
    pd.DataFrame(out, columns=L.RES_COLS).to_csv(res, index=False)
    s = B.summary(path, res, now=dt.datetime(2026, 12, 8, tzinfo=dt.timezone.utc))
    assert s["all"]["graded"] == 5 and (s["all"]["w"], s["all"]["l"]) == (4, 1)
    assert s["staked"]["graded"] == 2 and (s["staked"]["w"], s["staked"]["l"]) == (1, 1)
    assert s["no_stake"]["graded"] == 3 and s["no_stake"]["w"] == 3
    assert s["staked"]["return"] == s["all"]["return"]          # money sits only on staked bets


def test_empty_summary_has_both_blocks(tmp_path):
    s = B.summary(tmp_path / "none.csv", tmp_path / "none_r.csv")
    assert s["staked"]["n"] == 0 and s["no_stake"]["n"] == 0
