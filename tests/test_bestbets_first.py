"""Review item I11 (Dec 19, 2026): the Best Bets record graded at each bet's first card entry."""
import datetime as dt

import pandas as pd

from nflmodel import bestbets as BB

COLS = BB.COLS


def _row(at, line, odds, on_card=1, stake=0.01, rid="2026_15_A_B|Spread|home", gid="2026_15_A_B"):
    r = {c: None for c in COLS}
    r.update(row_id=rid, at=at, season=2026, week=15, game_id=gid, data_id=gid, kickoff="2026-12-20T18:00Z",
             market="Spread", side="home", pick="B -3", tier="price", book="draftkings", line=line, odds=odds,
             odds_net=odds, ev=0.02, stake=stake, anchor_spread=3.0, anchor_total=44.0, on_card=on_card)
    return r


def _write(tmp_path, rows):
    p = tmp_path / "bestbets.csv"
    pd.DataFrame(rows, columns=COLS).to_csv(p, index=False)
    return p


def test_first_takes_the_first_listed_entry_and_keeps_the_final_stake(tmp_path):
    p = _write(tmp_path, [
        _row("2026-12-14 15:00", -2.5, -105, on_card=0),          # seen, not yet on the card
        _row("2026-12-15 15:00", -3.0, -110, stake=0.0),          # first listed: this one
        _row("2026-12-20 17:40", -3.5, -115, stake=0.012),        # last entry before kickoff
    ])
    now = dt.datetime(2026, 12, 21, tzinfo=dt.timezone.utc)
    last, first = BB.final(p, now), BB.first(p, now)
    assert float(last.loc[0, "line"]) == -3.5 and float(first.loc[0, "line"]) == -3.0
    assert float(first.loc[0, "odds_net"]) == -110 and first.loc[0, "first_at"] == "2026-12-15 15:00"
    assert float(first.loc[0, "stake"]) == 0.012                   # the final entry's stake, so groups match the headline


def test_first_summary_reads_its_own_results_file(tmp_path):
    p = _write(tmp_path, [_row("2026-12-15 15:00", -3.0, -110), _row("2026-12-20 17:40", -3.5, -115)])
    res = tmp_path / "bestbets_first_results.csv"
    now = dt.datetime(2026, 12, 21, tzinfo=dt.timezone.utc)
    assert BB.first_summary(p, res, now) is None                   # nothing graded yet
    pd.DataFrame([{"row_id": "2026_15_A_B|Spread|home", "graded_at": "2026-12-21 00:00", "home_score": 24, "away_score": 20,
                   "result": "W", "units": 0.9091, "clv": 0.03}]).to_csv(res, index=False)
    s = BB.first_summary(p, res, now)
    assert s["staked"]["w"] == 1 and s["staked"]["clv"] == 0.03 and s["median_hours"] == 123.0
    assert BB.summary(p, tmp_path / "bestbets_results.csv", now, first_path=res)["first"]["all"]["graded"] == 1
