"""Fix B2 (Dec 4, 2026): the ledgers store the closing book's raw no-vig chance (close_novig,
close_book) beside the curve-adjusted close_prob, and a moneyline's close_line stays blank."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from nflmodel import ledger as L, odds as O

ROOT = Path(__file__).resolve().parents[1]
CLOSE = {"spread_line": -3.5, "home_spread_odds": -105, "away_spread_odds": -115, "total_line": 44.5,
         "over_odds": -110, "under_odds": -110, "home_moneyline": -180, "away_moneyline": 155, "close_book": "pinnacle"}


def test_raw_close_by_market():
    h, a = O.no_vig_power(-180, 155)
    assert L.raw_close(CLOSE, "Moneyline", "home") == {"close_book": "pinnacle", "close_novig": round(float(h), 4), "close_at": None}
    assert L.raw_close(CLOSE, "Moneyline", "away")["close_novig"] == round(float(a), 4)
    sh, sa = O.no_vig(-105, -115)
    assert L.raw_close(CLOSE, "Spread", "away")["close_novig"] == round(float(sa), 4)
    assert L.raw_close(CLOSE, "Total", "under")["close_novig"] == 0.5
    assert L.raw_close({**CLOSE, "away_moneyline": float("nan")}, "Moneyline", "home")["close_novig"] is None
    assert L.raw_close(CLOSE, "1H Spread", "home") == {"close_book": None, "close_novig": None, "close_at": None}
    assert L.raw_close(None, "Spread", "home")["close_novig"] is None


def test_old_results_file_gets_the_new_columns_before_appending(tmp_path):
    rp = tmp_path / "ledger_results.csv"
    old = pd.DataFrame([{"row_id": "a", "graded_at": "2026-11-01 10:00", "home_score": 1, "away_score": 0, "result": "W",
                         "units": 1.0, "close_line": 3.0, "close_prob": 0.5, "clv": 0.01}])
    old.to_csv(rp, index=False)
    L._append_results(rp, [{"row_id": "b", "result": "L", "units": -1.0, "close_book": "pinnacle", "close_novig": 0.48}])
    out = pd.read_csv(rp)
    assert list(out.columns) == L.RES_COLS and len(out) == 2
    assert out.loc[0, "clv"] == 0.01 and pd.isna(out.loc[0, "close_novig"]) and out.loc[1, "close_novig"] == 0.48


def test_no_new_moneyline_close_line_in_the_ledgers():
    """Since Dec 3, 2026 a moneyline row's close_line is blank (it used to hold the game's closing
    total). The older rows are cleared by scripts/backfill_close_novig.py (the one-time Action),
    so only rows graded from that day are held here: the Update runs' tests pass before it runs."""
    for f in ("ledger_results", "bestbets_results"):
        for d in ("data", "data/cfb"):
            res = pd.read_csv(ROOT / d / f"{f}.csv", dtype={"row_id": str})
            ml = res[res["row_id"].str.contains("|Moneyline|", regex=False, na=False) & (res["graded_at"].astype(str) >= "2026-12-03")]
            assert ml["close_line"].isna().all(), f"{d}/{f}"
