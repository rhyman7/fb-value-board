"""scripts/credit_use.py (review item B7, Dec 18, 2026): account credits from the balance column."""
import csv
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import credit_use as CU  # noqa: E402


def _log(tmp_path, rows):
    p = tmp_path / "api_usage.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "call", "cost", "remaining"])
        w.writerows(rows)
    return p


def test_account_use_counts_other_repos_skips_out_of_order_rows_and_sees_top_ups(tmp_path):
    p = _log(tmp_path, [
        ["2026-12-01 00:00:00", "a", 10, 1000000],
        ["2026-12-01 01:00:00", "b", 5, 999900],    # 95 used elsewhere between the two rows
        ["2026-12-01 01:00:01", "c", 0, 999950],    # an older reading written late: skipped
        ["2026-12-01 02:00:00", "d", 5, 999800],
        ["2027-01-01 00:00:00", "e", 5, 5000000],   # the monthly top-up
        ["2027-01-01 01:00:00", "f", 5, 4999990],
    ])
    u = CU.use(p)
    assert u["2026-12"]["account"] == 200 and u["2026-12"]["football"] == 20 and u["2026-12"]["other"] == 180
    assert u["2027-01"]["account"] == 10 and u["2027-01"]["resets"] == 1
    d = CU.use(p, key=lambda t: t.strftime("%Y-%m-%d"), since=dt.datetime(2026, 12, 1, 1, 0, 1))
    assert d["2026-12-01"]["account"] == 100
