"""Build the college value board.

    python run_cfb.py                  download data, rate teams, backtest, build docs/cfb/
    python run_cfb.py --no-backtest    daily refresh
    python run_cfb.py --offline        no ESPN lines or wind forecasts (for testing)
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", category=RuntimeWarning)

from cfbmodel import pipeline  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-backtest", action="store_true")
    ap.add_argument("--no-refresh", action="store_true", help="use cached data only")
    ap.add_argument("--offline", action="store_true", help="skip ESPN lines and wind forecasts")
    a = ap.parse_args()
    try:
        pipeline.run(refresh=not a.no_refresh, with_backtest=not a.no_backtest, live=not a.offline)
    except pipeline.fetchguard.BuildStop as exc:      # the Action stops here, commits nothing: the last board stays up
        raise SystemExit(f"Build stopped: {exc}. The college board was not rebuilt; the last one stays live.")
