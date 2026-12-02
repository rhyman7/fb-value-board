"""Back-test the COLLEGE wind under on archived forecasts (not the wind recorded at the game).

    python experiments/cfb_wind_forecast_backtest.py

Reads data/cfb/cache/forecast_wind_history.csv (experiments/fetch_forecast_history.py --wind --cfb, the
"Forecast history" Action with "college" ticked) and applies the NFL script's rule
(experiments/wind_forecast_backtest.py: same bands, leads and grading) to college games: played FBS games
with a closing total, not in a dome, 2022 on, at the venue (neutral sites included).

Rule, set Dec 1, 2026 before any college forecast was fetched (Project doc
claude/plan-cfb-wind-under-forecast-backtest-2026-12-01.md):

- Primary: forecast 10-19 mph one day ahead, bet the under, 2024 on, graded at the closing total
  (`total_line`, the college file's consensus close) and the opening total (`open_total`), flat -110.
- A proposal to add college to the staked wind tier (half stake) goes to Ryan only if the primary rule wins
  more than 52.4% at both lines and the final score averages below the closing total. Otherwise college
  wind stays a display tag. Nothing changes without Ryan either way.
- Reported, not deciding: the other leads, 10-14 and 15-19 apart, by season, the same games on recorded
  wind, the "total already dropped 1.5+" skip (open vs close). The band is never re-chosen on this data.

Writes experiments/out/cfb_wind_forecast_backtest.json.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from wind_forecast_backtest import report  # noqa: E402

ROOT = HERE.parent / "data" / "cfb" / "cache"
CACHE = ROOT / "forecast_wind_history.csv"
OUT = HERE / "out" / "cfb_wind_forecast_backtest.json"


def games() -> pd.DataFrame:
    g = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(ROOT / "games_*.csv")))], ignore_index=True)
    g["played"] = g.home_score.notna() & g.away_score.notna()
    g["total"] = g.home_score + g.away_score
    g["roof"] = g.dome.map({0: "outdoors", 1: "dome"})
    return g


def accounting(g: pd.DataFrame, fc: pd.DataFrame) -> list:
    out = []
    for s, x in g[g.season >= 2022].groupby("season"):
        row = {"season": int(s), "games_in_file": int(len(x))}
        x = x[x.played]
        row["played"] = int(len(x))
        x = x[x.total_line.notna()]
        row["with_closing_total"] = int(len(x))
        row["dome_dropped"] = int((x.dome == 1).sum())
        x = x[x.dome == 0]
        row["no_coordinates_dropped"] = int(x.lat.isna().sum())
        x = x[x.lat.notna()]
        row["eligible"] = int(len(x))
        f = fc[fc.season == s]
        row["with_forecast_row"] = int(x.game_id.isin(f.game_id).sum())
        row["with_d0"] = int(x.game_id.isin(f[f.wind_d0.notna()].game_id).sum())
        row["with_d1"] = int(x.game_id.isin(f[f.wind_d1.notna()].game_id).sum())
        row["with_opening_total"] = int(x.open_total.notna().sum())
        row["matched_share"] = round(row["with_forecast_row"] / max(row["eligible"], 1), 3)
        row["under_95pct"] = row["matched_share"] < 0.95
        out.append(row)
    return out


def main() -> None:
    fc = pd.read_csv(CACHE)
    g = games()
    frame = fc.merge(g[["game_id", "week", "total", "total_line", "open_total", "played", "wind", "roof", "neutral"]],
                     on="game_id", how="inner")
    frame = frame[frame.played & frame.total_line.notna()]
    rep = report(frame)
    rep["note"] = "college; total_line is the file's consensus close; open_total its consensus opener"
    rep["sample_accounting"] = accounting(g, fc)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
