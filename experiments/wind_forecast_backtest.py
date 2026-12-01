"""Back-test the wind under on archived FORECASTS (not the wind recorded at the game).

    python experiments/wind_forecast_backtest.py

Reads data/cache/forecast_wind_history.csv (experiments/fetch_forecast_history.py --wind, run by the
"Forecast history" Action with "wind" ticked) and grades the under in outdoor NFL home games whose
kickoff-hour wind forecast was in the board's band (slate.WIND_LO <= mph < slate.WIND_HI, 10-19 mph),
at the closing total and, from 2024, the opening total (nfelo). Writes experiments/out/wind_forecast_backtest.json.

The rule, set Dec 1, 2026 before any wind forecast was fetched (Project doc
claude/plan-wind-under-forecast-backtest-2026-12-01.md):

- Primary: forecast 10-19 mph one day ahead, bet the under. 2024 on.
- The wind tier keeps its half stake (sheet.WIND_STAKE_SCALE) only if the primary rule wins more than
  52.4% at both the opening and the closing total and the final score averages below the closing
  total; otherwise taking it off the stakes is proposed to Ryan. Full stake is not decided here.
- Reported, not deciding: the other leads (game morning from 2022; 2 and 3 days ahead), 10-14 and
  15-19 mph apart, the same games on recorded wind, and the board's "total already dropped 1.5+"
  skip approximated with the opening and closing totals. The band is never re-chosen on this data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nflmodel import config as C, data, sheet, slate  # noqa: E402

CACHE = C.CACHE / "forecast_wind_history.csv"
OUT = HERE / "out" / "wind_forecast_backtest.json"
LEADS = {"game morning": 0, "1 day ahead": 1, "2 days ahead": 2, "3 days ahead": 3}
BREAK_EVEN = 110 / 210
LO, HI = slate.WIND_LO, slate.WIND_HI


def grade(x: pd.DataFrame, line: str) -> dict:
    x = x[x[line].notna()]
    res = np.sign(x[line] - x.total)
    w, l, p = int((res > 0).sum()), int((res < 0).sum()), int((res == 0).sum())
    n = w + l
    return {"w": w, "l": l, "push": p, "win_pct": round(w / n, 4) if n else None,
            "return_at_110": round((w * 100 / 110 - l) / n, 4) if n else None,
            "se": round(float(np.sqrt(0.25 / n)), 4) if n else None,
            "avg_total_minus_line": round(float((x.total - x[line]).mean()), 2) if len(x) else None}


def bands(mph: pd.Series) -> dict:
    return {f"{LO:.0f}-{HI - 1:.0f} mph (the tier)": (mph >= LO) & (mph < HI),
            f"{LO:.0f}-14 mph": (mph >= LO) & (mph < 15), f"15-{HI - 1:.0f} mph": (mph >= 15) & (mph < HI),
            f"{HI:.0f}+ mph": mph >= HI}


def report(frame: pd.DataFrame) -> dict:
    rep = {"games": int(len(frame)), "seasons": sorted(int(s) for s in frame.season.unique()), "band": [LO, HI], "leads": {}}
    for name, n in LEADS.items():
        mph = frame.get(f"wind_d{n}")
        if mph is None or not mph.notna().any():
            continue
        have = frame[mph.notna()]
        lead = {"games_with_forecast": int(len(have)), "seasons": sorted(int(s) for s in have.season.unique()), "bands": {}}
        for b, m in bands(mph).items():
            x = frame[m.fillna(False)]
            k = {"n": int(len(x)), "close": grade(x, "total_line"), "open": grade(x, "open_total"),
                 "line_move_open_to_close": round(float((x.total_line - x.open_total).mean()), 2) if x.open_total.notna().any() else None,
                 "by_season": {int(s): grade(g, "total_line") for s, g in x.groupby("season")}}
            if "wind" in x and x.wind.notna().any():
                k["recorded_wind_in_band_share"] = round(float(((x.wind >= LO) & (x.wind < HI))[x.wind.notna()].mean()), 3)
            lead["bands"][b] = k
        tier = frame[((mph >= LO) & (mph < HI)).fillna(False)]
        moved = (tier.open_total - tier.total_line) >= sheet.WIND_MOVED
        lead["tier_without_moved_totals_approx"] = {"close": grade(tier[~moved.fillna(False)], "total_line"),
                                                    "open": grade(tier[~moved.fillna(False)], "open_total")}
        if "wind" in frame:
            rec = have[(have.wind >= LO) & (have.wind < HI)]
            lead["same_games_on_recorded_wind"] = {"n": int(len(rec)), "close": grade(rec, "total_line"), "open": grade(rec, "open_total")}
            both_known = have[have.wind.notna()]
            lead["forecast_minus_recorded_mph"] = round(float((both_known[f"wind_d{n}"] - both_known.wind).mean()), 2) if len(both_known) else None
        rep["leads"][name] = lead
    p = rep["leads"].get("1 day ahead", {}).get("bands", {}).get(f"{LO:.0f}-{HI - 1:.0f} mph (the tier)")
    if p:
        c, o = p["close"], p["open"]
        ok = all(v["win_pct"] is not None and v["win_pct"] > BREAK_EVEN and v["avg_total_minus_line"] is not None
                 and v["avg_total_minus_line"] < 0 for v in (c, o))
        rep["primary"] = {"rule": f"forecast {LO:.0f}-{HI - 1:.0f} mph 1 day ahead, under", "close": c, "open": o,
                          "keeps_half_stake": bool(ok)}
    return rep


def main() -> None:
    fc = pd.read_csv(CACHE)
    games = data.load_games(refresh=False)
    frame = fc.merge(games[["game_id", "week", "total", "total_line", "played", "wind", "roof"]], on="game_id", how="inner")
    frame = frame.merge(data.load_openers()[["game_id", "open_total"]], on="game_id", how="left")   # nfelo, totals from 2024
    frame = frame[frame.played & frame.total_line.notna()]
    rep = report(frame)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
