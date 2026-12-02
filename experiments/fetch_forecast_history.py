"""Fetch the rain and snow FORECAST for every played outdoor NFL home game since 2022 from
Open-Meteo's forecast archives, for experiments/rain_forecast_backtest.py.

    python experiments/fetch_forecast_history.py              # everything not yet cached
    python experiments/fetch_forecast_history.py --limit 4    # a few calls, to check it works

Two archives, one row per game in data/cache/forecast_history.csv:

- Historical Forecast API (2022 on): each hour from the newest model run at the time, so a
  forecast only a few hours old. Columns `rain_d0`, `snow_d0`: about what was known on game morning.
- Previous Runs API (January 2024 on): the forecast for the same hour as it stood 1, 2 and 3
  days earlier. Columns `rain_d1..d3`, `snow_d1..d3`. Blank before the 2024 season.

Totals are over the kickoff hour and the three after it (weather.GAME_HOURS), mm of rain and cm
of snow, the same window the board logs in data/wind_log.csv. One call per stadium per season to
each archive, 0.3 s apart, resumable: a stadium-season is written only when every call it needs
came back. Needs network to open-meteo.com; the "Forecast history" Action runs it from GitHub.
Free: no Odds API credits.

    python experiments/fetch_forecast_history.py --wind      # the kickoff-hour WIND forecast instead

`--wind` (Dec 1, 2026) writes data/cache/forecast_wind_history.csv: the 10 m wind in mph at the
kickoff hour (the board's own definition, nflmodel/weather.py), `wind_d0` from the Historical
Forecast API and `wind_d1..d3` from the Previous Runs API, for experiments/wind_forecast_backtest.py
(Project doc claude/plan-wind-under-forecast-backtest-2026-12-01.md). Same calls, same pacing,
same resume rule; the rain file is untouched.

    python experiments/fetch_forecast_history.py --wind --cfb  # the same for college games

`--cfb` (Dec 1, 2026) writes data/cfb/cache/forecast_wind_history.csv for played college games with a
closing total, not in a dome, 2022 on, at the venue coordinates in the college games file (kickoff hour in
America/New_York), for experiments/cfb_wind_forecast_backtest.py (Project doc
claude/plan-cfb-wind-under-forecast-backtest-2026-12-01.md).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nflmodel import config as C, data, weather  # noqa: E402
from fetch_wind_history import PAUSE, wanted  # noqa: E402

CACHE = C.CACHE / "forecast_history.csv"
FIRST, FIRST_LEADS = 2022, 2024
LEADS = (1, 2, 3)
BASE = "?latitude={lat}&longitude={lon}&start_date={d0}&end_date={d1}&hourly={hourly}&timezone=America%2FNew_York"
URL_NOW = "https://historical-forecast-api.open-meteo.com/v1/forecast" + BASE
URL_LEAD = "https://previous-runs-api.open-meteo.com/v1/forecast" + BASE
HOURLY_NOW = "precipitation,snowfall"
HOURLY_LEAD = ",".join(f"{v}_previous_day{n}" for n in LEADS for v in ("precipitation", "snowfall"))
WIND_CACHE = C.CACHE / "forecast_wind_history.csv"
WIND_NOW = "wind_speed_10m"
WIND_LEAD = ",".join(f"wind_speed_10m_previous_day{n}" for n in LEADS)
WIND_COLS = ["game_id", "season", "gameday", "hour", "home_team", "wind_d0"] + [f"wind_d{n}" for n in LEADS] + ["fetched"]
COLS = ["game_id", "season", "gameday", "hour", "home_team", "rain_d0", "snow_d0"] + [f"{k}_d{n}" for n in LEADS for k in ("rain", "snow")] + ["fetched"]


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "nfl-model"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["hourly"]


def fetch_wind_now(lat, lon, start, end) -> dict:
    return _get(URL_NOW.format(lat=lat, lon=lon, d0=start, d1=end, hourly=WIND_NOW) + "&wind_speed_unit=mph")


def fetch_wind_lead(lat, lon, start, end) -> dict:
    return _get(URL_LEAD.format(lat=lat, lon=lon, d0=start, d1=end, hourly=WIND_LEAD) + "&wind_speed_unit=mph")


def wind_rows_for(day_games: pd.DataFrame, now: dict, lead: dict | None, fetched: str) -> list[dict]:
    """Kickoff-hour wind (mph), the value the board reads for a game (weather.at_hour), at each lead."""
    times, ltimes = now.get("time") or [], (lead or {}).get("time") or []
    at = lambda h, k, i: None if i is None or (h.get(k) or [None] * (i + 1))[i] is None else round(float(h[k][i]), 1)
    out = []
    for g in day_games.itertuples(index=False):
        key = f"{g.gameday}T{int(g.hour):02d}:00"
        if key not in times:
            continue
        i, j = times.index(key), (ltimes.index(key) if key in ltimes else None)
        row = {"game_id": g.game_id, "season": int(g.season), "gameday": g.gameday, "hour": int(g.hour), "home_team": g.home_team,
               "wind_d0": at(now, WIND_NOW, i), "fetched": fetched}
        for n in LEADS:
            row[f"wind_d{n}"] = at(lead or {}, f"wind_speed_10m_previous_day{n}", j)
        out.append(row)
    return out


def fetch_now(lat, lon, start, end) -> dict:
    return _get(URL_NOW.format(lat=lat, lon=lon, d0=start, d1=end, hourly=HOURLY_NOW))


def fetch_lead(lat, lon, start, end) -> dict:
    return _get(URL_LEAD.format(lat=lat, lon=lon, d0=start, d1=end, hourly=HOURLY_LEAD))


def _window(hourly: dict, key: str, i: int):
    vals = [x for x in (hourly.get(key) or [])[i:i + weather.GAME_HOURS] if x is not None]
    return round(sum(vals), 2) if vals else None


def rows_for(day_games: pd.DataFrame, now: dict, lead: dict | None, fetched: str) -> list[dict]:
    times, ltimes = now.get("time") or [], (lead or {}).get("time") or []
    out = []
    for g in day_games.itertuples(index=False):
        key = f"{g.gameday}T{int(g.hour):02d}:00"
        if key not in times:
            continue
        i = times.index(key)
        row = {"game_id": g.game_id, "season": int(g.season), "gameday": g.gameday, "hour": int(g.hour), "home_team": g.home_team,
               "rain_d0": _window(now, "precipitation", i), "snow_d0": _window(now, "snowfall", i), "fetched": fetched}
        j = ltimes.index(key) if key in ltimes else None
        for n in LEADS:
            row[f"rain_d{n}"] = None if j is None else _window(lead, f"precipitation_previous_day{n}", j)
            row[f"snow_d{n}"] = None if j is None else _window(lead, f"snowfall_previous_day{n}", j)
        out.append(row)
    return out


def run(games, path=CACHE, now=fetch_now, lead=fetch_lead, limit=None, pause=PAUSE, verbose=True,
        rows=rows_for, cols=COLS) -> pd.DataFrame:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols)
    todo = wanted(games)
    todo = todo[(todo.season >= FIRST) & ~todo.game_id.isin(set(cache.game_id))]
    groups = list(todo.groupby(["lat", "lon", "season"], sort=True))
    if verbose:
        print(f"  {len(cache)} games cached, {len(todo)} to fetch in {len(groups)} stadium-seasons")
    calls = ok = failed = 0
    for (lat, lon, season), sg in groups:
        if limit is not None and calls >= limit:
            break
        try:
            calls += 1
            h0 = now(lat, lon, sg.gameday.min(), sg.gameday.max())
            h1 = None
            if season >= FIRST_LEADS:
                time.sleep(pause)
                calls += 1
                h1 = lead(lat, lon, sg.gameday.min(), sg.gameday.max())
            got = pd.DataFrame(rows(sg, h0, h1, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")), columns=cols)
            got.to_csv(path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)
            ok += 1
        except Exception as exc:
            failed += 1
            if verbose:
                print(f"  {season} {sg.home_team.iloc[0]}: {exc}")
        time.sleep(pause)
    if verbose:
        print(f"  {calls} calls, {ok} stadium-seasons ok, {failed} failed")
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols)


CFB_WIND_CACHE = Path(__file__).resolve().parent.parent / "data" / "cfb" / "cache" / "forecast_wind_history.csv"


def cfb_wanted(games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Played college games (with a closing total) not in a dome, since FIRST, at the venue's coordinates.
    Kickoff (UTC) is turned into the America/New_York hour, the time zone the archive calls ask for.
    `home_team` holds the venue name so the cache rows read like the NFL file's."""
    if games is None:
        import glob
        root = Path(__file__).resolve().parent.parent / "data" / "cfb" / "cache"
        games = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(root / "games_*.csv")))], ignore_index=True)
    g = games[(games.season >= FIRST) & games.home_score.notna() & games.total_line.notna() & (games.dome == 0)
              & games.lat.notna() & games.lon.notna() & games.kickoff.notna()].copy()
    ko = pd.to_datetime(g.kickoff, utc=True).dt.tz_convert("America/New_York")
    g["gameday"], g["hour"] = ko.dt.strftime("%Y-%m-%d"), ko.dt.hour
    g["lat"], g["lon"] = g.lat.round(4), g.lon.round(4)
    g["home_team"] = g.venue.fillna(g.home_team)
    return g


def _get_many(url: str) -> list[dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "nfl-model"})
    with urllib.request.urlopen(req, timeout=40) as r:
        got = json.loads(r.read())
    return [x["hourly"] for x in (got if isinstance(got, list) else [got])]


def run_cfb_days(g: pd.DataFrame, path=CFB_WIND_CACHE, budget: int = 4500, pause: float = 1.0, verbose: bool = True) -> None:
    """College: one call per game day for every venue playing that day (Open-Meteo takes lists of
    coordinates), game-morning archive plus, from 2024, the 1-3 days ahead archive. Open-Meteo counts each
    location as a call, so `budget` caps the locations per run under its hourly limit; resumable by day.
    (Dec 2, 2026: one season-long call per venue was too heavy; the first run timed out after 226 games.)"""
    path = Path(path)
    cache = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=WIND_COLS)
    todo = g[~g.game_id.isin(set(cache.game_id))]
    # the primary needs 2024 on: fetch those days first
    days = sorted(todo.groupby(["season", "gameday"]), key=lambda kv: (kv[0][0] < FIRST_LEADS, kv[0]))
    print(f"  {len(cache)} games cached, {len(todo)} to fetch on {len(days)} days", flush=True)
    used = ok = failed = 0
    for (season, day), dg in days:
        sites = dg.drop_duplicates(["lat", "lon"])[["lat", "lon"]]
        cost = len(sites) * (2 if season >= FIRST_LEADS else 1)
        if used + cost > budget:
            print(f"  budget reached ({used} locations); run again in an hour", flush=True)
            break
        lat = ",".join(str(x) for x in sites.lat)
        lon = ",".join(str(x) for x in sites.lon)
        try:
            now = _get_many(URL_NOW.format(lat=lat, lon=lon, d0=day, d1=day, hourly=WIND_NOW) + "&wind_speed_unit=mph")
            lead = [None] * len(sites)
            if season >= FIRST_LEADS:
                time.sleep(pause)
                lead = _get_many(URL_LEAD.format(lat=lat, lon=lon, d0=day, d1=day, hourly=WIND_LEAD) + "&wind_speed_unit=mph")
            used += cost
            fetched = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
            rows = []
            for k, (la, lo) in enumerate(zip(sites.lat, sites.lon)):
                at = dg[(dg.lat == la) & (dg.lon == lo)]
                rows += wind_rows_for(at, now[k], lead[k], fetched)
            pd.DataFrame(rows, columns=WIND_COLS).to_csv(path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)
            ok += 1
        except Exception as exc:
            failed += 1
            print(f"  {day}: {exc}", flush=True)
            used += cost
        time.sleep(pause)
    print(f"  {ok} days ok, {failed} failed, about {used} locations used", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--wind", action="store_true", help="fetch the kickoff-hour wind forecast instead of rain and snow")
    ap.add_argument("--cfb", action="store_true", help="with --wind: college games instead of NFL (Dec 1, 2026)")
    a = ap.parse_args(argv)
    if a.cfb:
        for _ in range(4):   # failed days are retried on the next pass (Open-Meteo timeouts, Dec 2, 2026)
            run_cfb_days(cfb_wanted(), budget=a.limit or 4500)
    elif a.wind:
        run(data.load_games(refresh=False), path=WIND_CACHE, now=fetch_wind_now, lead=fetch_wind_lead, limit=a.limit,
            rows=wind_rows_for, cols=WIND_COLS)
    else:
        run(data.load_games(refresh=False), limit=a.limit)


if __name__ == "__main__":
    main()
