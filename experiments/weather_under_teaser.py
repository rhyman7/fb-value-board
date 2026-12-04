"""Weather under teasers on archived FORECASTS, NFL + CFB (Dec 4, 2026).

    python experiments/weather_under_teaser.py

Rule, written before the run (Project doc claude/plan-weather-under-teaser-2026-12-04.md):

- A (NFL): outdoor game (roof outdoors/open). 1 day ahead: (forecast wet = 2+ mm rain or any snow over the
  kickoff hour + 3 after, AND recorded kickoff temp > 35F) OR forecast kickoff wind 15+ mph. Under teased +6.
- B (CFB): outdoor game, forecast kickoff wind 15+ mph 1 day ahead, under +6 (no college rain forecast exists).
- Break-even 73.9% per leg (two-team 6-pointer at -120). Pushes no action.
- 4 measures per sport: tuning (2024: the only tuning season with 1-day forecasts) and holdout (2025), each at
  the closing and the opening total. Tuning > 73.9%; holdout > 73.9% by >= 1 binomial SE (one leg per game).
  A sport passes only on all 4. 2026 shown, not judged. Any pass is provisional.
- Side results (game morning, 2-3 days ahead, rain/snow/wind halves, 35F or colder, wind 10-19, total size,
  recorded weather, 3/4/5 points) are reported and decide nothing.
- Also: alternate-total prices (DK/FD ladders logged in data/market/alts), weekly pairing counts, luck check.

Writes experiments/out/weather_under_teaser.json and .._legs.csv.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from nflmodel import config as C, data  # noqa: E402

OUT = HERE / "out"
BE = (1 / (1 + 100 / 120)) ** 0.5          # 73.9%
TUNE, HOLD, NEW = [2024], [2025], [2026]
TUNE_D0 = [2022, 2023, 2024]
SIZES = [3, 4, 5, 6]


# ---------------------------------------------------------------- data
def nfl() -> pd.DataFrame:
    g = data.load_games(refresh=False)
    g = g[g.played & g.total_line.notna() & g.season.between(2022, 2026) & g.roof.isin(["outdoors", "open"])].copy()
    g = g.merge(data.load_openers()[["game_id", "open_total"]], on="game_id", how="left")
    rf = pd.read_csv(C.CACHE / "forecast_history.csv")[["game_id"] + [f"{k}_d{n}" for n in range(4) for k in ("rain", "snow")]]
    wf = pd.read_csv(C.CACHE / "forecast_wind_history.csv")[["game_id"] + [f"wind_d{n}" for n in range(4)]].rename(
        columns={f"wind_d{n}": f"fwind_d{n}" for n in range(4)})
    wh = pd.read_csv(C.CACHE / "weather_history.csv")[["game_id", "precip_mm", "snow_cm", "temp_f"]]
    wr = pd.read_csv(C.CACHE / "wind_history.csv")[["game_id", "wind_mph"]]
    g = g.merge(rf, on="game_id", how="left").merge(wf, on="game_id", how="left").merge(wh, on="game_id", how="left").merge(wr, on="game_id", how="left")
    g["rec_temp"] = g.temp_f.fillna(g.temp)
    g["rec_wind"] = g.wind.fillna(g.wind_mph)
    g["rec_wet"] = np.where(g.precip_mm.isna(), np.nan, ((g.precip_mm >= 2) | (g.snow_cm > 0)).astype(float))
    g["sport"] = "NFL"
    g["wkey"] = pd.to_datetime(g.gameday).dt.to_period("W-MON").astype(str)   # Tue-Mon football week
    return g


def cfb() -> pd.DataFrame:
    d = ROOT / "data" / "cfb" / "cache"
    g = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(d / "games_*.csv")))], ignore_index=True)
    g = g[g.season.between(2022, 2026) & g.home_score.notna() & g.away_score.notna() & g.total_line.notna() & g.dome.eq(0)].copy()
    g["total"] = g.home_score + g.away_score
    wf = pd.read_csv(d / "forecast_wind_history.csv")[["game_id"] + [f"wind_d{n}" for n in range(4)]].rename(
        columns={f"wind_d{n}": f"fwind_d{n}" for n in range(4)})
    g = g.merge(wf, on="game_id", how="left")
    for n in range(4):
        g[f"rain_d{n}"] = g[f"snow_d{n}"] = np.nan
    g["rec_temp"], g["rec_wind"], g["rec_wet"] = g.temp, g.wind, np.nan
    g["sport"] = "CFB"
    k = pd.to_datetime(g.kickoff, utc=True, errors="coerce").dt.tz_convert("America/New_York").dt.tz_localize(None)
    g["wkey"] = k.dt.to_period("W-MON").astype(str)
    return g


# ---------------------------------------------------------------- rules
def flags(g: pd.DataFrame, n: int) -> pd.DataFrame:
    rain, snow, wind = g[f"rain_d{n}"], g[f"snow_d{n}"], g[f"fwind_d{n}"]
    wet = ((rain >= 2) | (snow > 0)).where(rain.notna() | snow.notna())
    warm = g.rec_temp > 35
    f = pd.DataFrame(index=g.index)
    f["has_rain_fc"], f["has_wind_fc"] = rain.notna(), wind.notna()
    f["wet"] = wet.fillna(False).astype(bool)
    f["wet_warm"] = f.wet & warm.fillna(False)
    f["wet_cold"] = f.wet & (g.rec_temp <= 35).fillna(False)
    f["rain_only"] = ((rain >= 2) & ~(snow > 0)).fillna(False)
    f["snow_any"] = (snow > 0).fillna(False)
    f["w15"] = (wind >= 15).fillna(False)
    f["w10_19"] = ((wind >= 10) & (wind < 20)).fillna(False)
    f["main"] = (f.wet_warm | f.w15) if g.sport.iloc[0] == "NFL" else f.w15
    f["eligible"] = (f.has_rain_fc | f.has_wind_fc) if g.sport.iloc[0] == "NFL" else f.has_wind_fc
    return f


def rec_main(g: pd.DataFrame) -> pd.Series:
    if g.sport.iloc[0] == "NFL":
        return ((g.rec_wet == 1) & (g.rec_temp > 35)) | (g.rec_wind >= 15)
    return g.rec_wind >= 15


# ---------------------------------------------------------------- grading
def rate(x: pd.DataFrame, line: str, t: float) -> dict:
    x = x[x[line].notna()]
    r = np.sign(x[line] + t - x.total)
    w, l, p = int((r > 0).sum()), int((r < 0).sum()), int((r == 0).sum())
    n = w + l
    pct = w / n if n else None
    return {"w": w, "l": l, "p": p, "n": n, "pct": round(pct, 4) if n else None,
            "se": round((pct * (1 - pct) / n) ** 0.5, 4) if n else None}


def block(x: pd.DataFrame, t: float = 6, tune=TUNE) -> dict:
    out = {}
    for nm, ss in (("tune", tune), ("hold", HOLD), ("y2026", NEW)):
        y = x[x.season.isin(ss)]
        out[nm] = {"close": rate(y, "total_line", t), "open": rate(y, "open_total", t)}
    out["by_season_close"] = {int(s): rate(y, "total_line", t) for s, y in x.groupby("season")}
    return out


def judge(b: dict) -> dict:
    m = {}
    for side in ("close", "open"):
        tu, ho = b["tune"][side], b["hold"][side]
        m[f"tune_{side}"] = bool(tu["n"] and tu["pct"] > BE)
        m[f"hold_{side}"] = bool(ho["n"] and (ho["pct"] - BE) >= ho["se"] and ho["se"] > 0)
    m["passes"] = all(m.values())
    return m


def be_single(p: float) -> int | None:
    if not p or p <= 0 or p >= 1:
        return None
    return round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)


def p_clear(n: int, p: float) -> float:
    return float(1 - binom.cdf(np.floor(BE * n), n, p)) if n else 0.0


# ---------------------------------------------------------------- alternate ladders
def alt_prices(league: str) -> dict:
    a = pd.read_csv(ROOT / "data" / "market" / "alts" / f"{league}.csv")
    a = a[a.market == "alternate_totals"]
    def imp(pr):
        pr = np.asarray(pr, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(pr < 0, -pr / (100 - pr), 100 / (np.abs(pr) + 100))
    rows = []
    for (ev, bk), x in a.groupby(["event_id", "book"]):
        u = x[x.side == "under"].copy()
        if u.empty:
            continue
        u["ip"] = imp(u.price.to_numpy())
        main = u.iloc[(u.ip - 0.5).abs().argsort().iloc[0]]
        tgt = u[np.isclose(u.line, main.line + 6)]
        if len(tgt):
            rows.append({"book": bk, "main_line": float(main.line), "main_price": float(main.price), "plus6_price": float(tgt.price.iloc[0])})
    r = pd.DataFrame(rows)
    if r.empty:
        return {"games_books": 0}
    q = r.plus6_price.quantile([0.25, 0.5, 0.75])
    return {"snapshot": str(a.snapshot.iloc[0]), "games_books": int(len(r)),
            "by_book_median": {b: float(x.plus6_price.median()) for b, x in r.groupby("book")},
            "plus6_under_price_p25_p50_p75": [float(v) for v in q],
            "implied_breakeven_p50": round(float(imp(np.array([q.loc[0.5]]))[0]), 4)}


# ---------------------------------------------------------------- run
def run_sport(g: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    sp = g.sport.iloc[0]
    rep = {"sport": sp}
    f1 = flags(g, 1)
    main = g[f1.main]
    rep["main"] = {"rule": "A: (forecast wet & temp>35F) or forecast wind 15+, 1 day ahead" if sp == "NFL" else "B: forecast wind 15+, 1 day ahead",
                   **block(main)}
    rep["main"]["judge"] = judge(rep["main"])
    rep["main"]["sizes_all_close"] = {t: rate(main, "total_line", t) for t in SIZES}

    # side results
    side = {}
    for lead in range(4):
        f = flags(g, lead)
        if not f.eligible.any():
            continue
        tune = TUNE_D0 if lead == 0 else TUNE
        nm = {0: "game morning", 1: "1 day ahead", 2: "2 days ahead", 3: "3 days ahead"}[lead]
        cuts = {"main rule": f.main, "wind 15+": f.w15, "wind 10-19": f.w10_19}
        if sp == "NFL":
            cuts.update({"wet >35F": f.wet_warm, "wet <=35F": f.wet_cold, "rain only": f.rain_only, "snow any": f.snow_any})
        lo = 41 if sp == "NFL" else 50
        cuts.update({f"main, total < {lo}": f.main & (g.total_line < lo), f"main, total >= {lo}": f.main & (g.total_line >= lo)})
        side[nm] = {}
        for c, m in cuts.items():
            x = g[m]
            side[nm][c] = {"tune_seasons": tune, **block(x, 6, tune)}
    rep["side"] = side

    # same games, recorded weather; and recorded-weather version of the rule over all outdoor games
    rm = rec_main(g)
    rep["recorded"] = {"forecast_main_games_recorded_bad_share": round(float(rm[f1.main].mean()), 3) if f1.main.any() else None,
                       "recorded_rule_all_games": block(g[rm.fillna(False)], 6, TUNE),
                       "recorded_rule_only_games_with_d1_forecast": block(g[rm.fillna(False) & f1.eligible], 6, TUNE)}

    # parent and luck
    elig = g[f1.eligible]
    parent_t = rate(elig[elig.season.isin(TUNE)], "total_line", 6)["pct"]
    f0 = flags(g, 0)
    parent_t0 = rate(g[f0.eligible & g.season.isin(TUNE_D0)], "total_line", 6)["pct"]
    rep["parent_all_outdoor_unders_6"] = {"d1_tune_2024": parent_t, "d0_tune_2022_24": parent_t0,
                                         "d1_hold_2025": rate(elig[elig.season.isin(HOLD)], "total_line", 6)["pct"]}
    tries = []
    for nm, cuts in side.items():
        pp = parent_t0 if nm == "game morning" else parent_t
        for c, b in cuts.items():
            n = b["tune"]["close"]["n"]
            tries.append({"lead": nm, "cut": c, "n": n, "pct": b["tune"]["close"]["pct"], "p_clear": p_clear(n, pp),
                          "cleared": bool(n and b["tune"]["close"]["pct"] > BE),
                          "passed_close_both": bool(n and b["tune"]["close"]["pct"] > BE and b["hold"]["close"]["n"]
                                                    and (b["hold"]["close"]["pct"] - BE) >= b["hold"]["close"]["se"])})
    t = pd.DataFrame(tries)
    rep["luck"] = {"cuts_tried": int(len(t)), "expected_clear_tuning_by_chance": round(float(t.p_clear.sum()), 2),
                   "cleared_tuning": int(t.cleared.sum()), "cleared_tuning_and_holdout_at_close": int(t.passed_close_both.sum()),
                   "rows": t.round(4).to_dict("records")}

    # pairing: qualifying legs per football week (main rule, 1 day ahead)
    q = g[f1.main].groupby(["season", "wkey"]).size()
    weeks = g[f1.eligible].groupby(["season", "wkey"]).size().index
    q = q.reindex(weeks, fill_value=0)
    rep["pairing"] = {int(s): {"weeks": int(len(x)), "0": int((x == 0).sum()), "1": int((x == 1).sum()), "2+": int((x >= 2).sum()),
                               "legs": int(x.sum())} for s, x in q.groupby(level=0)}

    # sample accounting
    acc = []
    for s, x in g.groupby("season"):
        fx = flags(x, 1)
        f0x = flags(x, 0)
        acc.append({"season": int(s), "outdoor_played_with_close": int(len(x)), "with_open_total": int(x.open_total.notna().sum()),
                    "with_d0_rain_fc": int(f0x.has_rain_fc.sum()), "with_d0_wind_fc": int(f0x.has_wind_fc.sum()),
                    "with_d1_rain_fc": int(fx.has_rain_fc.sum()), "with_d1_wind_fc": int(fx.has_wind_fc.sum()),
                    "with_rec_temp": int(x.rec_temp.notna().sum()), "with_rec_wind": int(x.rec_wind.notna().sum()),
                    "with_rec_wet": int(pd.Series(x.rec_wet).notna().sum()),
                    "d1_wind_share": round(float(fx.has_wind_fc.mean()), 3),
                    "d1_rain_share": round(float(fx.has_rain_fc.mean()), 3) if sp == "NFL" else None,
                    "main_legs": int(fx.main.sum())})
    rep["sample_accounting"] = acc

    legs = main.assign(**{c: f1.loc[main.index, c] for c in ("wet_warm", "w15")})[
        ["sport", "game_id", "season", "wkey", "total_line", "open_total", "total", "wet_warm", "w15", "rec_temp", "rec_wind"]]
    legs = legs.assign(win6_close=np.sign(legs.total_line + 6 - legs.total), win6_open=np.sign(legs.open_total + 6 - legs.total))
    return rep, legs


def main() -> None:
    reps, legs, wk = {}, [], {}
    for g in (nfl(), cfb()):
        r, L = run_sport(g)
        reps[r["sport"]] = r
        legs.append(L)
    L = pd.concat(legs, ignore_index=True)
    # cross-sport: weeks where NFL + CFB together give 2+ legs
    cnt = L.groupby(["season", "wkey", "sport"]).size().unstack(fill_value=0)
    cnt["both"] = cnt.sum(axis=1)
    reps["cross_sport_weeks_with_2plus_legs"] = {int(s): int((x.both >= 2).sum()) for s, x in cnt.groupby(level=0)}
    reps["alternate_totals"] = {"single_bet_breakeven_for_73.9pct": be_single(BE), "nfl": alt_prices("nfl"), "cfb": alt_prices("cfb")}
    reps["break_even"] = round(BE, 4)
    OUT.mkdir(exist_ok=True)
    (OUT / "weather_under_teaser.json").write_text(json.dumps(reps, indent=1, default=str))
    L.sort_values(["sport", "season", "game_id"]).to_csv(OUT / "weather_under_teaser_legs.csv", index=False)
    for sp in ("NFL", "CFB"):
        m = reps[sp]["main"]
        print(sp, m["rule"], json.dumps({k: m[k] for k in ("tune", "hold", "y2026", "judge")}))
    print("luck", {sp: {k: v for k, v in reps[sp]["luck"].items() if k != "rows"} for sp in ("NFL", "CFB")})


if __name__ == "__main__":
    main()
