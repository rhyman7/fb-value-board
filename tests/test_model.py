"""Run with:  python -m pytest -q   (or just: python tests/test_model.py)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import bets, distributions as D, odds as O  # noqa: E402

close = lambda a, b, tol=1e-4: abs(float(a) - float(b)) < tol


def test_odds_conversions():
    assert close(O.implied_prob(-110), 110 / 210)
    assert close(O.implied_prob(150), 0.4)
    assert close(O.american_to_decimal(-110), 1 + 100 / 110)
    a, b = O.no_vig(-110, -110)
    assert close(a, 0.5) and close(b, 0.5)
    a, b = O.no_vig(-180, 150)
    assert close(a + b, 1)
    assert close(O.hold(-110, -110), 2 * 110 / 210 - 1)


def test_expected_value_and_kelly():
    assert close(O.expected_value(0.55, -110), 0.55 * 100 / 110 - 0.45)
    assert close(O.expected_value(0.5, -110), -0.04545)
    assert close(O.expected_value(0.5, -110, p_push=0.1), 0.5 * 100 / 110 - 0.4)
    assert close(O.kelly(0.5, -110), 0.0)                       # no edge, no bet
    assert close(O.kelly(0.55, 100), 0.10)                      # classic: p - q at even money


def test_distribution_sums_and_anchor():
    mult = np.ones(len(D.MARGINS))
    mult[D.MARGINS == 3] = mult[D.MARGINS == -3] = 2.5          # a key number
    p = D.pmf([3.0, -6.5], 11.5, D.MARGINS, mult)
    assert np.allclose(p.sum(axis=1), 1)
    over, push, under = D.over_push_under(p, D.MARGINS, [3.0, -6.5])
    assert push[0] > 0.05 and push[1] == 0                      # whole numbers push, half points cannot
    # anchoring: with no disagreement, each side matches the target probability
    for target in (0.5, 0.52):
        loc = D.anchor([3.0, 7.0, -2.5], target, 11.5, D.MARGINS, mult)
        o, pu, u = D.over_push_under(D.pmf(loc, 11.5, D.MARGINS, mult), D.MARGINS, [3.0, 7.0, -2.5])
        assert np.allclose(o / (1 - pu), target, atol=2e-3)


def _one_game(**kw):
    base = dict(game_id="g", season=2026, week=1, home_team="HOM", away_team="AWY", spread_line=3.0, total_line=44.5,
                home_spread_odds=-110.0, away_spread_odds=-110.0, over_odds=-110.0, under_odds=-110.0,
                home_moneyline=-160.0, away_moneyline=135.0, model_margin=3.0, model_total=44.5,
                proj_margin=3.0, proj_total=44.5)
    base.update(kw)
    return pd.DataFrame([base])


DIST = {"margin": np.ones(len(D.MARGINS)), "total": np.ones(len(D.TOTALS)), "sd_margin": 11.5, "sd_total": 13.0, "sd_win": 11.4}


def test_no_disagreement_means_no_edge():
    b = bets.price_games(_one_game(), DIST, "proj")
    assert len(b) == 6
    assert np.allclose(b["edge"], 0, atol=3e-3)                 # model agrees with the no-vig market
    assert (b["ev"] < 0).all()                                  # so every bet just pays the vig
    assert (b["stake"] == 0).all()


def test_disagreement_moves_the_right_side():
    b = bets.price_games(_one_game(proj_margin=6.0, proj_total=48.0), DIST, "proj").set_index("pick")
    assert b.loc["HOM -3", "edge"] > 0 > b.loc["AWY +3", "edge"]
    assert b.loc["HOM ML", "edge"] > 0 > b.loc["AWY ML", "edge"]
    assert b.loc["Over 44.5", "edge"] > 0 > b.loc["Under 44.5", "edge"]
    for a, c in (("HOM -3", "AWY +3"), ("HOM ML", "AWY ML"), ("Over 44.5", "Under 44.5")):
        assert close(b.loc[a, "model_prob"] + b.loc[c, "model_prob"], 1, 1e-6)


def test_grading():
    g = _one_game(result=3.0, total=50.0, proj_margin=6.0)
    b = bets.price_games(g, DIST, "proj").set_index("pick")
    assert b.loc["HOM -3", "profit"] == 0 and b.loc["AWY +3", "profit"] == 0     # landed on the number: push
    assert close(b.loc["Over 44.5", "profit"], 100 / 110) and b.loc["Under 44.5", "profit"] == -1
    assert close(b.loc["HOM ML", "profit"], 100 / 160) and b.loc["AWY ML", "profit"] == -1


def test_ratings_do_not_see_the_future():
    """Ratings for a week must be identical whether or not later games exist."""
    from nflmodel import config as C, data
    from nflmodel.ratings import RatingEngine
    if not (C.CACHE / "team_games_2024.csv").exists():
        return                                                   # no data downloaded yet
    games, tg, qb = data.load_all(refresh=False, verbose=False)
    cut = 202410
    full = RatingEngine(tg, qb, games=games).ratings_at(cut)
    past = RatingEngine(tg[tg.order < cut], qb[qb.order < cut], games=games[games.order < cut]).ratings_at(cut)
    for m in ("pass", "rush", "sr", "pts"):
        assert np.allclose(full[m]["off"], past[m]["off"]) and np.allclose(full[m]["def"], past[m]["def"])
    assert np.allclose(full["mkt"]["R"], past["mkt"]["R"]) and np.allclose(full["qb_base"], past["qb_base"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def _ctx_games():
    return pd.DataFrame({
        "game_id": ["a", "b", "c"], "home_team": ["NYG", "BUF", "JAX"], "away_team": ["SEA", "MIA", "HOU"],
        "neutral": [0, 0, 1], "indoor": [0, 0, 0], "played": [True, True, True], "gametime": ["13:00", "20:20", "09:30"],
        "wind": [12.0, np.nan, 5.0], "temp": [50.0, 30.0, 60.0], "hfa": [1.5, 1.5, 0.0], "div_game": [0, 1, 1],
    })


def test_context_features():
    from nflmodel.features_ext import add_context
    d = add_context(_ctx_games())
    assert d.loc[2, "travel"] == 0 and d.loc[2, "tz_east"] == 0          # neutral site: nobody is the traveller
    assert d.loc[0, "travel"] > 3.5 and d.loc[0, "tz_east"] == 3          # Seattle flying to New Jersey
    assert d.loc[0, "west_early"] == 1                                    # Pacific team, 1 p.m. Eastern
    assert d.loc[1, "wind_known"] == 0 and d.loc[1, "wind"] > 0           # blank wind becomes the median, flagged unknown
    assert d.loc[1, "cold"] == 15 and d.loc[1, "hfa_div"] == 1.5


def test_wind_forecast_failure_is_harmless(monkeypatch):
    from nflmodel import weather
    g = _ctx_games().assign(played=False, gameday=pd.Timestamp(pd.Timestamp.now(tz="UTC").date()), wind=np.nan)
    def boom(*a, **k):
        raise OSError("no network")
    monkeypatch.setattr(weather, "_fetch", boom)
    out = weather.fill_wind(g, verbose=False, log=False)
    assert out["wind"].isna().all() and (out["wind_source"] == "").all()
    monkeypatch.setattr(weather, "_fetch", lambda *a, **k: [float(h) for h in range(24)])
    out = weather.fill_wind(g, verbose=False, log=False)
    assert out.loc[0, "wind"] == 13 and out.loc[0, "wind_source"] == "forecast"   # kickoff hour 13
    assert np.isnan(out.loc[2, "wind"])                                            # neutral site skipped


def test_wind_log_appends(tmp_path):
    from nflmodel import weather
    path = tmp_path / "wind_log.csv"
    weather.log_forecasts({"g1": 12.34}, path)
    weather.log_forecasts({"g1": {"mph": 14.0, "gust": 22.6, "dir": 270}, "g2": 3.0}, path, home={"g1": "GB"})
    log = pd.read_csv(path)
    assert len(log) == 3 and list(log.columns) == weather.LOG_COLS and log.wind_mph.iloc[0] == 12.3
    assert np.isnan(log.gust_mph.iloc[0]) and log.gust_mph.iloc[1] == 22.6 and log.dir_deg.iloc[1] == 270
    assert log.along_mph.iloc[1] == 0 and log.cross_mph.iloc[1] == 14.0        # a west wind across Lambeau (north-south)
    assert np.isnan(log.along_mph.iloc[2])                                    # no direction, no components


def test_wind_log_old_rows_stay_readable(tmp_path):
    """A log written with the three original columns is rewritten with the new header on the
    first append after the change; the old rows keep blanks in the new columns."""
    from nflmodel import weather
    from cfbmodel import weather as cw
    path = tmp_path / "wind_log.csv"
    path.write_text("game_id,fetched,wind_mph\nold,2026-10-19 11:06,12.7\n")
    weather.log_forecasts({"new": {"mph": 9.0, "gust": 15.0, "dir": 180}}, path, home={"new": "CHI"})
    log = weather.read_log(path)
    assert list(log.columns) == weather.LOG_COLS and len(log) == 2
    assert log.loc[0, "game_id"] == "old" and log.loc[0, "wind_mph"] == 12.7 and np.isnan(log.loc[0, "gust_mph"])
    assert log.loc[1, "gust_mph"] == 15.0 and log.loc[1, "along_mph"] == 9.0 and log.loc[1, "cross_mph"] == 0
    # the college log has no field bearings, so no along/cross columns
    cpath = tmp_path / "cfb_wind_log.csv"
    cpath.write_text("game_id,fetched,wind_mph\n401,2026-10-19 21:05,5.4\n")
    cw.log_forecasts({402: {"mph": 7.5, "gust": None, "dir": 45.4}}, cpath)
    clog = pd.read_csv(cpath)
    assert list(clog.columns) == cw.LOG_COLS and len(clog) == 2 and clog.dir_deg.iloc[1] == 45 and np.isnan(clog.gust_mph.iloc[1])


def test_wind_hourly_parse():
    """Open-Meteo's hourly block: speed, gusts and direction at the kickoff hour; missing
    series give None; an old-style list of speeds still works."""
    from nflmodel.weather import at_hour
    block = {"wind_speed_10m": [float(h) for h in range(24)], "wind_gusts_10m": [2.0 * h for h in range(24)],
             "wind_direction_10m": [10 * h for h in range(24)]}
    assert at_hour(block, 13) == {"mph": 13.0, "gust": 26.0, "dir": 130.0, "rain": None, "snow": None}
    assert at_hour(block, 30)["mph"] == 23.0                                   # clamped to the day
    assert at_hour({"wind_speed_10m": block["wind_speed_10m"]}, 4) == {"mph": 4.0, "gust": None, "dir": None, "rain": None, "snow": None}
    assert at_hour(block["wind_speed_10m"], 4) == {"mph": 4.0, "gust": None, "dir": None}
    block["wind_gusts_10m"][5] = None
    assert at_hour(block, 5)["gust"] is None


def test_wind_forecast_fills_gust_and_direction(monkeypatch):
    from nflmodel import weather
    g = _ctx_games().assign(played=False, gameday=pd.Timestamp(pd.Timestamp.now(tz="UTC").date()), wind=np.nan)
    block = {"wind_speed_10m": [10.0] * 24, "wind_gusts_10m": [18.0] * 24, "wind_direction_10m": [90] * 24}
    monkeypatch.setattr(weather, "_fetch", lambda *a, **k: block)
    out = weather.fill_wind(g, verbose=False, log=False)
    assert out.loc[0, "wind"] == 10 and out.loc[0, "wind_gust"] == 18 and out.loc[0, "wind_dir"] == 90
    assert np.isnan(out.loc[2, "wind_gust"])                                   # neutral site: nothing fetched


def test_crosswind_math():
    import math
    from nflmodel import config as C, stadiums
    assert set(stadiums.FIELDS) == set(C.TEAM_NAMES)                           # every current home field
    assert all(0 <= b < 180 and c in ("measured", "approx") for b, c in stadiums.FIELDS.values())
    along, cross = stadiums.components(15, 0, 0)                                # north wind down a north-south field
    assert math.isclose(along, 15) and math.isclose(cross, 0, abs_tol=1e-9)
    along, cross = stadiums.components(15, 180, 0)                              # from the south: same thing
    assert math.isclose(along, 15) and math.isclose(cross, 0, abs_tol=1e-9)
    along, cross = stadiums.components(15, 90, 0)                               # from the east: pure crosswind
    assert math.isclose(along, 0, abs_tol=1e-9) and math.isclose(cross, 15)
    along, cross = stadiums.components(10, 45, 0)
    assert math.isclose(along, cross) and math.isclose(math.hypot(along, cross), 10)
    along, cross = stadiums.components(12, 100, 90)                             # 10 degrees off an east-west field
    assert math.isclose(along, 12 * math.cos(math.radians(10))) and cross > 0
    assert stadiums.crosswind("GB", 15, 0) == stadiums.components(15, 0, stadiums.FIELDS["GB"][0])
    assert all(math.isnan(v) for v in stadiums.crosswind("XXX", 15, 0))        # unknown field
    assert all(math.isnan(v) for v in stadiums.crosswind("GB", 15, None))      # unknown direction
    assert all(math.isnan(v) for v in stadiums.crosswind("GB", float("nan"), 90))
    # an old stadium is looked up by the games file's name, with its own location
    lat, lon, b, conf = stadiums.site("LA", "Los Angeles Memorial Coliseum")
    assert b == 90 and abs(lat - 34.01) < 0.1
    assert stadiums.site("LA")[:2] == (33.95, -118.34)                          # today's home (features_ext.SITES)
    assert stadiums.site("XXX") is None


def test_injury_features():
    from nflmodel.injuries import GROUPS, add_injury_features
    g = pd.DataFrame({"game_id": ["x", "y"], "home_team": ["PHI", "NYG"], "away_team": ["CAR", "DAL"]})
    z = add_injury_features(g, None)                       # no data: every feature is zero
    assert all((z[f"d_chg_{k}"] == 0).all() and (z[f"d_miss_{k}"] == 0).all() for k in GROUPS)
    inj = pd.DataFrame([{"season": 2026, "game_id": "x", "team": "PHI", **{f"miss_{k}": 0.0 for k in GROUPS}, **{f"mrec_{k}": 0.0 for k in GROUPS}},
                        {"season": 2026, "game_id": "x", "team": "CAR", **{f"miss_{k}": 0.0 for k in GROUPS}, **{f"mrec_{k}": 0.0 for k in GROUPS}}])
    inj.loc[0, "miss_ol"], inj.loc[0, "mrec_ol"] = 0.4, 0.1   # home line: 40% out now, 10% in recent games
    f = add_injury_features(g, inj)
    assert abs(f.loc[0, "d_miss_ol"] - 0.4) < 1e-9 and abs(f.loc[0, "d_chg_ol"] - 0.3) < 1e-9
    assert f.loc[1, "d_chg_ol"] == 0                      # a game with no injury rows gets zeros


def test_blank_roof_filled_from_home_stadium(tmp_path, monkeypatch):
    from nflmodel import config as C, data
    games = pd.DataFrame({
        "season": [2025, 2025, 2026, 2026], "week": [1, 2, 7, 7], "game_type": "REG",
        "game_id": ["a", "b", "c", "d"], "gameday": ["2025-09-07", "2025-09-14", "2026-10-25", "2026-10-25"],
        "home_team": ["ATL", "CHI", "ATL", "CHI"], "away_team": ["TB", "GB", "SF", "NE"],
        "location": "Home", "roof": ["closed", "outdoors", np.nan, np.nan], "result": [3.0, -7.0, np.nan, np.nan],
    })
    raw = tmp_path / "raw"; raw.mkdir()
    games.to_csv(raw / "games.csv", index=False)
    monkeypatch.setattr(C, "RAW", raw)
    monkeypatch.setattr(C, "FIRST_SEASON", 2025)
    g = data.load_games(refresh=False).set_index("game_id")
    assert g.loc["c", "indoor"] == 1 and g.loc["d", "indoor"] == 0


def test_player_asof_uses_only_earlier_games():
    from nflmodel.players import asof
    d = pd.DataFrame({"pid": ["a"] * 3 + ["b"], "t": [1, 2, 3, 1], "season": [2025] * 4, "x": [10.0, 20.0, np.nan, 5.0]})
    r = asof(d, "pid", ["x"], None, hl=1.0).set_index(["pid", "t"])
    assert r.loc[("a", 1), "x_sum"] == 0 and r.loc[("b", 1), "x_sum"] == 0      # nothing before the first game
    assert abs(r.loc[("a", 2), "x_sum"] - 10 * 0.5) < 1e-9                      # one game ago, half-life 1
    assert abs(r.loc[("a", 3), "x_sum"] - (20 * 0.5 + 10 * 0.25)) < 1e-9        # a game with no value adds nothing


def test_player_status_label():
    from nflmodel.players import status_label
    assert status_label("RES", "Out") == "Injured reserve"
    assert status_label("ACT", "Questionable") == "Questionable"
    assert status_label("INA", None) == "Inactive"
    assert status_label("INA", None, upcoming=True) is None          # last week's inactive list says nothing about this week
    assert status_label("ACT", np.nan) is None


def test_player_shares_and_starter():
    from nflmodel import players as PL
    base = dict(game_id="g", team="PHI", opp="DAL", season=2026, week=7, t=1, played=False, imp_pts=21.0, ptd_share=0.6,
                catch=0.65, ypt=8.0, ypc=4.2, ypa=7.0, comp=0.64, int_rate=0.02, def_ypt=1, def_catch=1, def_ypc=1, def_ypa=1, def_comp=1,
                rz_tgt_rate=0.1, rz_car_rate=0.1, gl_car_rate=0.03, car_share_raw=0.0, att_share_raw=0.0, tgt_share_raw=0.0,
                prev_qb="hurts")
    rows = [dict(base, player_id="hurts", group="QB", active=0, att_share_raw=0.85),
            dict(base, player_id="mckee", group="QB", active=1, att_share_raw=0.26),
            dict(base, player_id="third", group="QB", active=1, att_share_raw=0.10),
            dict(base, player_id="wr1", group="WR", active=1, tgt_share_raw=0.30),
            dict(base, player_id="wr2", group="WR", active=1, tgt_share_raw=0.20),
            dict(base, player_id="wr3", group="WR", active=0, tgt_share_raw=0.25)]
    p = pd.DataFrame(rows)
    for c in PL.VOL_FEATS:
        p[c] = 1.0
    const = type("M", (), {"predict": lambda self, X: np.full(len(X), 35.0)})()
    q = PL.raw_projection(p, const, const).set_index("player_id")
    assert q.loc["mckee", "att_share"] == 1 and q.loc["third", "att_share"] == 0 and q.loc["hurts", "att_share"] == 0
    assert q.loc["wr3", "tgt_share"] == 0                                   # out: no targets
    assert abs(q.loc["wr1", "tgt_share"] / q.loc["wr2", "tgt_share"] - 1.5) < 1e-9   # the rest keep their order
    assert q.loc["wr1", "tgt_share"] > 0.30                                 # and pick up the missing receiver's targets

    # starter choice: last game's starter keeps the job unless the clear regular is back
    def starter(qbs, prev):
        d = pd.DataFrame([dict(base, player_id=n, group="QB", active=1, att_share_raw=s, prev_qb=prev) for n, s in qbs])
        for c in PL.VOL_FEATS:
            d[c] = 1.0
        r = PL.raw_projection(d, const, const)
        return r.loc[r["att_share"] == 1, "player_id"].tolist()
    assert starter([("vet", 0.6), ("rookie", 0.4)], "rookie") == ["rookie"]      # benching sticks
    assert starter([("hurts", 0.85), ("mckee", 0.3)], "mckee") == ["hurts"]      # regular returns from injury
    assert starter([("a", 0.6), ("b", 0.3)], None) == ["a"]                      # no previous starter: largest share
    # a hand override names the starter outright
    d = pd.DataFrame([dict(base, player_id=n, group="QB", active=1, att_share_raw=s, prev_qb="backup", qb_force=f)
                      for n, s, f in [("backup", 0.9, 0), ("returning", 0.5, 1)]])
    for c in PL.VOL_FEATS:
        d[c] = 1.0
    r = PL.raw_projection(d, const, const)
    assert r.loc[r["att_share"] == 1, "player_id"].tolist() == ["returning"]


def test_rec_td_position_weight_is_off_and_moves_only_receiving_tds(monkeypatch):
    """Waiting row nfl-rec-td-position-weight (Dec 28, 2026): off, the share is targets x red zone rate;
    on, a back's share is weighted down and a receiver's up, the team's receiving TDs still add up, and
    no other raw projection moves."""
    from nflmodel import config as C, players as PL
    assert C.REC_TD_POS_WEIGHT is False
    base = dict(game_id="g", team="PHI", opp="DAL", season=2026, week=7, t=1, played=False, def_ypt=1, def_catch=1, imp_pts=24.0, ptd_share=0.6, catch=0.65, ypt=8.0, ypc=4.2, def_ypc=1.0,
                comp=0.64, def_comp=1.0, ypa=7.0, def_ypa=1.0, int_rate=0.02, rz_tgt_rate=0.1, rz_car_rate=0.1, gl_car_rate=0.03,
                car_share_raw=0.0, att_share_raw=0.0, tgt_share_raw=0.0, prev_qb="qb", active=1)
    p = pd.DataFrame([dict(base, player_id="qb", group="QB", att_share_raw=0.9),
                      dict(base, player_id="rb", group="RB", tgt_share_raw=0.2, car_share_raw=0.7),
                      dict(base, player_id="wr", group="WR", tgt_share_raw=0.5),
                      dict(base, player_id="te", group="TE", tgt_share_raw=0.3)])
    for c in PL.VOL_FEATS:
        p[c] = 1.0
    const = type("M", (), {"predict": lambda self, X: np.full(len(X), 35.0)})()
    off = PL.raw_projection(p, const, const).set_index("player_id")
    assert abs(off.loc["rb", "rec_td_p"] / off.loc["wr", "rec_td_p"] - 0.4) < 1e-9          # by targets alone
    monkeypatch.setattr(C, "REC_TD_POS_WEIGHT", True)
    on = PL.raw_projection(p, const, const).set_index("player_id")
    w = C.REC_TD_POS_WEIGHTS
    assert abs(on.loc["rb", "rec_td_p"] / on.loc["wr", "rec_td_p"] - 0.4 * w["RB"] / w["WR"]) < 1e-9
    assert on.loc["rb", "rec_td_p"] < off.loc["rb", "rec_td_p"] and on.loc["wr", "rec_td_p"] > off.loc["wr", "rec_td_p"]
    assert abs(on["rec_td_p"].sum() - off["rec_td_p"].sum()) < 1e-9                          # one team pool
    for c in PL.STATS:
        if c != "rec_td":
            assert np.allclose(on[c + "_p"], off[c + "_p"])


def test_rush_td_from_boosted_marks_down_only_and_keeps_the_team_total():
    """Waiting row nfl-rush-td-boosted-carries-down (Dec 29, 2026): off by default. The step lowers a back
    whose boosted carries are under his plain-chain carries, leaves a back marked up alone before the
    re-split, keeps the team's rushing touchdowns, and touches no other team or stat."""
    from nflmodel import config as C, players_ml as ML
    assert C.RUSH_TD_BOOSTED_DOWN is False
    proj = pd.DataFrame({"game_id": ["g"] * 4 + ["h"], "team": ["A", "A", "A", "B", "A"], "player_id": ["r1", "r2", "qb", "r3", "r4"],
                         "group": ["RB", "RB", "QB", "RB", "RB"], "rush_td_proj": [0.40, 0.20, 0.10, 0.30, 0.25], "rec_td_proj": [0.1] * 5})
    boosted = pd.DataFrame({"game_id": ["g", "g", "g", "g", "h"], "player_id": ["r1", "r2", "qb", "r3", "r4"],
                            "carries_proj_lin": [15.0, 8.0, 3.0, 12.0, 0.4], "carries_proj": [18.0, 4.0, 1.0, 12.0, 0.1]})
    out = ML.rush_td_from_boosted(proj, boosted).set_index("player_id")
    a = out[(out["game_id"] == "g") & (out["team"] == "A")]
    assert abs(a["rush_td_proj"].sum() - 0.70) < 1e-12                 # the team total is kept
    f = 0.70 / (0.40 + 0.20 * 0.5 + 0.10)                              # r2 halved (4 / 8), then one factor for the team
    assert abs(out.loc["r2", "rush_td_proj"] - 0.20 * 0.5 * f) < 1e-12
    assert abs(out.loc["r1", "rush_td_proj"] - 0.40 * f) < 1e-12       # marked up: only the re-split moves him
    assert abs(out.loc["qb", "rush_td_proj"] - 0.10 * f) < 1e-12       # a quarterback's own ratio is never used
    assert out.loc["r3", "rush_td_proj"] == 0.30 and out.loc["r4", "rush_td_proj"] == 0.25   # level ratio; under 0.5 plain carries
    assert (out["rec_td_proj"] == 0.1).all()


def test_archive_freezes_at_kickoff_and_grades(tmp_path):
    from nflmodel import archive as A
    games = pd.DataFrame([{"game_id": "2026_07_A_B", "gameday": pd.Timestamp("2026-10-25"), "gametime": "13:00",
                           "home_score": np.nan, "away_score": np.nan, "home_qb_id": None, "away_qb_id": None}])
    bets = [{"market": "Spread", "side": "home", "pick": "B -3", "odds": -110, "prob": 0.55, "stake": 0.01},
            {"market": "Spread", "side": "away", "pick": "A +3", "odds": -110, "prob": 0.45, "stake": 0.0},
            {"market": "Total", "side": "over", "pick": "Over 44.5", "odds": -110, "prob": 0.52, "stake": 0.0},
            {"market": "Moneyline", "side": "away", "pick": "A ML", "odds": 140, "prob": 0.4, "stake": 0.0}]
    def out(margin, gen):
        g = {"id": "2026_07_A_B", "week": 7, "away": "A", "home": "B", "market": {"spread": 3.0, "total": 44.5},
             "proj": {"margin": margin, "total": 45.0}, "bets": bets}
        return {"meta": {"season": 2026, "generated": gen}, "slate": {"games": [g]},
                "players": {"players": [{"id": "p1", "game": "2026_07_A_B", "team": "B"}], "teams": []}}
    before = pd.Timestamp("2026-10-25 16:00", tz="UTC")       # 12:00 ET, an hour before kickoff
    after = pd.Timestamp("2026-10-25 18:00", tz="UTC")
    assert A.snapshot(out(3.5, "first"), games, before, tmp_path) == 1
    assert A.snapshot(out(9.9, "late"), games, after, tmp_path) == 0      # kicked off: frozen
    d = json.loads((tmp_path / "2026_w07.json").read_text())
    assert d["games"]["2026_07_A_B"]["proj"]["margin"] == 3.5 and d["games"]["2026_07_A_B"]["frozen_at"] == "first"
    games.loc[0, ["home_score", "away_score"]] = [24, 20]                  # B by 4: covers -3, under 44.5
    pg = pd.DataFrame([{"game_id": "2026_07_A_B", "player_id": "p1", **{k: 1.0 for k in A.BOX}}])
    assert A.grade(games, pg, tmp_path) == 1
    d = json.loads((tmp_path / "2026_w07.json").read_text())
    res = {(b["market"], b["side"]): (b["result"], b["units"]) for b in d["results"]["2026_07_A_B"]["bets"]}
    assert res[("Spread", "home")] == ("W", round(100 / 110, 4)) and res[("Total", "over")][0] == "L" and res[("Moneyline", "away")] == ("L", -1.0)
    assert d["actuals"]["2026_07_A_B"]["p1"]["pass_yds"] == 1.0
    w = A.write_index(tmp_path)[0]
    assert w["spread"] == [1, 0, 0] and w["total"] == [0, 1, 0] and w["bet_wlp"] == [1, 0, 0]
    # graded without player names: only the projected player's line. A later run with the
    # names fills in the whole box score, naming the players who were not projected.
    assert "full" not in d
    pg = pd.DataFrame([{"game_id": "2026_07_A_B", "player_id": i, "posteam": "B", **{k: v for k in A.BOX}}
                       for i, v in (("p1", 1.0), ("p2", 3.0), ("p3", 0.0))])
    info = pd.DataFrame({"name": ["One", "Two", "Three"], "position": ["QB", "RB", np.nan]}, index=["p1", "p2", "p3"])
    assert A.grade(games, pg, tmp_path, info=info) == 0                    # nothing newly graded
    d = json.loads((tmp_path / "2026_w07.json").read_text())
    a = d["actuals"]["2026_07_A_B"]
    assert d["full"] == ["2026_07_A_B"] and set(a) == {"p1", "p2"}         # p3 had no touch
    assert "name" not in a["p1"] and a["p2"] == {**{k: 3.0 for k in A.BOX}, "name": "Two", "pos": "RB", "team": "B"}
    assert A.grade(games, pg, tmp_path, info=info) == 0 and json.loads((tmp_path / "2026_w07.json").read_text())["actuals"] == d["actuals"]


def test_overrides_starter_and_out(tmp_path):
    from nflmodel import overrides as OV
    p = tmp_path / "overrides.csv"
    p.write_text("game_id,team,kind,player_id,name,status,source\n"
                 "G2,SEA,starter,qb-new,New QB,,test\n"
                 "G1,SEA,starter,qb-x,Played QB,,test\n"
                 "G2,KC,out,wr-1,Some WR,,test\n")
    ov = OV.load(p)
    games = pd.DataFrame({"game_id": ["G1", "G2"], "home_team": ["SEA", "SEA"], "away_team": ["KC", "KC"],
                          "home_qb_id": ["qb-old", "qb-old"], "home_qb_name": ["Old", "Old"],
                          "away_qb_id": ["kc", "kc"], "away_qb_name": ["KC", "KC"], "played": [True, False]})
    g = OV.apply_starters(games, ov, verbose=False)
    assert list(g.home_qb_id) == ["qb-old", "qb-new"]          # a played game is never changed
    assert g.home_qb_name.iloc[1] == "New QB" and list(g.away_qb_id) == ["kc", "kc"]
    rows = pd.DataFrame({"game_id": ["G1", "G2", "G2"], "player_id": ["wr-1", "wr-1", "wr-2"],
                         "played": [True, False, False], "active": [1, 1, 1], "report": [np.nan] * 3})
    r = OV.apply_out(rows, ov)
    assert list(r.active) == [1, 0, 1] and r.report.iloc[1] == "Out"
    qrows = pd.DataFrame({"game_id": ["G1", "G2", "G2"], "player_id": ["qb-new", "qb-new", "qb-old"],
                          "played": [True, False, False], "active": [1, 0, 1], "report": [np.nan, "Out", np.nan],
                          "status": ["ACT", "RES", "ACT"]})
    q = OV.apply_starters_players(qrows, ov)
    assert list(q.qb_force) == [0, 1, 0] and list(q.active) == [1, 1, 1]      # the named starter is in, whatever the report said
    assert q.report.iloc[1] is None
    assert list(q.status) == ["ACT", "ACT", "ACT"]                            # not shown as on injured reserve
    from nflmodel.players import status_label
    assert status_label(q.status.iloc[1], q.report.iloc[1], upcoming=True) is None


def test_overrides_file_is_valid():
    from nflmodel import overrides as OV
    ov = OV.load()
    assert ov["player_id"].str.match(r"^00-\d{7}$").all()
    assert ov["game_id"].str.match(r"^\d{4}_\d{2}_[A-Z]{2,3}_[A-Z]{2,3}$").all()
    for r in ov.itertuples():
        assert r.team in r.game_id.split("_")[2:], f"{r.team} not in {r.game_id}"


def test_questionable_adjustment_uses_only_earlier_seasons():
    """The Questionable multiplier for a season comes from earlier seasons only: changing
    a later season's results leaves an earlier season's projections unchanged."""
    import numpy as np
    import pandas as pd
    from nflmodel import players_ml

    rng = np.random.default_rng(0)
    rows = []
    for s in (2014, 2015, 2016):
        for i in range(300):
            rows.append({"season": s, "group": "WR", "report_lvl": 1, "practice_lvl": i % 3, "played": True, "active": 1,
                         "rec_yds_proj": 50.0, "rec_yds": float(rng.poisson(35)), "receptions_proj": 4.0, "receptions": 3.0})
    p = pd.DataFrame(rows)
    a = players_ml.questionable(p, first=2015)
    p2 = p.copy()
    p2.loc[p2.season == 2016, "rec_yds"] = 200.0
    b = players_ml.questionable(p2, first=2015)
    early = p.season <= 2016
    assert np.allclose(a.loc[early, "rec_yds_proj"], b.loc[early, "rec_yds_proj"])   # 2016 is predicted from 2014-15
    assert (a.loc[p.season == 2014, "rec_yds_proj"] == 50.0).all()                    # before `first`: untouched
    assert (a.loc[p.season == 2015, "rec_yds_proj"] < 50.0).all()                     # under-used, so scaled down
    # not listed: untouched
    c = players_ml.questionable(p.assign(report_lvl=-1), first=2015)
    assert (c["rec_yds_proj"] == 50.0).all()


def test_game_role_signals_ignore_game_day_inactives():
    """'Out' for the game model comes from last week's roster and the Friday report only:
    a played game's game-day inactive list does not count; Out/Doubtful and the board's
    own outs for upcoming games do."""
    import pandas as pd
    from nflmodel import game_roles

    avail = pd.DataFrame({"season": 2025, "week": [1, 1, 1, 1, 2, 2, 2, 2], "player_id": ["a", "b", "c", "d"] * 2,
                          "status": ["ACT"] * 4 + ["INA", "ACT", "ACT", "ACT"]})
    table = pd.DataFrame({"season": 2025, "week": 2, "player_id": ["a", "b", "c", "d"], "team": "KC",
                          "played": [True, True, True, False], "active": [0, 1, 1, 0]})
    R = {"practice": pd.DataFrame({"season": [2025], "week": [2], "team": ["KC"], "player_id": ["b"], "report": [3]})}
    act = game_roles.friday_active(table, R, avail).tolist()
    assert act == [1, 0, 1, 0]      # a: inactive on game day only; b: listed Out; c: plays; d: board has him out


def test_spread_card_covers_every_model_feature():
    """Every margin and total feature has a row on the game page's breakdown card."""
    from nflmodel import matchup, model
    assert matchup.uncovered(model.MARGIN_FEATS, model.TOTAL_FEATS) == []


def _check_board(path):
    if not path.exists():
        return
    d = json.loads(path.read_text())
    for g in d["slate"]["games"]:
        bd = g["detail"]["breakdown"]
        mm, mt = g["model"]["margin"], g["model"]["total"]
        assert abs(sum(r["value"] for r in bd["margin"]) - bd["margin_sum"]) < 0.005, g["id"]
        assert abs(bd["margin_sum"] - mm) < 0.05, (g["id"], bd["margin_sum"], mm)
        assert abs(bd["total_sum"] - mt) < 0.05, (g["id"], bd["total_sum"], mt)
        # the adjusted number is the market moved part of the way toward the model
        # the college card shows the line rounded to a half point; the blend uses the raw consensus
        for proj, mkt, mod in ((g["proj"]["margin"], g["market"].get("consensus_spread", g["market"].get("spread")), mm),
                               (g["proj"]["total"], g["market"].get("consensus_total", g["market"].get("total")), mt)):
            if mkt is None:
                continue
            assert min(mkt, mod) - 0.01 <= proj <= max(mkt, mod) + 0.01, (g["id"], mkt, mod, proj)


def test_board_breakdown_adds_up_to_the_model():
    """Both boards: the card's model spread and total are the model's, and Adjusted lies
    between the market and the model on every game."""
    root = Path(__file__).resolve().parent.parent / "docs"
    _check_board(root / "data.json")
    _check_board(root / "cfb" / "data.json")


def test_shadow_log_freezes_at_kickoff(tmp_path, monkeypatch):
    """A game's shadow rows are replaced on every refresh until kickoff, never after."""
    from nflmodel import shadow as SH
    monkeypatch.setattr(SH, "DIR", tmp_path)
    path = tmp_path / "g.csv"
    first = pd.DataFrame({"game_id": ["A", "B"], "margin_shadow": [1.0, 2.0]})
    SH._merge_log(path, first, frozen=set())
    later = pd.DataFrame({"game_id": ["A", "B"], "margin_shadow": [9.0, 3.0]})
    SH._merge_log(path, later, frozen={"A"})          # A has kicked off
    got = pd.read_csv(path).set_index("game_id")["margin_shadow"].to_dict()
    assert got == {"A": 1.0, "B": 3.0}


def test_shadow_game_features_are_symmetric():
    from nflmodel import shadow as SH
    frame = pd.DataFrame({"game_id": ["G"], "home_team": ["KC"], "away_team": ["BUF"]})
    T = pd.DataFrame({"game_id": ["G", "G"], "team": ["KC", "BUF"]})
    for k in {c[6:] for c in SH.MARGIN + SH.TOTAL}:
        T["miss_" + k], T["mrec_" + k] = [0.03, 0.01], [0.01, 0.01]
    f = SH.game_features(frame, T)
    for c in SH.MARGIN:
        assert close(f[c].iloc[0], 0.02)               # home missing more: positive
    for c in SH.TOTAL:
        assert close(f[c].iloc[0], 0.02)


def test_shadow_test_stays_off_the_board():
    """The shadow inputs are not in the board's models (FEATURES.md, Shadow test)."""
    from nflmodel import model, players as PL, shadow as SH
    assert not set(SH.MARGIN) & set(model.MARGIN_FEATS) and not set(SH.TOTAL) & set(model.TOTAL_FEATS)
    for st, extra in SH.PLAYER.items():
        assert not set(extra) & set(PL.CAL_EXTRA[st])


# ---- edge tests, late October 2026 (FEATURES.md) -------------------------------------

def test_haircut_shrinks_the_stake_but_not_the_ev():
    """config.EDGE_HAIRCUT: the stake comes from the model probability shrunk toward the
    market's; EV and probabilities are the model's whatever the factor."""
    g = _one_game(proj_margin=6.0, proj_total=44.5)
    full = bets.price_games(g, DIST, "proj", haircut=1.0).set_index("pick")
    half = bets.price_games(g, DIST, "proj", haircut=0.5).set_index("pick")
    none = bets.price_games(g, DIST, "proj", haircut=0.0).set_index("pick")
    home = "HOM -3"
    assert full.loc[home, "stake"] > half.loc[home, "stake"] > 0 and none.loc[home, "stake"] == 0
    for c in ("model_prob", "market_prob", "ev", "edge"):
        assert close(full.loc[home, c], half.loc[home, c]) and close(full.loc[home, c], none.loc[home, c])
    # the shrunk probability is halfway between the model's and the market's
    p = bets.stake_prob(full.loc[home, "model_prob"] * (1 - full.loc[home, "p_push"]), full.loc[home, "p_push"], full.loc[home, "market_prob"], 0.5)
    assert close(p / (1 - full.loc[home, "p_push"]), (full.loc[home, "model_prob"] + full.loc[home, "market_prob"]) / 2)
    # the same at each book's line
    quotes = {"g": {"draftkings": {"spread_line": 3.0, "home_spread_odds": -110, "away_spread_odds": -110}}}
    s1 = bets.shop(g, DIST, quotes, ["draftkings"], "proj", haircut=1.0)[("g", "Spread", "home")][0]
    s2 = bets.shop(g, DIST, quotes, ["draftkings"], "proj", haircut=0.5)[("g", "Spread", "home")][0]
    assert s1["stake"] > s2["stake"] > 0 and s1["ev"] == s2["ev"] and s1["prob"] == s2["prob"]


def test_edge_haircut_is_the_slope_of_profit_on_claimed_ev():
    from nflmodel import backtest
    rng = np.random.default_rng(1)
    n = 4000
    ev = rng.uniform(0.0, 0.1, n)
    # profit = 0.4 x EV + noise: four tenths of the claimed edge is real
    g = pd.DataFrame({"source": "proj", "market": np.where(np.arange(n) % 2 == 0, "Spread", "Total"), "season": 2018 + np.arange(n) % 8,
                      "ev": ev, "profit": 0.4 * ev + rng.normal(0, 0.02, n)})
    h = backtest.edge_haircut(g, 2026)
    assert abs(h["slope"] - 0.4) < 0.03 and h["factor"] == h["slope"] and h["seasons"] == "2018-2025"
    assert len(h["by_season"]) == 8 and all(abs(r["slope"] - 0.4) < 0.1 for r in h["by_season"])
    g["profit"] = -g["ev"]                                   # nothing real: clipped to 0
    assert backtest.edge_haircut(g, 2026)["factor"] == 0.0
    g["profit"] = 3 * g["ev"]                                # more than claimed: clipped to 1
    assert backtest.edge_haircut(g, 2026)["factor"] == 1.0
    assert backtest.edge_haircut(g.head(10), 2026)["factor"] == 1.0   # too few bets: no haircut


def test_game_stake_cap_scales_every_side_together():
    from nflmodel import config as C, slate
    bets_ = [{"market": "Spread", "side": "home", "ev": 0.05, "stake": 0.03, "books": [{"book": "fanduel", "stake": 0.03, "ev": 0.06}], "best": "fanduel", "best_ev": 0.06},
             {"market": "Total", "side": "under", "ev": 0.04, "stake": 0.03, "books": [{"book": "draftkings", "stake": 0.02, "ev": 0.03}], "best": "draftkings", "best_ev": 0.03},
             {"market": "Moneyline", "side": "home", "ev": 0.02, "stake": 0.02}]
    r = slate.cap_game(bets_, cap=0.05)
    assert close(r["game_stake"], 0.08) and close(r["stake_scale"], 0.625)
    assert close(bets_[0]["stake"], 0.01875) and close(bets_[0]["books"][0]["stake"], 0.01875)
    assert close(bets_[1]["stake"], 0.01875) and close(bets_[1]["books"][0]["stake"], 0.0125) and close(bets_[2]["stake"], 0.0125)
    assert close(sum(slate.shown_stake(b) for b in bets_), 0.05, tol=2e-4)   # rounded to 4 places
    small = [{"market": "Spread", "side": "home", "ev": 0.05, "stake": 0.02}]
    assert slate.cap_game(small, cap=C.MAX_GAME_STAKE) == {"game_stake": 0.02, "stake_scale": 1.0} and small[0]["stake"] == 0.02


def test_pass_catchers_shadow_is_logged_apart_and_off_the_board(tmp_path, monkeypatch):
    from nflmodel import model, shadow as SH
    assert SH.MARGIN_PC == ["d_miss_pc"] and not set(SH.MARGIN_PC) & set(model.MARGIN_FEATS)
    assert SH.MARGIN == ["d_chg_pr_pfr_bk_all", "d_chg_cov_db_bk_all"]      # the first shadow version is unchanged
    assert SH.PC_LOG != SH.GAMES_LOG
    monkeypatch.setattr(SH, "DIR", tmp_path)
    path = tmp_path / "passcatchers_games.csv"
    SH._merge_log(path, pd.DataFrame({"game_id": ["A", "B"], "margin_shadow": [1.0, 2.0]}), frozen=set())
    SH._merge_log(path, pd.DataFrame({"game_id": ["A", "B"], "margin_shadow": [9.0, 3.0]}), frozen={"A"})
    assert pd.read_csv(path).set_index("game_id")["margin_shadow"].to_dict() == {"A": 1.0, "B": 3.0}


def test_turnover_free_counts_leave_out_turnover_plays():
    """The spread model's pass and rush ratings leave out interceptions and lost fumbles (Nov 2026):
    the per-game counts match the base ratings' filters, minus the turnover plays."""
    from nflmodel import extra, model
    from nflmodel.features_ext import PRODUCTION_METRICS
    p = pd.DataFrame({
        "game_id": ["g"] * 6, "posteam": ["A", "A", "A", "A", "B", "B"],
        "pass": [1, 1, 0, 1, 1, 0], "rush": [0, 0, 1, 0, 0, 1],
        "epa": [1.0, -6.0, 0.5, 9.0, 2.0, np.nan],          # -6 is an interception; 9 clips to 4.5
        "wp": [0.5, 0.5, 0.5, 0.5, 0.99, 0.5],              # B's pass is garbage time
        "two_point_attempt": [0, 0, 0, 0, 0, 0],
        "interception": [0, 1, 0, 0, 0, 0], "fumble_lost": [0, 0, 1, 0, 0, 0],
    })
    t = extra.turnover_free(p).set_index("team")
    assert t.loc["A", "pnt_n"] == 2 and abs(t.loc["A", "pnt_epa"] - 5.5) < 1e-9   # 1.0 + 4.5, the pick left out
    assert t.loc["A", "rnt_n"] == 0 and t.loc["A", "rnt_epa"] == 0                # the only carry lost a fumble
    assert "B" not in t.index                                                      # garbage time and no EPA: nothing counted
    assert {"pnt", "rnt"} <= set(PRODUCTION_METRICS) and {"d_pnt", "d_rnt"} <= set(model.MARGIN_FEATS)
    assert not {"d_pass", "d_rush"} & set(model.MARGIN_FEATS)
    # every cached season carries the columns the board needs (load_extra re-reduces a season without them)
    from nflmodel import config as C
    for path in sorted(C.CACHE.glob("team_extra_*.csv")):
        assert {"pnt_n", "pnt_epa", "rnt_n", "rnt_epa"} <= set(pd.read_csv(path, nrows=0).columns), path.name


def test_tendency_uses_only_earlier_games_and_shrinks():
    """players.tendency (Nov 2026): a weighted average of the key team's earlier games, last season
    at half weight, older seasons dropped, shrunk toward 0 by TEND_SHRINK games; an upcoming game
    (NaN value) adds nothing and gets the rating as of then."""
    from nflmodel import players as PL
    t = pd.DataFrame({
        "game_id": ["a", "b", "c", "d", "e"], "season": [2024, 2024, 2025, 2025, 2025], "t": [1, 2, 30, 31, 32],
        "team": ["X", "X", "X", "X", "X"], "opp": ["Y"] * 5, "x": [1.0, 1.0, 1.0, np.nan, 1.0],
    })
    r = PL.tendency(t, "team", "x", "r")["r"].to_numpy()
    assert r[0] == 0.0                                          # nothing earlier
    w = 1.0
    assert abs(r[1] - w / (w + PL.TEND_SHRINK)) < 1e-12         # one earlier game, shrunk
    w2 = PL.TEND_LAST * (1 + 0.5 ** (1 / PL.TEAM_HL))           # last season's two games, half weight, decayed by valued games
    assert abs(r[2] - w2 / (w2 + PL.TEND_SHRINK)) < 1e-12
    assert r[3] == r[4]                                         # the game with no value changes nothing for the next one
    assert 0 < r[3] < 1


def test_out_overrides_reach_the_offensive_line_input(tmp_path, monkeypatch):
    """An `out` row in data/overrides.csv counts a core offensive lineman as unavailable in a game
    his team has not played (confirmed late news reaches d_chg_ol); played games, and the other
    position groups (the shadow test's inputs), are never changed by it."""
    from nflmodel import config as C, injuries as I, overrides as OV
    monkeypatch.setattr(C, "RAW", tmp_path)
    monkeypatch.setattr(C, "CACHE", tmp_path)
    monkeypatch.setattr(I, "FIRST", 2026)
    monkeypatch.setattr(I, "current_season", lambda: 2026)
    ol = [f"Line Man {x}" for x in "ABCDE"]

    def raw():
        snaps = [{"game_type": "REG", "team": "AAA", "player": n, "position": "G", "week": w, "offense_pct": 1.0, "defense_pct": 0.0}
                 for n in ol for w in (1, 2)]
        snaps += [{"game_type": "REG", "team": "AAA", "player": "Wide Out", "position": "WR", "week": w, "offense_pct": 0.9, "defense_pct": 0.0} for w in (1, 2)]
        pd.DataFrame(snaps).to_parquet(tmp_path / "snap_counts_2026.parquet")
        pd.DataFrame([{"team": "ZZZ", "week": 1, "full_name": "Nobody", "report_status": "Out"}]).to_parquet(tmp_path / "injuries_2026.parquet")
        pd.DataFrame([{"team": "AAA", "week": w, "full_name": n, "status": "ACT", "game_type": "REG", "gsis_id": f"00-000000{i}"}
                      for i, n in enumerate(ol + ["Wide Out"]) for w in (1, 2)]).to_parquet(tmp_path / "roster_weekly_2026.parquet")

    sched = pd.DataFrame({"season": 2026, "game_type": "REG", "game_id": ["G1", "G2", "G3"], "week": [1, 2, 3],
                          "home_team": "AAA", "away_team": ["BBB", "CCC", "DDD"]})
    p = tmp_path / "overrides.csv"
    p.write_text("game_id,team,kind,player_id,name,status,source\n"
                 "G3,AAA,out,00-0000000,Line Man A,Inactive,test\n"
                 "G2,AAA,out,00-0000001,Line Man B,Out,test\n"          # a played game: ignored
                 "G3,AAA,out,00-0000005,Wide Out,Out,test\n"            # not a lineman: this input ignores it
                 "G3,AAA,starter,00-0000002,Line Man C,,test\n")        # not an out row
    ov = OV.load(p)
    assert I.override_keys(ov) == {("AAA", "G3"): {"linemana", "wideout"}, ("AAA", "G2"): {"linemanb"}}

    raw()
    base = I._season(2026, sched).set_index(["team", "game_id"])
    raw()
    core = []
    got = I._season(2026, sched, extra_out=I.override_keys(ov), core_log=core).set_index(["team", "game_id"])
    assert base.loc[("AAA", "G3"), "miss_ol"] == 0 and abs(got.loc[("AAA", "G3"), "miss_ol"] - 0.2) < 1e-9
    assert got.loc[("AAA", "G2"), "miss_ol"] == 0                           # played: untouched
    other = [c for c in got.columns if c.startswith(("miss_", "mrec_")) and c != "miss_ol"]
    assert (got[other] == base[other]).all().all()                          # only the offensive line moves
    assert [(r["name"], r["player_id"], r["out"], r["reason"]) for r in core if r["out"]] == [("Line Man A", "00-0000000", 1, "override")]
    assert len(core) == 5 and {r["game_id"] for r in core} == {"G3"} and abs(sum(r["share"] for r in core) - 1) < 1e-3

    raw()
    inj = I.load_injuries(sched, refresh_current=True, verbose=False, overrides=ov)
    assert abs(inj.set_index(["team", "game_id"]).loc[("AAA", "G3"), "miss_ol"] - 0.2) < 1e-9
    saved = pd.read_csv(tmp_path / "ol_core_2026.csv")
    assert list(saved.columns) == I.CORE_COLS and saved["out"].sum() == 1 and len(saved) == 5


def test_offensive_line_names_are_matched_across_files(tmp_path, monkeypatch):
    """A lineman the snap counts, roster and injury report spell differently is still found
    (injuries.alias_map): before, he counted as off the roster, so unavailable, every week."""
    from nflmodel import config as C, injuries as I
    src = pd.DataFrame({"team": "AAA", "name": ["Paris Johnson", "Delmar Glaze", "Sam Smith", "Pat Jones", "Exact Name"]})
    dst = pd.DataFrame({"team": ["AAA"] * 6 + ["BBB"],
                        "name": ["Paris Johnson Jr.", "DJ Glaze", "Sean Smith", "Steve Smith", "Exact Name", "Other Guy", "Pat Jones"]})
    assert I.alias_map(src, dst) == {("AAA", "parisjohnson"): "parisjohnsonjr",      # suffix dropped
                                     ("AAA", "delmarglaze"): "djglaze"}              # initial + last name, unique
    # two S. Smiths: no guess; Pat Jones is on another team: no match; an exact match needs no alias

    monkeypatch.setattr(C, "RAW", tmp_path)
    ol = ["Line Man A", "Line Man B", "Line Man C", "Line Man D", "Paris Johnson"]
    snaps = [{"game_type": "REG", "team": "AAA", "player": n, "position": "T", "week": w, "offense_pct": 1.0, "defense_pct": 0.0}
             for n in ol for w in (1, 2)]
    snaps += [{"game_type": "REG", "team": "AAA", "player": "Corner Back", "position": "CB", "week": w, "offense_pct": 0.0, "defense_pct": 1.0} for w in (1, 2)]
    pd.DataFrame(snaps).to_parquet(tmp_path / "snap_counts_2026.parquet")
    pd.DataFrame([{"team": "ZZZ", "week": 1, "full_name": "Nobody", "report_status": "Out"}]).to_parquet(tmp_path / "injuries_2026.parquet")
    names = ol[:4] + ["Paris Johnson Jr.", "Corner Back Jr."]
    pd.DataFrame([{"team": "AAA", "week": w, "full_name": n, "status": "ACT", "game_type": "REG", "gsis_id": f"00-000000{i}"}
                  for i, n in enumerate(names) for w in (1, 2)]).to_parquet(tmp_path / "roster_weekly_2026.parquet")
    sched = pd.DataFrame({"season": 2026, "game_type": "REG", "game_id": ["G1", "G2", "G3"], "week": [1, 2, 3],
                          "home_team": "AAA", "away_team": ["BBB", "CCC", "DDD"]})
    core = []
    got = I._season(2026, sched, core_log=core).set_index(["team", "game_id"])
    assert got.loc[("AAA", "G2"), "miss_ol"] == 0 and got.loc[("AAA", "G3"), "miss_ol"] == 0     # the Jr. is on the roster
    assert {r["name"]: r["player_id"] for r in core}["Paris Johnson"] == "00-0000004" and not any(r["out"] for r in core)
    assert got.loc[("AAA", "G2"), "miss_db"] == 1        # other groups keep the exact match (untested there)


def test_college_stack_survives_the_pinnacle_anchor():
    """Dec 3, 2026: slate.with_market re-anchors a game to Pinnacle's line. A college game with the
    market-residual (stacked) margin keeps it at the new line; others keep the blend weight."""
    import pandas as pd
    from nflmodel import slate
    up = pd.DataFrame({"game_id": ["s", "b"], "spread_line": [2.5, 3.0], "total_line": [61.5, 50.0],
                       "model_margin": [-2.49, 6.0], "model_total": [59.0, 52.0], "w_margin": [0.303, 0.303],
                       "w_total": [0.05, 0.05], "stack_base": [-1.0, float("nan")], "stack_c_line": [-0.2, float("nan")]})
    q = {"s": {"pinnacle": {"spread_line": 3.0, "home_spread_odds": -110, "away_spread_odds": -110,
                            "total_line": 61.5, "over_odds": -110, "under_odds": -110}}}
    out = slate.with_market(up, q).set_index("game_id")
    assert abs(out.loc["s", "proj_margin"] - (3.0 - 1.0 - 0.2 * 3.0)) < 1e-9          # stacked, at Pinnacle's 3.0
    assert abs(out.loc["b", "proj_margin"] - (3.0 + 0.303 * 3.0)) < 1e-9              # no stack: the blend
    assert abs(out.loc["s", "proj_total"] - (61.5 + 0.05 * (59.0 - 61.5))) < 1e-9      # totals unchanged
