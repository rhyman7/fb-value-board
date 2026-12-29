"""College red zone usage per player per game, from the play-by-play the college board build already
uses (Dec 29, 2026). The college twin of scripts/red_zone_usage.py.

    python scripts/cfb_red_zone_usage.py              # this season again, plus any earlier season with no file
    python scripts/cfb_red_zone_usage.py --all        # every season from 2014 again
    python scripts/cfb_red_zone_usage.py --check      # also compare with data/cfb/cache/player_games_<season>.csv

Data only. Nothing here is read by the projections, the game model, a board or any page. The college
touchdown chain (cfbmodel/players.py) shares touchdowns out by catches and carries and uses no red
zone count; using these columns in a projection is a model change under the keep rule. Plan and the
coverage check: Project doc claude/plan-red-zone-usage-2026-12-28.md ("College: is the data there?").

Writes, under data/cfb/red_zone/:

  <season>.csv         one row per player per game with at least one carry or target (regular season
                       and postseason, bowls included: this is not a record or a test). Plays are
                       counted the way cfbmodel/players_data.py counts them (plays wiped out by a
                       penalty and kneel-downs out, sacks out of targets and of carries), with one
                       difference: two-point tries are left out here, as in the NFL files. A zone is
                       where the ball was snapped (start.yardsToEndzone).
      car_20 car_10 car_5      carries snapped at or inside the 20, the 10 and the 5
      tgt_20 tgt_10            targets snapped at or inside the 20 and the 10
      rec_20 rec_10            catches on those targets
      ez_tgt                   end zone targets: a target thrown at least as far as the goal line
                               (air_yards >= start.yardsToEndzone), from anywhere on the field
      rush_td_20 _10 _5        his rushing touchdowns on those carries
      rec_td_20 _10            his receiving touchdowns on those targets
      ez_rec_td                his receiving touchdowns on end zone targets
      team_<count>             the team's total of each count in that game
      <count>_sh               his share of the team's total (blank when the team had none)
      team_inc_named           share of the team's incompletions in that game that name a receiver
      team_air_named           share of the team's passes in that game that have air yards
  rollup_<season>.csv  this season only: one row per player, his latest team. For the season to date
                       (no suffix) and his last 3 games played (_l3): games, each count summed, and
                       his share of the team's total over the games he played.

HOW FAR TO TRUST IT (checked Dec 29, 2026, all seasons):
  carries, catches and touchdowns by zone   every season from 2014 (yard line on every play, runner
                                            named on 99% or more of runs, receiver on every catch)
  targets (targets, tgt_20, tgt_10)         2025 on. An incompletion names its receiver 87-89% of the
                                            time in 2025-26, 71-73% in 2014-20, and 54%, 47%, 41% and
                                            19% in 2021-24: do not use 2021-24 targets. team_inc_named
                                            says how complete each team-game is.
  end zone targets (ez_tgt)                 from Week 9 of 2025. Air yards are empty before that;
                                            ez_tgt is blank in a team-game with air yards on under half
                                            its passes (team_air_named).
A college box score counts sacks as quarterback runs; these carries do not, so a quarterback's carries
here are below his box score. Players are keyed by ESPN athlete id, as in the college cache.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfbmodel import config as C                              # noqa: E402
from cfbmodel.data import _retry, current_season              # noqa: E402
from cfbmodel.players_data import FIRST                       # noqa: E402

OUT = C.DATA / "red_zone"
COLS = ["game_id", "season", "week", "season_type", "pos_team_id", "def_pos_team_id", "pass_attempt", "rush", "pass",
        "kneel_down", "penalty_no_play", "sack", "completion", "two_point_attempt", "touchdown", "td_player_id",
        "receiver_player_id", "rusher_player_id", "air_yards", "start.yardsToEndzone", "pos_team", "wallclock"]
KEY = ["game_id", "team_id"]
META = ["season", "week", "season_type"]
COUNTS = ["car_20", "car_10", "car_5", "tgt_20", "tgt_10", "ez_tgt"]
EXTRA = ["receptions", "rec_20", "rec_10"]
TDS = ["rush_td_20", "rush_td_10", "rush_td_5", "rec_td_20", "rec_td_10", "ez_rec_td"]
BASE = ["carries", "targets"]
ALL = BASE + COUNTS + EXTRA + TDS
AIR_MIN = 0.5           # a team-game with air yards on under this share of its passes gets a blank ez_tgt


def reduce(p: pd.DataFrame, two_point: bool = False) -> pd.DataFrame:
    """Play-by-play rows (COLS) to one row per player per game. The play filters of
    cfbmodel/players_data.py, plus two-point tries left out. two_point=True keeps them, which
    reproduces that module's targets, rz_targets, rz_carries and gl_carries exactly (--check)."""
    p = p.copy()
    flag = lambda c: p[c].fillna(False).astype(bool) if c in p else pd.Series(False, index=p.index)
    ok = ~flag("penalty_no_play") & ~flag("kneel_down") & p["pos_team_id"].notna()
    if not two_point:
        ok &= ~flag("two_point_attempt")
    for c in ("receiver_player_id", "rusher_player_id", "td_player_id", "pos_team_id", "def_pos_team_id"):
        p[c] = pd.to_numeric(p.get(c), errors="coerce")
    p = p.rename(columns={"pos_team_id": "team_id", "def_pos_team_id": "opp_id"})
    yte = pd.to_numeric(p.get("start.yardsToEndzone"), errors="coerce")
    air = pd.to_numeric(p.get("air_yards"), errors="coerce")
    for n in (20, 10, 5):
        p[f"in{n}"] = (yte <= n).astype(int)
    td, caught = flag("touchdown"), flag("completion")

    ru = p[ok & flag("rush") & ~flag("pass") & p["rusher_player_id"].notna()].copy()
    rtd = (td[ru.index] & (ru["td_player_id"] == ru["rusher_player_id"])).astype(int)
    ru["carries"] = 1
    for n in (20, 10, 5):
        ru[f"car_{n}"] = ru[f"in{n}"]
        ru[f"rush_td_{n}"] = ru[f"in{n}"] * rtd
    rush_cols = ["carries", "car_20", "car_10", "car_5", "rush_td_20", "rush_td_10", "rush_td_5"]
    rushing = ru.groupby(KEY + ["rusher_player_id"])[rush_cols].sum().reset_index().rename(columns={"rusher_player_id": "player_id"})

    pa = p[ok & flag("pass_attempt") & ~flag("sack")].copy()
    pa["has_air"] = air[pa.index].notna()
    pa["inc"] = ~caught[pa.index]
    pa["inc_named"] = pa["inc"] & pa["receiver_player_id"].notna()
    cov = pa.groupby(["game_id", "team_id"]).agg(passes=("inc", "size"), incs=("inc", "sum"), named=("inc_named", "sum"),
                                                 aired=("has_air", "sum")).reset_index()
    cov["team_inc_named"] = (cov["named"] / cov["incs"].where(cov["incs"] > 0)).round(3)
    cov["team_air_named"] = (cov["aired"] / cov["passes"].where(cov["passes"] > 0)).round(3)

    tg = pa[pa["receiver_player_id"].notna()].copy()
    ctd = (td[tg.index] & (tg["td_player_id"] == tg["receiver_player_id"])).astype(int)
    tg["targets"] = 1
    tg["receptions"] = caught[tg.index].astype(int)
    for n in (20, 10):
        tg[f"tgt_{n}"] = tg[f"in{n}"]
        tg[f"rec_{n}"] = tg[f"in{n}"] * tg["receptions"]
        tg[f"rec_td_{n}"] = tg[f"in{n}"] * ctd
    a, y = air[tg.index], yte[tg.index]
    tg["ez_tgt"] = (a.notna() & y.notna() & (a >= y)).astype(int)
    tg["ez_rec_td"] = tg["ez_tgt"] * ctd
    rec_cols = ["targets", "receptions", "tgt_20", "tgt_10", "rec_20", "rec_10", "ez_tgt", "rec_td_20", "rec_td_10", "ez_rec_td"]
    receiving = tg.groupby(KEY + ["receiver_player_id"])[rec_cols].sum().reset_index().rename(columns={"receiver_player_id": "player_id"})

    out = rushing.merge(receiving, on=KEY + ["player_id"], how="outer")
    out[ALL] = out[ALL].fillna(0).astype(int)
    # season, week and opponent come from the game, not from each play: a play with one of them
    # missing would otherwise drop out of the count
    meta = p.groupby("game_id")[[c for c in META if c in p]].first().reset_index()
    sides = p[p["team_id"].notna()].groupby("game_id")["team_id"].unique()
    opp = pd.DataFrame([(g, t, next((o for o in ts if o != t), np.nan)) for g, ts in sides.items() for t in ts],
                       columns=["game_id", "team_id", "opp_id"])
    out = out.merge(meta, on="game_id", how="left").merge(opp, on=["game_id", "team_id"], how="left")
    for c in META:
        if c not in out:
            out[c] = np.nan
    for c in ("player_id", "team_id"):
        out[c] = out[c].astype(np.int64)
    out["opp_id"] = out["opp_id"].astype("Int64")
    out = out[out["player_id"] > 0]
    # fallbacks for a game the college cache doesn't hold: the file's own team name and play clock date
    tname = p[p["team_id"].notna()].groupby("team_id")["pos_team"].first() if "pos_team" in p else pd.Series(dtype=object)
    gdate = p.groupby("game_id")["wallclock"].first().astype(str).str[:10] if "wallclock" in p else pd.Series(dtype=object)
    out["team_pbp"], out["opp_pbp"] = out["team_id"].map(tname), out["opp_id"].map(tname)
    out["date_pbp"] = out["game_id"].map(gdate).where(lambda d: d.astype(str).str.match(r"\d{4}-\d{2}-\d{2}"))
    out = out[["game_id"] + META + ["team_id", "opp_id", "player_id", "team_pbp", "opp_pbp", "date_pbp"] + ALL]
    out = out.merge(cov[["game_id", "team_id", "team_inc_named", "team_air_named"]], on=["game_id", "team_id"], how="left")
    no_air = ~(out["team_air_named"] >= AIR_MIN)
    for c in ("ez_tgt", "ez_rec_td"):                 # no air yards in this team-game: unknown, not zero
        out[c] = out[c].astype("Int64").mask(no_air)
    team = out.groupby(["game_id", "team_id"])[COUNTS].sum(min_count=1).add_prefix("team_").reset_index()
    out = out.merge(team, on=["game_id", "team_id"], how="left")
    for c in COUNTS:
        t = out[f"team_{c}"].astype(float)
        out[f"{c}_sh"] = (out[c].astype(float) / t.where(t > 0)).round(4)
        out[f"team_{c}"] = out[f"team_{c}"].astype("Int64")
    out["_post"] = (out["season_type"].astype(str).str.lower() != "regular").astype(int)
    return out.sort_values(["_post", "week", "game_id", "team_id", "player_id"]).drop(columns="_post").reset_index(drop=True)


def with_names(out: pd.DataFrame, season: int) -> pd.DataFrame:
    """Team, opponent, kickoff date, name and position from the committed college cache (blank
    when it has no row)."""
    gp = C.CACHE / f"games_{season}.csv"
    names, dates = {}, {}
    if gp.exists():
        g = pd.read_csv(gp)
        names = {**dict(zip(g["home_id"], g["home_team"])), **dict(zip(g["away_id"], g["away_team"]))}
        dates = dict(zip(g["game_id"], g["kickoff"].astype(str).str[:10]))
    out["team"] = out["team_id"].map(names).fillna(out["team_pbp"])
    out["opp"] = out["opp_id"].map(names).fillna(out["opp_pbp"])
    out["date"] = out["game_id"].map(dates).fillna(out["date_pbp"])
    out = out.drop(columns=["team_pbp", "opp_pbp", "date_pbp"])
    ip = C.CACHE / f"player_info_{season}.csv"
    if ip.exists():
        info = pd.read_csv(ip)[["player_id", "name", "position"]].drop_duplicates("player_id")
        out = out.merge(info, on="player_id", how="left")
    else:
        out["name"], out["position"] = "", ""
    lead = ["game_id", "season", "week", "season_type", "date", "team_id", "team", "opp_id", "opp", "player_id", "name", "position"]
    return out[lead + [c for c in out.columns if c not in lead]]


def rollup(pg: pd.DataFrame) -> pd.DataFrame:
    """One row per player: season to date and last 3 games played, counts summed and shares of the
    team's totals over those same games. Rows must already be in playing order (reduce's order)."""
    pg = pg.reset_index(drop=True)
    team_cols = [f"team_{c}" for c in COUNTS]

    def agg(frame: pd.DataFrame, suffix: str) -> pd.DataFrame:
        g = frame.groupby("player_id")
        a = g[ALL + team_cols].sum(min_count=1)
        a.insert(0, "games", g["game_id"].nunique())
        for c in COUNTS:
            t = a[f"team_{c}"].astype(float)
            a[f"{c}_sh"] = (a[c].astype(float) / t.where(t > 0)).round(4)
        return a.drop(columns=team_cols).add_suffix(suffix)

    last = pg.groupby("player_id").tail(1).set_index("player_id")[["season", "team_id", "team", "name", "position", "date"]] \
             .rename(columns={"date": "last_game"})
    out = last.join(agg(pg, "")).join(agg(pg.groupby("player_id").tail(3), "_l3"))
    return out.reset_index().sort_values(["team", "car_5", "tgt_20", "rec_20"], ascending=[True, False, False, False])


def _pbp(season: int) -> pd.DataFrame:
    import io
    import urllib.request

    import pyarrow.parquet as pq

    def go():
        req = urllib.request.Request(f"{C.BASE}/{C.FILES['pbp'].format(s=season)}", headers={"User-Agent": "cfb-model"})
        with urllib.request.urlopen(req, timeout=600) as r:
            buf = io.BytesIO(r.read())
        have = set(pq.ParquetFile(buf).schema.names)          # raises if the download was cut off
        buf.seek(0)
        return pd.read_parquet(buf, columns=[c for c in COLS if c in have])
    return _retry(go)


def build(season: int) -> pd.DataFrame:
    return with_names(reduce(_pbp(season)), season)


def check(out: pd.DataFrame, season: int, raw: pd.DataFrame | None = None) -> list[str]:
    """Problems found (empty when clean): shares that don't add to 1, a zone that doesn't nest, and,
    given the season's play-by-play (pass it for this season only), any difference from the
    college cache's own counts (cache_diff)."""
    bad = []
    for c in COUNTS:
        have = out[out[f"team_{c}"].fillna(0) > 0]
        s = have.groupby(["game_id", "team_id"])[f"{c}_sh"].sum()
        if len(s) and (s - 1).abs().max() > 0.002:
            bad.append(f"{season}: {c} shares don't add to 1 in {(s - 1).abs().gt(0.002).sum()} team-games")
    for a, b in (("car_5", "car_10"), ("car_10", "car_20"), ("car_20", "carries"), ("tgt_10", "tgt_20"),
                 ("tgt_20", "targets"), ("rec_10", "rec_20"), ("rec_20", "tgt_20"), ("receptions", "targets")):
        if (out[a] > out[b]).any():
            bad.append(f"{season}: {a} above {b} on {(out[a] > out[b]).sum()} rows")
    if (out["ez_tgt"].fillna(0) > out["targets"]).any():
        bad.append(f"{season}: ez_tgt above targets")
    if raw is not None:
        bad += [f"{season}: {col} differs from the cache's {theirs} on {n} of {rows} rows"
                for col, theirs, n, rows in cache_diff(raw, season)]
    return bad


def cache_diff(raw: pd.DataFrame, season: int) -> list[tuple]:
    """(column, cache column, rows that differ, rows compared) against the college cache's own
    play-by-play counts, with two-point tries counted the way the cache counts them. Empty when
    they agree. The cache builds an earlier season once, and the source file is revised now and
    then, so a few dozen rows of an earlier season can differ; this season's is rebuilt every build."""
    pp = C.CACHE / f"player_games_{season}.csv"
    if not pp.exists():
        return []
    mine = reduce(raw, two_point=True)
    ref = pd.read_csv(pp)
    ref = ref[(ref[["targets", "rz_targets", "rz_carries", "gl_carries"]].sum(axis=1) > 0) & (ref["player_id"] > 0)]
    ref = ref[ref["game_id"].isin(mine["game_id"].unique())]
    m = ref.merge(mine, on=["game_id", "team_id", "player_id"], how="left", suffixes=("_ref", ""))
    out = []
    for col, theirs in (("targets", "targets_ref"), ("tgt_20", "rz_targets"), ("car_20", "rz_carries"), ("car_5", "gl_carries")):
        n = int((m[col].fillna(0) != m[theirs]).sum())
        if n:
            out.append((col, theirs.replace("_ref", ""), n, len(m)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="rebuild every season from 2014")
    ap.add_argument("--check", action="store_true", help="compare with the college cache's counts")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    now = current_season()
    problems = []
    for season in range(FIRST, now + 1):
        path = OUT / f"{season}.csv"
        raw = None
        if a.all or season == now or not path.exists():
            print(f"  college red zone usage {season} ...", flush=True)
            raw = _pbp(season)
            out = with_names(reduce(raw), season)
            out.to_csv(path, index=False)
        else:
            out = pd.read_csv(path)
        if a.check:
            raw = raw if raw is not None else _pbp(season)
            problems += check(out, season, raw if season == now else None)
            if season != now:                 # an earlier season's cache is as old as its one build
                for col, theirs, n, rows in cache_diff(raw, season):
                    print(f"  note {season}: {col} differs from the saved cache's {theirs} on {n} of {rows} rows (source revised since the cache was built)")
        if season == now:
            rollup(out).to_csv(OUT / f"rollup_{season}.csv", index=False)
    for line in problems:
        print("PROBLEM", line)
    if a.check and not problems:
        print(f"checks clean, {FIRST}-{now}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
