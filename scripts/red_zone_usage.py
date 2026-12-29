"""Red zone usage per player per game, from the play-by-play the board build already uses (Dec 28, 2026).

    python scripts/red_zone_usage.py              # this season again, plus any earlier season with no file
    python scripts/red_zone_usage.py --all        # every season from 2012 again
    python scripts/red_zone_usage.py --check      # also compare with data/cache/player_games_<season>.csv

Data only. Nothing here is read by the projections, the game model, a board or any page: the
projections keep their own counts (nflmodel/players_data.py: rz_targets, rz_carries, gl_carries),
and the finer zones below were tested on Nov 22, 2026 and not kept (FEATURES.md, "goal-line
zones"). These files exist so the usage can be looked up. Plan: Project doc
claude/plan-red-zone-usage-2026-12-28.md.

Writes, under data/nfl/red_zone/:

  <season>.csv         one row per player per game with at least one carry or target (regular
                       season and playoffs). Plays are counted the way players_data.py counts them:
                       two-point tries out, kneel-downs out of carries, sacks and spikes out of
                       targets. A zone is where the ball was snapped (yardline_100).
      car_20 car_10 car_5      carries snapped at or inside the 20, the 10 and the 5
      tgt_20 tgt_10            targets snapped at or inside the 20 and the 10
      ez_tgt                   end zone targets: a target thrown at least as far as the goal line
                               (air_yards >= yardline_100), from anywhere on the field
      rush_td_20 _10 _5        his rushing touchdowns on those carries
      rec_td_20 _10            his receiving touchdowns on those targets
      ez_rec_td                his receiving touchdowns on end zone targets
      team_<count>             the team's total of each count in that game
      <count>_sh               his share of the team's total (blank when the team had none)
  rollup_<season>.csv  this season only: one row per player, his latest team. For the season to
                       date (no suffix) and his last 3 games played (_l3): games, each count
                       summed, and his share of the team's total over the games he played
                       (the team's totals in games he missed are left out).

A zone nests: a carry at the 4 counts in car_20, car_10 and car_5. Shares in one team-game add
to 1 for every count the team had (checked by --check and by tests/test_red_zone_usage.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nflmodel import config as C                      # noqa: E402
from nflmodel.data import _download, current_season   # noqa: E402
from nflmodel.players_data import FIRST               # noqa: E402

OUT = C.DATA / "nfl" / "red_zone"
COLS = ["game_id", "season", "week", "season_type", "posteam", "defteam", "pass_attempt", "rush_attempt", "sack",
        "qb_kneel", "qb_spike", "two_point_attempt", "pass_touchdown", "rush_touchdown", "td_player_id",
        "receiver_player_id", "rusher_player_id", "air_yards", "yardline_100"]
KEY = ["game_id", "season", "week", "season_type", "team", "opp"]
COUNTS = ["car_20", "car_10", "car_5", "tgt_20", "tgt_10", "ez_tgt"]
TDS = ["rush_td_20", "rush_td_10", "rush_td_5", "rec_td_20", "rec_td_10", "ez_rec_td"]
BASE = ["carries", "targets"]
ALL = BASE + COUNTS + TDS


def reduce(p: pd.DataFrame) -> pd.DataFrame:
    """Play-by-play rows (COLS) to one row per player per game. Same play filters as
    nflmodel/players_data.py, so carries, targets, car_20, car_5 and tgt_20 equal its carries,
    targets, rz_carries, gl_carries and rz_targets."""
    p = p[(p["two_point_attempt"].fillna(0) == 0) & p["posteam"].notna()].copy()
    for c in ("posteam", "defteam"):
        p[c] = p[c].replace(C.TEAM_ALIASES)
    p = p.rename(columns={"posteam": "team", "defteam": "opp"})
    yl = p["yardline_100"]
    for n in (20, 10, 5):
        p[f"in{n}"] = (yl <= n).astype(int)

    ru = p[(p["rush_attempt"] == 1) & (p["qb_kneel"].fillna(0) == 0) & p["rusher_player_id"].notna()].copy()
    td = ((ru["rush_touchdown"] == 1) & (ru["td_player_id"] == ru["rusher_player_id"])).astype(int)
    ru["carries"] = 1
    for n in (20, 10, 5):
        ru[f"car_{n}"] = ru[f"in{n}"]
        ru[f"rush_td_{n}"] = ru[f"in{n}"] * td
    rush_cols = ["carries", "car_20", "car_10", "car_5", "rush_td_20", "rush_td_10", "rush_td_5"]
    rushing = ru.groupby(KEY + ["rusher_player_id"])[rush_cols].sum().reset_index().rename(columns={"rusher_player_id": "player_id"})

    tg = p[(p["pass_attempt"] == 1) & (p["sack"].fillna(0) == 0) & (p["qb_spike"].fillna(0) == 0)
           & p["receiver_player_id"].notna()].copy()
    td = ((tg["pass_touchdown"] == 1) & (tg["td_player_id"] == tg["receiver_player_id"])).astype(int)
    tg["targets"] = 1
    for n in (20, 10):
        tg[f"tgt_{n}"] = tg[f"in{n}"]
        tg[f"rec_td_{n}"] = tg[f"in{n}"] * td
    tg["ez_tgt"] = (tg["air_yards"].notna() & tg["yardline_100"].notna() & (tg["air_yards"] >= tg["yardline_100"])).astype(int)
    tg["ez_rec_td"] = tg["ez_tgt"] * td
    rec_cols = ["targets", "tgt_20", "tgt_10", "ez_tgt", "rec_td_20", "rec_td_10", "ez_rec_td"]
    receiving = tg.groupby(KEY + ["receiver_player_id"])[rec_cols].sum().reset_index().rename(columns={"receiver_player_id": "player_id"})

    out = rushing.merge(receiving, on=KEY + ["player_id"], how="outer")
    out[ALL] = out[ALL].fillna(0).astype(int)
    team = out.groupby(["game_id", "team"])[COUNTS].sum().add_prefix("team_").reset_index()
    out = out.merge(team, on=["game_id", "team"], how="left")
    for c in COUNTS:
        out[f"{c}_sh"] = (out[c] / out[f"team_{c}"].where(out[f"team_{c}"] > 0)).round(4)
    return out.sort_values(["week", "game_id", "team", "player_id"]).reset_index(drop=True)


def with_names(out: pd.DataFrame, season: int) -> pd.DataFrame:
    """Name and position from the committed player_info cache (blank when it has no row)."""
    ip = C.CACHE / f"player_info_{season}.csv"
    if ip.exists():
        info = pd.read_csv(ip)[["player_id", "name", "position"]].drop_duplicates("player_id")
        out = out.merge(info, on="player_id", how="left")
    else:
        out["name"], out["position"] = "", ""
    lead = KEY + ["player_id", "name", "position"]
    return out[lead + [c for c in out.columns if c not in lead]]


def rollup(pg: pd.DataFrame) -> pd.DataFrame:
    """One row per player: season to date and last 3 games played, counts summed and shares of the
    team's totals over those same games."""
    pg = pg.sort_values(["week", "game_id"])
    team_cols = [f"team_{c}" for c in COUNTS]

    def agg(frame: pd.DataFrame, suffix: str) -> pd.DataFrame:
        g = frame.groupby("player_id")
        a = g[ALL + team_cols].sum()
        a.insert(0, "games", g["game_id"].nunique())
        for c in COUNTS:
            a[f"{c}_sh"] = (a[c] / a[f"team_{c}"].where(a[f"team_{c}"] > 0)).round(4)
        return a.drop(columns=team_cols).add_suffix(suffix)

    last = pg.groupby("player_id").tail(1).set_index("player_id")[["season", "team", "name", "position", "week"]] \
             .rename(columns={"week": "last_week"})
    out = last.join(agg(pg, "")).join(agg(pg.groupby("player_id").tail(3), "_l3"))
    return out.reset_index().sort_values(["team", "car_5", "ez_tgt", "tgt_20"], ascending=[True, False, False, False])


def build(season: int) -> pd.DataFrame:
    raw = C.RAW / f"pbp_rz_{season}.parquet"
    _download(C.PBP_URL.format(season=season), raw)
    try:
        p = pd.read_parquet(raw, columns=COLS)
    finally:
        raw.unlink(missing_ok=True)
    return with_names(reduce(p), season)


def check(out: pd.DataFrame, season: int) -> list[str]:
    """Problems found (empty when clean): shares that don't add to 1, a zone that doesn't nest,
    and any difference from the projections' own cached counts."""
    bad = []
    for c in COUNTS:
        s = out[out[f"team_{c}"] > 0].groupby(["game_id", "team"])[f"{c}_sh"].sum()
        if len(s) and (s - 1).abs().max() > 0.002:
            bad.append(f"{season}: {c} shares don't add to 1 in {(s - 1).abs().gt(0.002).sum()} team-games")
    for a, b in (("car_5", "car_10"), ("car_10", "car_20"), ("car_20", "carries"), ("tgt_10", "tgt_20"),
                 ("tgt_20", "targets"), ("ez_tgt", "targets")):
        if (out[a] > out[b]).any():
            bad.append(f"{season}: {a} above {b} on {(out[a] > out[b]).sum()} rows")
    pp = C.CACHE / f"player_games_{season}.csv"
    if pp.exists():
        ref = pd.read_csv(pp).rename(columns={"posteam": "team"})
        ref = ref[(ref["carries"] > 0) | (ref["targets"] > 0)]
        m = ref.merge(out, on=["game_id", "team", "player_id"], how="outer", suffixes=("_ref", ""), indicator=True)
        if (m["_merge"] != "both").any():
            bad.append(f"{season}: {(m['_merge'] != 'both').sum()} player-games in one file and not the other")
        both = m[m["_merge"] == "both"]
        for mine, theirs in (("carries", "carries_ref"), ("targets", "targets_ref"), ("car_20", "rz_carries"),
                             ("car_5", "gl_carries"), ("tgt_20", "rz_targets")):
            n = int((both[mine] != both[theirs]).sum())
            if n:
                bad.append(f"{season}: {mine} differs from the projections' {theirs.replace('_ref', '')} on {n} rows")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="rebuild every season from 2012")
    ap.add_argument("--check", action="store_true", help="compare with the projections' cached counts")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    now = current_season()
    problems = []
    for season in range(FIRST, now + 1):
        path = OUT / f"{season}.csv"
        if a.all or season == now or not path.exists():
            print(f"  red zone usage {season} ...", flush=True)
            out = build(season)
            out.to_csv(path, index=False)
        else:
            out = pd.read_csv(path)
        if a.check:
            problems += check(out, season)
        if season == now:
            rollup(out).to_csv(OUT / f"rollup_{season}.csv", index=False)
    for line in problems:
        print("PROBLEM", line)
    if a.check and not problems:
        print(f"checks clean, {FIRST}-{now}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
