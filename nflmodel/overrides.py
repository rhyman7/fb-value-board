"""Hand-entered corrections for upcoming games, read from data/overrides.csv.

The schedule's projected starting quarterbacks and the official injury report lag the
news by a few days (game-status tags only come out on Friday). One row fixes one player
for one game, so it lapses by itself once that game is played.

Columns:
  game_id    e.g. 2026_07_KC_SEA
  team       the player's team
  kind       starter  - this quarterback starts: the game model's quarterback feature, and
                        he takes the team's passes in the player projections (whoever started
                        the team's last game)
             out      - the player does not play: the player projections and the role signals,
                        and, for a core offensive lineman, the game model's offensive-line
                        input (injuries.py; data/cache/ol_core_<season>.csv lists the five
                        linemen it counts for each team's next game, with their ids)
  player_id  gsis id, e.g. 00-0034869
  name       display name
  status     for kind=out, the label shown (Out, Doubtful, Injured reserve); default Out.
             For kind=starter, the injury-report label shown (e.g. Questionable); default none.
             A starter row also sets his roster status to active for that game, so a player
             just activated from injured reserve is not shown as on it (Dec 19, 2026)
  source     where the news came from, with its date
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

PATH = C.DATA / "overrides.csv"
COLS = ["game_id", "team", "kind", "player_id", "name", "status", "source"]


def load(path=None) -> pd.DataFrame:
    path = PATH if path is None else path
    if not path.exists():
        return pd.DataFrame(columns=COLS)
    o = pd.read_csv(path, dtype=str, comment="#").fillna("")
    bad = set(COLS) - set(o.columns)
    if bad:
        raise ValueError(f"{path.name} is missing columns: {sorted(bad)}")
    o = o[o["game_id"].str.strip() != ""].copy()
    for c in COLS:
        o[c] = o[c].str.strip()
    o["kind"] = o["kind"].str.lower()
    unknown = sorted(set(o["kind"]) - {"starter", "out"})
    if unknown:
        raise ValueError(f"{path.name}: unknown kind {unknown} (use starter or out)")
    return o[COLS].reset_index(drop=True)


def apply_starters(games: pd.DataFrame, ov: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Set the starting quarterback of upcoming games. Played games are never changed."""
    rows = ov[ov["kind"] == "starter"]
    if rows.empty:
        return games
    g = games.copy()
    for r in rows.itertuples():
        hit = g.index[(g["game_id"] == r.game_id) & ~g["played"]]
        if not len(hit):
            continue                                  # played already, or not on the schedule
        i = hit[0]
        side = "home" if g.at[i, "home_team"] == r.team else "away" if g.at[i, "away_team"] == r.team else None
        if side is None:
            print(f"  override skipped: {r.team} is not in {r.game_id}")
            continue
        if verbose and g.at[i, f"{side}_qb_id"] != r.player_id:
            print(f"  override: {r.team} starter {g.at[i, f'{side}_qb_name']} -> {r.name} ({r.game_id})")
        g.at[i, f"{side}_qb_id"] = r.player_id
        g.at[i, f"{side}_qb_name"] = r.name
    return g


def apply_out(rows: pd.DataFrame, ov: pd.DataFrame) -> pd.DataFrame:
    """Mark players out of upcoming games in the player table (game_id, player_id rows)."""
    o = ov[ov["kind"] == "out"]
    if o.empty or rows.empty:
        return rows
    rows = rows.copy()
    rows["report"] = rows["report"].astype(object)
    upcoming = ~rows["played"].astype(bool) if "played" in rows.columns else np.ones(len(rows), bool)
    for r in o.itertuples():
        m = upcoming & (rows["game_id"] == r.game_id) & (rows["player_id"] == r.player_id)
        rows.loc[m, "active"] = 0
        rows.loc[m, "report"] = r.status or "Out"
    return rows


def apply_starters_players(rows: pd.DataFrame, ov: pd.DataFrame) -> pd.DataFrame:
    """Starter rows in the player table: for that upcoming game the named quarterback is
    active and takes the passes (qb_force = 1), whoever started the team's last game.
    Played games are never changed."""
    rows = rows.copy()
    rows["qb_force"] = 0
    s = ov[ov["kind"] == "starter"]
    if s.empty or rows.empty:
        return rows
    rows["report"] = rows["report"].astype(object)
    upcoming = ~rows["played"].astype(bool) if "played" in rows.columns else np.ones(len(rows), bool)
    for r in s.itertuples():
        m = upcoming & (rows["game_id"] == r.game_id) & (rows["player_id"] == r.player_id)
        rows.loc[m, "active"] = 1
        rows.loc[m, "report"] = r.status or None
        if "status" in rows.columns:
            rows.loc[m, "status"] = "ACT"            # the roster feed lags an activation from IR
        rows.loc[m, "qb_force"] = 1
    return rows
