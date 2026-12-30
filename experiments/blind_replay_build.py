"""Blind replay, program 1 of 3: the builder. BACKTEST.

One input bundle per Monday 12:00 UTC price snapshot: only games finished before it, that Monday's
DraftKings, FanDuel and Pinnacle prices, and the games to be picked with no score, result or closing
line. The picker (blind_replay_pick.py) sees nothing else.

    python experiments/blind_replay_build.py <nfl|cfb> <season> [--mode real|scramble|delete|leak] [--pff on|off]

mode scramble randomises every score, line and stat of games not finished at the snapshot before the
bundle is cut; delete drops them at the source; leak moves the ratings a week forward on purpose
(the control: picks must change).
"""
from __future__ import annotations

import argparse
import pickle
import zlib

import blind_replay_lib as B
from blind_replay_lib import WORK, FINISH, STALE, OUTCOME, np, pd
from nflmodel import market as M, marketbackfill as MB, bowls


def sources(lg: str, season: int) -> dict:
    """The raw per-game tables, each keyed by game_id, through this season."""
    if lg == "nfl":
        from nflmodel import data, extra
        g, tg, qb = data.load_all(refresh=False, verbose=False)
        te, qe = extra.load_extra(refresh_current=False, verbose=False)
        t = pd.to_datetime(g["gameday"].astype(str) + " " + g["gametime"].fillna("13:00").astype(str), errors="coerce")
        g["kickoff"] = t.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        o = data.load_openers(refresh=False)[["game_id", "open_spread"]]
        g = g.merge(o, on="game_id", how="left").assign(open_total=np.nan)
        src = {"games": g, "tg": tg, "qb": qb, "te": te, "qe": qe}
    else:
        from cfbmodel import data, extra
        g, tg, qb = data.load_all(refresh=False, verbose=False)
        ss = [s for s in sorted(g.season.unique()) if s <= season]
        src = {"games": g, "tg": tg, "qb": qb, "plays": extra.load_plays(ss), "drives": extra.load_drives(ss),
               "defenders": pd.concat([pd.read_csv(extra.C.CACHE / f"def_missing_{s}.csv") for s in ss], ignore_index=True)}
    ids = set(src["games"].loc[src["games"].season <= season, "game_id"])
    return {k: d[d.game_id.isin(ids)].reset_index(drop=True) for k, d in src.items()}


def scramble(src: dict, hidden: set, seed: int) -> dict:
    """Every number of the hidden games replaced with noise (identifiers, schedule and site kept)."""
    rng = np.random.default_rng(seed)
    keep = {"game_id", "season", "week", "order", "neutral", "is_home", "home_id", "away_id", "div_game", "playoff", "postseason", "fbs_game",
            "home_rest", "away_rest", "indoor", "open_spread", "open_total", "conference_game", "played", "dome", "lat", "lon", "elevation",
            "home_lat", "home_lon", "away_lat", "away_lon"}
    pre = ("home_talent", "away_talent", "home_rtprod", "away_rtprod", "home_off_rt", "away_off_rt", "home_def_rt", "away_def_rt", "home_ret_qb", "away_ret_qb")
    out = {}
    for k, d in src.items():
        d = d.copy()
        m = d["game_id"].isin(hidden).to_numpy()
        for c in d.columns:
            if c in keep or c.startswith(pre) or not pd.api.types.is_numeric_dtype(d[c]) or pd.api.types.is_bool_dtype(d[c]):
                continue
            d[c] = d[c].astype(float)
            d.loc[m, c] = rng.normal(20, 40, int(m.sum()))
        out[k] = d
    return out


def prices(lg: str, season: int, T, target: pd.DataFrame, names) -> tuple[dict, dict]:
    rows = MB.load(lg, season)
    rows = rows[(rows.kind == "open") & (rows.requested == T)]
    n0 = len(rows)
    age = pd.to_datetime(rows["snapshot"], utc=True) - pd.to_datetime(rows["updated"], utc=True, errors="coerce")
    old = age > STALE
    rows = rows[~old]
    m = M.match_games(rows, target, lg, names)
    return M.latest(m[m.game_id.notna()]), {"rows": int(n0), "stale_rows": int(old.sum()), "snapshot": str(rows["snapshot"].max()) if len(rows) else None}


def pff_prior(qb: pd.DataFrame, season: int, seasons):
    from nflmodel import pff_qb
    g = pff_qb.qb_games(qb)
    if g.empty:
        raise SystemExit("PFF data not found")
    done = set(zip(qb.qb_id, qb.order))
    cur = g.season == season
    ok = np.array([(a, b) in done for a, b in zip(g.nfl_id, g.order)])
    g = g[(g.season < season) | (cur & ok)].reset_index(drop=True)          # this season: finished games only
    return pff_qb.Prior(g, pff_qb.fit_map(g, seasons))


def build(lg: str, season: int, mode: str) -> dict:
    src = sources(lg, season)
    g = src["games"]
    g["kickoff"] = pd.to_datetime(g["kickoff"], utc=True)
    hist_ids = set(g.loc[g.season < season, "game_id"])
    past = {k: d[d.game_id.isin(hist_ids)].reset_index(drop=True) for k, d in src.items()}
    now = {k: d[~d.game_id.isin(hist_ids)].reset_index(drop=True) for k, d in src.items()}
    names = None
    if lg == "cfb":
        from cfbmodel import teams
        names = {r["name"]: school for school, r in teams.load_teams(season).iterrows()}
    bundle = {"league": lg, "season": season, "mode": mode, "past": past, "weeks": []}
    if lg == "cfb":
        from cfbmodel import pff_returning as PR, extra
        tv, _ = PR.team_values([s for s in range(PR.FIRST_PFF + 1, season + 1)])
        bundle["pffret"] = tv[["season", "team", "ret"]]
        bundle["coach_past"] = extra.coach_flags(past["games"])
    s = now["games"]
    if lg == "cfb":
        s = s[(s.fbs_game == 1) & ~s.game_id.astype(str).isin(bowls.bowl_ids())]
    open_at = s.kickoff.map(MB.open_time)
    for T in sorted(open_at.dropna().unique()):
        T = pd.Timestamp(T)
        tgt_ids = list(s.loc[open_at == T, "game_id"])
        G = now["games"]
        fin = set(G.loc[(G.kickoff + FINISH <= T) & G.played, "game_id"])
        cur = now
        hidden = set(G.game_id) - fin
        if mode in ("scramble", "leakscramble"):
            cur = scramble(now, hidden, zlib.crc32(f"{lg}{season}{T}".encode()))
        if mode == "delete":
            cur = {k: (d[d.game_id.isin(fin)] if k not in ("games", "defenders") else d) for k, d in now.items()}
        done = {k: d[d.game_id.isin(fin)].reset_index(drop=True) for k, d in cur.items()}
        if mode.startswith("leak"):              # the control: the ratings see the games being picked, dated a week early
            for k in done:
                if k not in ("games", "defenders"):
                    x = cur[k][cur[k].game_id.isin(tgt_ids)].copy()
                    if "order" in x:
                        x["order"] -= 1
                    done[k] = pd.concat([done[k], x], ignore_index=True)
        t = cur["games"][cur["games"].game_id.isin(tgt_ids)].copy()
        # a roof that opens or shuts is decided on game day: use the home team's usual state
        if lg == "nfl":
            allg = pd.concat([past["games"], done["games"]])
            allg = allg[(allg.neutral == 0) & (allg.season >= season - 3)]
            usual = allg.groupby("home_team")["indoor"].mean().round()
            t["indoor"] = [int(usual.get(h, i)) if n == 0 else int(i) for h, i, n in zip(t.home_team, t.indoor, t.neutral)]
        for c in OUTCOME:
            if c in t:
                t[c] = np.nan if c not in ("roof", "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name", "home_coach", "away_coach", "referee") else None
        t["played"] = False
        # a team with a game after this snapshot and before the one being picked (Monday night)
        later = G[(G.kickoff + FINISH > T)]
        pend = []
        for r in t.itertuples():
            x = later[(later.kickoff < r.kickoff) & (later.game_id != r.game_id)]
            pend.append(bool((x.home_team.isin([r.home_team, r.away_team]) | x.away_team.isin([r.home_team, r.away_team])).any()))
        t["pending"] = pend
        q, info = prices(lg, season, T, t, names)
        wk = {"T": T, "done": {k: v for k, v in done.items() if k != "defenders"}, "target": t, "quotes": q, "info": info}
        if lg == "cfb":
            dfn = now["defenders"]               # each row is built from games before its own
            ok = set(t.loc[~t.pending, "game_id"])
            wk["defenders"] = dfn[dfn.game_id.isin(fin | ok)].reset_index(drop=True)
            c = pd.concat([done["games"], t.assign(gameday=T.tz_localize(None).normalize())])
            wk["coach"] = extra.coach_flags(c)
        else:
            Q = pd.concat([past["qb"], done["qb"]], ignore_index=True)
            wk["prior"] = pff_prior(Q, season, sorted(set(past["games"].season) | {season}))
        bundle["weeks"].append(wk)
    if lg == "nfl":
        bundle["prior_past"] = pff_prior(past["qb"], season, sorted(set(past["games"].season) | {season}))
    return bundle


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("league"); ap.add_argument("season", type=int); ap.add_argument("--mode", default="real")
    a = ap.parse_args()
    b = build(a.league, a.season, a.mode)
    d = WORK / "bundles"; d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{a.league}_{a.season}_{a.mode}.pkl", "wb") as f:
        pickle.dump(b, f, protocol=5)
    print(a.league, a.season, a.mode, len(b["weeks"]), "snapshots,", sum(len(w["target"]) for w in b["weeks"]), "games to pick,",
          sum(w["target"].pending.sum() for w in b["weeks"]), "with a team still to play")
