"""T7 of claude/plan-tier2-nfl-midweek-derivs-2026-11-29.md: the Friday model at real Friday prices.

    python experiments/backfill_5m/tier2_friday.py

The Friday reconstruction (bettime.friday_games, friday_injuries) priced walk-forward with the
board's margin model fitted on game-day inputs of earlier seasons (as bettime.friday_weight
does), against the `fri` snapshot: the model's spread side when the raw margin is 2+ / 3+
points off the line, at Pinnacle's Friday line and price and at the better of DK/FD, with
closing line value against Pinnacle's close. Secondary: the no-starters model at `wed`.
Reported only. No PFF quarterback prior here (flat prior), no role features.
Writes experiments/out/tier2_friday.json.
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent)); sys.path.insert(0, str(HERE.parent))
from nflmodel import bets as NB, bettime, data, extra, injuries, market as M, marketbackfill as MB, model, odds as O, weather  # noqa: E402
from nflmodel.features_ext import PRODUCTION_METRICS, ExtRatingEngine  # noqa: E402
import pinnacle_grade as PG  # noqa: E402

warnings.filterwarnings("ignore")
SEASONS = (2023, 2024, 2025)


def friday_margins(games):
    _, tg, qb = data.load_all(refresh=False, verbose=False)
    te, qe = extra.load_extra(verbose=False)
    eng = ExtRatingEngine(tg, qb, te, qe, extra_metrics=PRODUCTION_METRICS, games=games)
    inj = injuries.load_injuries(games, refresh_current=False, verbose=False)
    wf = model.build_frame(games, eng, injuries=inj)
    fr = model.build_frame(bettime.friday_games(games, list(SEASONS)), eng, injuries=bettime.friday_injuries(games, list(SEASONS)))
    MF = model.MARGIN_FEATS
    for d in (wf, fr):
        for c in MF:
            if c not in d:
                d[c] = 0.0
    out = []
    for s in SEASONS:
        tr = wf[(wf.season < s) & wf.played]
        m = model.Linear(20.0, intercept=False).fit(tr[MF].to_numpy(float), tr["result"].to_numpy(float))
        for name, src in (("friday", fr), ("gameday", wf)):
            x = src[(src.season == s) & src.played]
            out.append(pd.DataFrame({"game_id": x.game_id.to_numpy(), "season": s, "which": name, "model_margin": m.predict(x[MF].to_numpy(float))}))
    return pd.concat(out, ignore_index=True)


def snap_quotes(season, kind, games, names):
    rows = MB.load_kinds("nfl", season, (kind,))
    g = games[games.season == season][["game_id", "home_team", "away_team", "kickoff"]].copy()
    g["kickoff"] = pd.to_datetime(g["kickoff"], utc=True)
    wd = MB.MIDWEEK[kind]
    want = dict(zip(g.game_id, g.kickoff.map(lambda k: MB.midweek_time(k, wd))))
    parts = []
    for req, x in rows.groupby("requested"):
        m = M.match_games(x, g, "nfl", names); m = m[m.game_id.notna()]
        parts.append(m[m.game_id.map(want) == req])                 # each game's own week's snapshot
    return M.latest(pd.concat(parts, ignore_index=True)) if parts else {}


def bets_at(lg, margins, games, season, q, close_q, dist):
    gs = games[games.season == season].set_index("game_id")
    out = []
    for r in margins[margins.season == season].itertuples():
        books = q.get(r.game_id) or {}
        o = books.get(M.SHARP) or {}
        c = (close_q.get(r.game_id) or {}).get(M.SHARP) or {}
        if not all(k in o for k in PG.SPREAD_KEYS) or "spread_line" not in c or pd.isna(gs.loc[r.game_id].result):
            continue
        d = r.model_margin - o["spread_line"]
        if d == 0:
            continue
        side = "home" if d > 0 else "away"
        g = gs.loc[r.game_id]
        for where in ("pinnacle", "retail"):
            if where == "pinnacle":
                line, odds = o["spread_line"], o[f"{side}_spread_odds"]
            else:                                                    # the better of DK/FD for this side: best line, then price
                cand = [(b["spread_line"], b[f"{side}_spread_odds"]) for k in PG.RETAIL if (b := books.get(k)) and all(x in b for x in PG.SPREAD_KEYS)]
                if not cand:
                    continue
                line, odds = max(cand, key=lambda t: ((-t[0] if side == "home" else t[0]), O.american_to_decimal(t[1])))
            shown = -line if side == "home" else line
            res = PG.outcome("Spread", side, shown, g.result, g.total)
            out.append({"season": season, "game_id": r.game_id, "where": where, "side": side, "gap": abs(d), "line": line, "odds": odds,
                        "res": res, "profit": PG._profit(res, odds), "clv_pts": (c["spread_line"] - line) * (1 if side == "home" else -1),
                        "clv": PG.clv(lg, dist, close_q, r.game_id, "Spread", side, shown, odds)})
    return pd.DataFrame(out)


def table(x):
    rows = {}
    for where, y in x.groupby("where"):
        rows[where] = {}
        for t in (0, 1, 2, 3):
            z = y[y.gap >= t]
            rows[where][f"{t}+"] = PG.record(z.assign(claimed=np.nan)) | {"clv_pts": round(float(z.clv_pts.mean()), 3) if len(z) else None,
                                   "by_season": {int(s): {k: v for k, v in PG.record(w.assign(claimed=np.nan)).items() if k in ("n", "return", "clv")} for s, w in z.groupby("season")}}
    return rows


if __name__ == "__main__":
    lg = PG.League("nfl")
    games = lg.games()
    PG.FALLBACK.update(dict(zip(games["game_id"], games["spread_line"])))
    fm = friday_margins(games)
    blind = PG.model_frame(lg, games)[["game_id", "season", "model_margin"]]
    rep, parts = {}, {"friday_model_at_fri": [], "gameday_model_at_fri": [], "no_starters_model_at_wed": []}
    for s in SEASONS:
        names = lg.team_names(s)
        _, close_q = PG.quotes("nfl", s, games, names)
        dist = NB.fit_distribution(games, s)
        fq, wq = snap_quotes(s, "fri", games, names), snap_quotes(s, "wed", games, names)
        parts["friday_model_at_fri"].append(bets_at(lg, fm[fm.which == "friday"], games, s, fq, close_q, dist))
        parts["gameday_model_at_fri"].append(bets_at(lg, fm[fm.which == "gameday"], games, s, fq, close_q, dist))
        parts["no_starters_model_at_wed"].append(bets_at(lg, blind, games, s, wq, close_q, dist))
        print(f"T7 {s}: {len(fq)} games with a Friday snapshot, {len(wq)} with a Wednesday one", flush=True)
    out = HERE.parent / "out"; out.mkdir(exist_ok=True)
    for k, p in parts.items():
        x = pd.concat(p, ignore_index=True); rep[k] = table(x); x.to_csv(out / f"tier2_{k}.csv", index=False)
    (out / "tier2_friday.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))
