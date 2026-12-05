"""Fix E2: NFL current-line sides and moneylines at weight 0 (pre-set test, Dec 4, 2026).

    PFF_DATA_DIR=<pff-data clone> python experiments/nfl_current_line_weight_zero_test.py

THE RULE (written before the first run; Project doc claude/plan-nfl-current-line-weight-zero-2026-12-04.md)
--------------------------------------------------------------------------------------------------------
Current: current-line games at w_F, the walk-forward Friday weight (bettime.friday_weight: the board's
model, fitted on game-day inputs, predicting the previous 8 out-of-sample seasons from 2011 on the Friday
reconstruction; least squares, clipped to [0, 1]). Projection = line + w_F * (Friday model - line).
Z (candidate): weight 0 for spreads and moneylines: projection = line. Early lines, totals and the final
week unchanged. One piece (spreads and moneylines read one projection): judged whole.

Games: played regular-season and playoff games 2014-25 with a closing spread, Week 18 of 2021 on left out
(both versions already 0 there). Z minus current, paired, SE clustered by game.
  Tuning 2014-18 and holdout 2019-25, each (8):
    1 average margin miss  2 RMS margin miss
    3 spread Brier: home cover chance at the closing spread and price (bets.price_games), pushes out
    4 win Brier: home win chance, ties and games without both moneylines out
  Holdout only (9th): 5 CLV of flagged bets 2023-25 at Pinnacle's Friday snapshot: spread sides with EV > 0
    at Pinnacle's Friday line and price on the version's curve; CLV = EV at Pinnacle's closing no-vig
    (pinnacle_grade.clv). Per game, the sum over flagged sides (0 if none). Z flags none there.
Rule: Z goes to the holdout only if better on all four tuning measures; otherwise the holdout is not read
and nothing is kept. Kept only if better on all nine, each holdout measure by >= 1 SE, and the props check
(run only if tuning passes) not worse. Mixed or under 1 SE: a trade-off (waits, decision 0.3).
Reported, not judged: Murphy parts, the market's Brier, by season, 2026 from the forecast log, the moneyline
side at Friday prices, opener-tier ledger bets on current-line games.

Writes experiments/out/nfl_current_line_weight_zero.json (scores only, no PFF rows).
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "backfill_5m"))
warnings.filterwarnings("ignore")

from nflmodel import bets as B, bettime, config as C, model, scoring  # noqa: E402

CACHE = Path("/tmp/e2_frames.pkl")
TUNE, HOLD = (2014, 2018), (2019, 2025)


def paired(d, game):
    d = np.asarray(d, float)
    cl = pd.Series(d - d.mean()).groupby(np.asarray(game)).sum()
    return float(d.mean()), float(np.sqrt((cl ** 2).sum()) / len(d))


def frames():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    from nflmodel import data, extra, game_roles, injuries, pff_qb, players as PL, players_data, roles, weather
    from nflmodel.features_ext import PRODUCTION_METRICS, ExtRatingEngine
    games, tg, qb, _ = data.load_all(refresh=False, verbose=False, with_stats=True)
    te, qe = extra.load_extra(refresh_current=False, verbose=False)
    games = weather.fill_wind(games, verbose=False)
    inj = injuries.load_injuries(games, refresh_current=False, verbose=False)
    prior = pff_qb.load(qb, sorted(games.season.unique()))
    print("quarterback prior:", "PFF grades" if prior is not None else "flat (NOT the production model)", flush=True)
    engine = ExtRatingEngine(tg, qb, te, qe, extra_metrics=PRODUCTION_METRICS, games=games, qb_prior_model=prior)
    base = model.build_frame(games, engine, injuries=inj)
    pg, pinfo = players_data.load_player_games(refresh_current=False, verbose=False)
    avail = PL.load_availability(refresh_current=False, verbose=False)
    R = roles.load_all(games, refresh_current=False, verbose=False)
    f0, _ = model.walk_forward(base)
    role_t = game_roles.team_features(PL.player_rows(PL.team_games(f0, pg), pg, avail, pinfo), R, avail)
    wf_input = game_roles.attach(base, role_t)
    seasons = list(range(model.FIRST_OOS, 2026))
    gf = bettime.friday_games(games, [s for s in seasons if s >= bettime.FIRST_QB])
    fr = game_roles.attach(model.build_frame(gf, engine, injuries=bettime.friday_injuries(games, seasons)), role_t)
    MF = model.MARGIN_FEATS
    for d in (wf_input, fr):
        for c in MF:
            if c not in d:
                d[c] = 0.0
    parts = []
    for s in seasons:
        tr = wf_input[(wf_input.season < s) & wf_input.played]
        m = model.Linear(20.0, intercept=False).fit(tr[MF].to_numpy(float), tr["result"].to_numpy(float))
        x = fr[fr.season == s].copy()
        x["fri_model"] = m.predict(x[MF].to_numpy(float))
        parts.append(x)
        print("Friday model", s, len(x), flush=True)
    fri = pd.concat(parts, ignore_index=True)
    fri["unknown_qb"] = fri.home_qb_id.isna() | fri.away_qb_id.isna()
    keep = ["game_id", "season", "week", "game_type", "gameday", "home_team", "away_team", "played", "result", "total",
            "spread_line", "total_line", "home_spread_odds", "away_spread_odds", "home_moneyline", "away_moneyline",
            "over_odds", "under_odds", "fri_model", "unknown_qb"]
    out = {"games": games, "fri": fri[[c for c in keep if c in fri]]}
    pickle.dump(out, open(CACHE, "wb"))
    return out


def friday_weights(fri: pd.DataFrame) -> dict:
    w = {}
    for s in range(TUNE[0], 2027):
        past = fri[(fri.season < s) & (fri.season >= max(model.FIRST_OOS, s - C.BLEND_LOOKBACK)) & fri.played & fri.spread_line.notna()]
        w[s] = round(float(model._blend_weight(past.fri_model.to_numpy(float), past.spread_line.to_numpy(float), past.result.to_numpy(float))), 3)
    return w


def priced(x: pd.DataFrame, games: pd.DataFrame, proj: np.ndarray) -> pd.DataFrame:
    """Home spread and moneyline chances on the board's curve centred on `proj`."""
    out = []
    x = x.assign(proj_margin=proj, proj_total=x["total_line"], model_margin=proj, model_total=x["total_line"])
    for s, g in x.groupby("season"):
        b = B.price_games(g, B.fit_distribution(games, int(s)), "proj")
        out.append(b[(b.side == "home") & b.market.isin(["Spread", "Moneyline"])][["game_id", "market", "model_prob", "market_prob", "outcome"]])
    p = pd.concat(out, ignore_index=True).pivot_table(index="game_id", columns="market", values=["model_prob", "market_prob", "outcome"], aggfunc="first")
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    return p


def brier(rows: pd.DataFrame, mk: str) -> dict:
    o = rows[f"outcome_{mk}"]
    k = o.notna() & (o != 0) & rows[f"cur_p_{mk}"].notna() & rows[f"z_p_{mk}"].notna()
    r = rows[k]
    hit = (r[f"outcome_{mk}"] > 0).astype(float).to_numpy()
    pc, pz = r[f"cur_p_{mk}"].to_numpy(float), r[f"z_p_{mk}"].to_numpy(float)
    d, se = paired((pz - hit) ** 2 - (pc - hit) ** 2, r.game_id)
    mp = scoring.murphy_pair(pc, pz, hit)
    part = lambda m: {q: m[q] for q in ("reliability", "resolution", "uncertainty")}
    return {"n": int(len(r)), "current": round(float(((pc - hit) ** 2).mean()), 5), "z": round(float(((pz - hit) ** 2).mean()), 5),
            "diff": round(d, 6), "se": round(se, 6), "z_score": round(d / se, 2) if se else 0.0,
            "market": round(float(((r[f"market_p_{mk}"].to_numpy(float) - hit) ** 2).mean()), 5),
            "murphy_current": part(mp["current"]), "murphy_z": part(mp["candidate"])}


def margin(rows: pd.DataFrame) -> dict:
    ec, ez = rows.result - rows.proj_cur, rows.result - rows.spread_line
    d1, s1 = paired(ez.abs() - ec.abs(), rows.game_id)
    d2, s2 = paired(ez ** 2 - ec ** 2, rows.game_id)
    return {"n": int(len(rows)), "avg_miss_current": round(float(ec.abs().mean()), 4), "avg_miss_z": round(float(ez.abs().mean()), 4),
            "avg_diff": round(d1, 4), "avg_se": round(s1, 4), "avg_z": round(d1 / s1, 2),
            "rms_current": round(float(np.sqrt((ec ** 2).mean())), 4), "rms_z": round(float(np.sqrt((ez ** 2).mean())), 4),
            "mse_diff": round(d2, 4), "mse_se": round(s2, 4), "mse_z": round(d2 / s2, 2)}


def period(rows, lo, hi):
    r = rows[rows.season.between(lo, hi)]
    return {"margin": margin(r), "spread_brier": brier(r, "Spread"), "win_brier": brier(r, "Moneyline")}


def clv_measure(fri: pd.DataFrame, wts: dict) -> dict:
    """Measure 5: current's flagged spread sides at Pinnacle's Friday line, CLV vs Pinnacle's close."""
    import pinnacle_grade as PG
    from tier2_friday import snap_quotes
    from nflmodel import market as M
    lg = PG.League("nfl")
    games = lg.games()
    PG.FALLBACK.update(dict(zip(games["game_id"], games["spread_line"])))
    per_game, bets, ml, acct = [], [], [], {}
    for s in (2023, 2024, 2025):
        names = lg.team_names(s)
        _, close_q = PG.quotes("nfl", s, games, names)
        fq = snap_quotes(s, "fri", games, names)
        dist = B.fit_distribution(games, s)
        g = fri[(fri.season == s) & fri.played & fri.spread_line.notna() & ~model.final_week(fri)]
        a = {"games": int(len(g)), "friday_pinnacle_quote": 0, "pinnacle_close": 0, "scored": 0}
        for r in g.itertuples(index=False):
            o = (fq.get(r.game_id) or {}).get(M.SHARP) or {}
            if not all(k in o for k in PG.SPREAD_KEYS):
                continue
            a["friday_pinnacle_quote"] += 1
            c = (close_q.get(r.game_id) or {}).get(M.SHARP) or {}
            if not all(k in c for k in PG.SPREAD_KEYS):
                continue
            a["pinnacle_close"] += 1
            line = o["spread_line"]
            row = {"game_id": r.game_id, "season": s, "week": r.week, "home_team": r.home_team, "away_team": r.away_team,
                   "spread_line": line, "total_line": r.total_line, "home_spread_odds": o["home_spread_odds"], "away_spread_odds": o["away_spread_odds"],
                   "home_moneyline": o.get("home_moneyline", np.nan), "away_moneyline": o.get("away_moneyline", np.nan),
                   "result": r.result, "total": r.total}
            proj = line + wts[s] * (r.fri_model - line)
            df = pd.DataFrame([row]).assign(proj_margin=proj, proj_total=r.total_line, model_margin=proj, model_total=r.total_line)
            pb = B.price_games(df, dist, "proj")
            tot = 0.0
            for b in pb[(pb.market == "Spread") & (pb.ev > 0)].itertuples(index=False):
                shown = -line if b.side == "home" else line
                v = PG.clv(lg, dist, close_q, r.game_id, "Spread", b.side, shown, b.odds)
                bets.append({"game_id": r.game_id, "season": s, "side": b.side, "ev": b.ev, "clv": v})
                tot += 0.0 if np.isnan(v) else v
            for b in pb[(pb.market == "Moneyline") & (pb.ev > 0)].itertuples(index=False):
                v = PG.clv(lg, dist, close_q, r.game_id, "Moneyline", b.side, None, b.odds)
                ml.append({"game_id": r.game_id, "season": s, "side": b.side, "clv": v})
            a["scored"] += 1
            per_game.append({"game_id": r.game_id, "season": s, "clv_cur": tot})
        a["matched_pct"] = round(100 * a["scored"] / max(1, a["games"]), 1)
        acct[s] = a
    pg_ = pd.DataFrame(per_game)
    d, se = paired(0.0 - pg_.clv_cur.to_numpy(float), pg_.game_id)
    bt = pd.DataFrame(bets).dropna(subset=["clv"])
    mlb = pd.DataFrame(ml).dropna(subset=["clv"]) if ml else pd.DataFrame(columns=["clv", "game_id"])
    per_bet = paired(bt.clv.to_numpy(float), bt.game_id) if len(bt) > 1 else (np.nan, np.nan)
    ml_bet = paired(mlb.clv.to_numpy(float), mlb.game_id) if len(mlb) > 1 else (np.nan, np.nan)
    return {"n_games": int(len(pg_)), "diff_per_game": round(d, 5), "se": round(se, 5), "z_score": round(d / se, 2) if se else 0.0,
            "current_flagged_bets": int(len(bt)), "current_clv_per_bet": round(per_bet[0], 4), "current_clv_per_bet_se": round(per_bet[1], 4),
            "reported_moneyline_ev_sides": {"n": int(len(mlb)), "clv_per_bet": round(ml_bet[0], 4) if len(mlb) > 1 else None,
                                            "se": round(ml_bet[1], 4) if len(mlb) > 1 else None},
            "accounting": acct}


def report_2026() -> dict:
    """Reported only: the forecast log's current-line games (already seen; the source of the lead)."""
    f = pd.read_csv(ROOT / "data" / "forecast_log" / "nfl_2026.csv")
    f["at"] = pd.to_datetime(f["at"]); f["ko"] = pd.to_datetime(f.kickoff.str.replace("Z", ""))
    kb = pd.read_csv(ROOT / "data" / "forecast_log" / "known_bad.csv")
    bad = set(pd.to_datetime(kb[kb.league == "nfl"]["at"])) if len(kb) else set()
    f = f[(f["at"] < f.ko) & f.market_spread.notna() & ~f["at"].isin(bad)]
    res = {}
    ix = json.load(open(ROOT / "docs" / "archive" / "index.json"))
    for w in ix["weeks"]:
        d = json.load(open(ROOT / "docs" / "archive" / w["file"]))
        for gid, r in d["results"].items():
            if r.get("home_score") is not None:
                res[gid] = r["home_score"] - r["away_score"]
    f["res"] = f.game_id.map(res)
    last = f[f.res.notna()].sort_values("at").groupby("game_id").tail(1)
    out = {}
    for lab, s in (("current-line games, all 2026", last[last.early != 1]), ("current-line games after Nov 19", last[(last.early != 1) & (last.ko >= "2026-11-19")])):
        ec = (s.res - s.proj_margin).abs(); ez = (s.res - s.market_spread).abs()
        dd = ez - ec
        out[lab] = {"n": int(len(s)), "avg_miss_shown": round(float(ec.mean()), 3), "avg_miss_market": round(float(ez.mean()), 3),
                    "z_minus_shown": round(float(dd.mean()), 3), "se": round(float(dd.std(ddof=1) / np.sqrt(len(dd))), 3)}
    return out


def report_opener_tier() -> dict:
    """Reported only: 2026 NFL opener-tier spread bets flagged at the current line (under EARLY_DAYS before kickoff)."""
    l = pd.read_csv(ROOT / "data" / "ledger.csv")
    r = pd.read_csv(ROOT / "data" / "ledger_results.csv")
    l = l[~l.game_id.astype(str).str.startswith("cfb") & (l.tier == "opener") & (l.market == "Spread")].merge(r[["row_id", "clv", "units"]], on="row_id", how="left")
    days = (pd.to_datetime(l.kickoff.str.replace("Z", "")) - pd.to_datetime(l.flagged_at)).dt.total_seconds() / 86400
    out = {}
    for lab, x in (("current-line (under 4 days)", l[days < C.EARLY_DAYS]), ("early (4+ days)", l[days >= C.EARLY_DAYS])):
        c = x.clv.dropna()
        out[lab] = {"bets": int(len(x)), "graded_clv": int(len(c)), "clv_mean": round(float(c.mean()), 4) if len(c) else None,
                    "clv_se": round(float(c.std(ddof=1) / np.sqrt(len(c))), 4) if len(c) > 1 else None,
                    "units": round(float(x.units.dropna().sum()), 2)}
    return out


def main():
    F = frames()
    games, fri = F["games"], F["fri"]
    wts = friday_weights(fri)
    print("Friday weights:", wts, flush=True)
    fw = model.final_week(fri)
    acct = {}
    for s in range(TUNE[0], HOLD[1] + 1):
        x = fri[fri.season == s]
        p = x[x.played]
        acct[s] = {"played": int(len(p)), "closing_spread": int(p.spread_line.notna().sum()), "final_week_dropped": int((p.spread_line.notna() & fw[p.index]).sum()),
                   "default_spread_price": int((p.spread_line.notna() & p.home_spread_odds.isna()).sum()),
                   "both_moneylines": int((p.home_moneyline.notna() & p.away_moneyline.notna()).sum()),
                   "ties": int((p.result == 0).sum()), "unknown_friday_qb": int(p.unknown_qb.sum())}
    rows = fri[fri.season.between(TUNE[0], HOLD[1]) & fri.played & fri.spread_line.notna() & ~fw].copy()
    rows["w"] = rows.season.map(wts)
    rows["proj_cur"] = rows.spread_line + rows.w * (rows.fri_model - rows.spread_line)
    pc = priced(rows, games, rows.proj_cur.to_numpy(float))
    pz = priced(rows, games, rows.spread_line.to_numpy(float))
    for mk in ("Spread", "Moneyline"):
        rows[f"cur_p_{mk}"] = rows.game_id.map(pc[f"model_prob_{mk}"])
        rows[f"z_p_{mk}"] = rows.game_id.map(pz[f"model_prob_{mk}"])
        rows[f"market_p_{mk}"] = rows.game_id.map(pz[f"market_prob_{mk}"])
        rows[f"outcome_{mk}"] = rows.game_id.map(pc[f"outcome_{mk}"])
    for s in acct:
        r = rows[rows.season == s]
        acct[s]["scored_margin"] = int(len(r))
        acct[s]["spread_pushes_dropped"] = int((r.outcome_Spread == 0).sum())
        acct[s]["win_brier_rows"] = int((r.outcome_Moneyline.notna() & (r.outcome_Moneyline != 0) & r.cur_p_Moneyline.notna()).sum())
    zmax = float((rows.z_p_Spread - rows.market_p_Spread).abs().max())
    res = {"plan": "claude/plan-nfl-current-line-weight-zero-2026-12-04.md", "friday_weights": wts, "accounting": acct,
           "check_z_spread_equals_market_max_abs": round(zmax, 6), "tuning": period(rows, *TUNE)}
    t = res["tuning"]
    tune_ok = [t["margin"]["avg_diff"] < 0, t["margin"]["mse_diff"] < 0, t["spread_brier"]["diff"] < 0, t["win_brier"]["diff"] < 0]
    res["tuning_better"] = f"{sum(tune_ok)} of 4"
    shown = range(TUNE[0], (HOLD[1] if all(tune_ok) else TUNE[1]) + 1)       # the holdout stays unread unless tuning passes
    res["by_season"] = {int(s): {"w": wts[s], **margin(rows[rows.season == s])} for s in shown}
    if all(tune_ok):
        res["holdout"] = period(rows, *HOLD)
        res["holdout"]["clv_flagged"] = clv_measure(fri, wts)
        h = res["holdout"]
        hs = [(h["margin"]["avg_diff"], h["margin"]["avg_z"]), (h["margin"]["mse_diff"], h["margin"]["mse_z"]),
              (h["spread_brier"]["diff"], h["spread_brier"]["z_score"]), (h["win_brier"]["diff"], h["win_brier"]["z_score"]),
              (h["clv_flagged"]["diff_per_game"], h["clv_flagged"]["z_score"])]
        n = sum(tune_ok) + sum(d < 0 for d, _ in hs)
        res["verdict"] = ("PASSES the game measures (props check next)" if n == 9 and all(z <= -1 for _, z in hs)
                          else f"Trade-off: better on {n} of 9" + (" (all nine, a holdout gain under 1 SE)" if n == 9 else ""))
    else:
        res["verdict"] = f"Not kept: better on {sum(tune_ok)} of 4 tuning measures; holdout not read, props check not run."
    res["reported"] = {"2026 forecast log": report_2026(), "2026 opener-tier spread bets": report_opener_tier()}
    out = HERE / "out" / "nfl_current_line_weight_zero.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("friday_weights", "tuning", "tuning_better", "verdict")}, indent=1, default=str))
    print(json.dumps(res["reported"], indent=1, default=str))


if __name__ == "__main__":
    main()
