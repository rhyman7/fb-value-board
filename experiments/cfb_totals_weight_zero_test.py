"""Fix E3: college totals at weight 0 at the current line (pre-set test, Dec 4, 2026).

    python experiments/cfb_totals_weight_zero_test.py

THE RULE (written before the first run; Project doc claude/plan-cfb-totals-weight-zero-2026-12-04.md)
--------------------------------------------------------------------------------------------------
Current: the board's walk-forward total, proj_total = line + w_t * (model_total - line), w_t the least-squares
weight over the previous 8 out-of-sample seasons capped at config.TOTAL_WEIGHT_CAP (0.05).
Z (candidate): weight 0 for current-line totals: projection = line. Early-line totals unchanged. In the
backtest every game is priced at its closing total, so Z = the closing total. One weight: judged whole.

Games: played FBS games with a closing total. Z minus current, paired, SE clustered by game.
  Tuning 2017-19 and holdout 2021-25, each:
    1 average total miss   2 RMS total miss (paired MSE)
    3 total Brier: over chance at the closing total and price (cfbmodel/bets.price_games), pushes out
  Holdout only (7th): 4 total Brier at the real DraftKings and FanDuel closing totals, 2024-25 backfill:
    each book's last quote before kickoff, over chance at that book's line on each version's curve
    (current: book line + w_t * (model - book line); Z: book line), pushes out, a row per book per game.
Rule: Z goes to the holdout only if better on all three tuning measures; otherwise the holdout is not read
and nothing is kept. Kept only if better on all seven, each holdout measure by >= 1 SE, and the props check
(run only if tuning passes) not worse. Mixed or under 1 SE: a trade-off (waits, decision 0.3). A tie is not
better.
Reported, not judged: Murphy parts, the market's Brier, by season with w_t and the uncapped weight, flagged
totals' return, 2026 from the forecast log, 2026 ledger opener/model-tier totals flagged at the current line.

PFF: the private returning-production input (cfbmodel/pff_returning) feeds only the margin model, so the
totals are the production totals without it. Writes experiments/out/cfb_totals_weight_zero.json.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from cfbmodel import bets as B, config as C, data, extra, model  # noqa: E402
from cfbmodel.ratings import CFBRatingEngine  # noqa: E402
from nflmodel import model as NM, scoring  # noqa: E402

CACHE = Path("/tmp/e3_frame.pkl")
TUNE, HOLD = (2017, 2019), (2021, 2025)
OUT = HERE / "out" / "cfb_totals_weight_zero.json"


def paired(d, game):
    d = np.asarray(d, float)
    cl = pd.Series(d - d.mean()).groupby(np.asarray(game)).sum()
    return float(d.mean()), float(np.sqrt((cl ** 2).sum()) / len(d))


def frames():
    if CACHE.exists():
        return pd.read_pickle(CACHE)
    games, tg, qb = data.load_all(refresh=False, verbose=False)
    inputs = extra.load_inputs(games, refresh_current=False, verbose=False)
    eng = CFBRatingEngine(tg, qb, games=games, extra=inputs["rated"])
    frame, info = model.walk_forward(model.build_frame(games, eng, inputs=inputs))
    out = {"games": games, "frame": frame, "info": info}
    pd.to_pickle(out, CACHE)
    return out


def uncapped(frame: pd.DataFrame) -> dict:
    """The weight each season would get without the cap (reported only)."""
    w = {}
    for s in sorted(frame.season.unique()):
        past = frame[(frame.season < s) & (frame.season >= max(model.FIRST_OOS, s - C.BLEND_LOOKBACK)) & frame.played]
        w[int(s)] = round(NM._blend_weight(*(past[c].to_numpy(float) for c in ("model_total", "total_line", "total"))), 4)
    return w


def over_probs(x: pd.DataFrame, games: pd.DataFrame, proj: np.ndarray) -> pd.DataFrame:
    """Over chance (pushes out), market no-vig over chance and outcome per game, on the board's curve centred on proj."""
    out = []
    x = x.assign(proj_total=proj, model_total=proj, proj_margin=x["spread_line"], model_margin=x["spread_line"])
    fbs = games[games.fbs_game == 1]
    for s, g in x.groupby("season"):
        b = B.price_games(g, B.fit_distribution(fbs, int(s)), "proj")
        b = b[(b.market == "Total") & (b.side == "over")]
        out.append(b[["game_id", "model_prob", "market_prob", "outcome", "ev", "odds", "profit"]])
    return pd.concat(out, ignore_index=True).drop_duplicates("game_id").set_index("game_id")


def brier_rows(hit, pc, pz, pm, game) -> dict:
    d, se = paired((pz - hit) ** 2 - (pc - hit) ** 2, game)
    mp = scoring.murphy_pair(pc, pz, hit)
    part = lambda m: {q: m[q] for q in ("reliability", "resolution", "uncertainty")}
    return {"n": int(len(hit)), "current": round(float(((pc - hit) ** 2).mean()), 5), "z": round(float(((pz - hit) ** 2).mean()), 5),
            "diff": round(d, 6), "se": round(se, 6), "z_score": round(d / se, 2) if se else 0.0,
            "market": round(float(((pm - hit) ** 2).mean()), 5),
            "murphy_current": part(mp["current"]), "murphy_z": part(mp["candidate"])}


def brier(r: pd.DataFrame) -> dict:
    k = r.outcome.notna() & (r.outcome != 0) & r.cur_p.notna() & r.z_p.notna()
    r = r[k]
    hit = (r.outcome > 0).astype(float).to_numpy()
    return brier_rows(hit, r.cur_p.to_numpy(float), r.z_p.to_numpy(float), r.market_p.to_numpy(float), r.game_id)


def miss(r: pd.DataFrame) -> dict:
    ec, ez = r.total - r.proj_cur, r.total - r.total_line
    d1, s1 = paired(ez.abs() - ec.abs(), r.game_id)
    d2, s2 = paired(ez ** 2 - ec ** 2, r.game_id)
    return {"n": int(len(r)), "avg_miss_current": round(float(ec.abs().mean()), 4), "avg_miss_z": round(float(ez.abs().mean()), 4),
            "avg_diff": round(d1, 5), "avg_se": round(s1, 5), "avg_z": round(d1 / s1, 2) if s1 else 0.0,
            "rms_current": round(float(np.sqrt((ec ** 2).mean())), 4), "rms_z": round(float(np.sqrt((ez ** 2).mean())), 4),
            "mse_diff": round(d2, 4), "mse_se": round(s2, 4), "mse_z": round(d2 / s2, 2) if s2 else 0.0}


def flagged(r: pd.DataFrame) -> dict:
    """Current's EV > 0 totals at the closing total and price (Z flags none at its own anchor), reported only."""
    f = r[r.cur_ev_over > 0]
    u = r[r.cur_ev_under > 0]
    prof = pd.concat([f.cur_profit_over, u.cur_profit_under]).dropna()
    return {"bets": int(len(prof)), "units": round(float(prof.sum()), 2),
            "roi": round(float(prof.mean()), 4) if len(prof) else None,
            "roi_se": round(float(prof.std(ddof=1) / np.sqrt(len(prof))), 4) if len(prof) > 1 else None}


def period(r, lo, hi):
    x = r[r.season.between(lo, hi)]
    return {"total_miss": miss(x), "total_brier": brier(x), "flagged_current_reported": flagged(x)}


def book_brier(frame: pd.DataFrame, games: pd.DataFrame, info: dict) -> tuple[dict, dict]:
    """Measure 4: Brier at DraftKings and FanDuel closing totals, 2024-25 backfill."""
    import pinnacle_grade as PG
    lg = PG.League("cfb")
    fbs = games[games.fbs_game == 1]
    rows, acct = [], {}
    for s in (2024, 2025):
        _, close_q = PG.quotes("cfb", s, games, lg.team_names(s))
        f = frame[(frame.season == s) & frame.played & frame.total.notna()].set_index("game_id")
        n_any = n_book = 0
        for gid, books in close_q.items():
            if gid not in f.index:
                continue
            n_any += 1
            g = f.loc[gid]
            for bk in ("draftkings", "fanduel"):
                q = books.get(bk) or {}
                if not all(k in q for k in ("total_line", "over_odds", "under_odds")):
                    continue
                n_book += 1
                rows.append({"game_id": gid, "season": s, "week": g.week, "book": bk, "home_team": g.home_team, "away_team": g.away_team,
                             "spread_line": g.spread_line if pd.notna(g.spread_line) else 0.0, "home_spread_odds": -110.0, "away_spread_odds": -110.0,
                             "total_line": q["total_line"], "over_odds": q["over_odds"], "under_odds": q["under_odds"],
                             "result": g.result, "total": g.total, "model_total": g.model_total, "w": info[s]["w_total"]})
        acct[s] = {"backfill_games_matched_to_played": n_any, "book_rows": n_book,
                   "played_fbs_with_total": int(((frame.season == s) & frame.played & frame.total_line.notna()).sum())}
    x = pd.DataFrame(rows).reset_index(drop=True)
    x["key"] = x.game_id.astype(str) + "|" + x.book
    out = {}
    for name, proj in (("cur", x.total_line + x.w * (x.model_total - x.total_line)), ("z", x.total_line)):
        parts = []
        for s, g in x.groupby("season"):
            gg = g.assign(proj_total=proj[g.index], proj_margin=g.spread_line, game_id=g.key)
            b = B.price_games(gg, B.fit_distribution(fbs, int(s)), "proj")
            parts.append(b[(b.market == "Total") & (b.side == "over")].set_index("game_id")[["model_prob", "market_prob", "outcome"]])
        out[name] = pd.concat(parts)
    j = out["cur"].join(out["z"], rsuffix="_z")
    j = j[j.outcome.notna() & (j.outcome != 0)]
    hit = (j.outcome > 0).astype(float).to_numpy()
    game = j.index.str.split("|").str[0]
    res = brier_rows(hit, j.model_prob.to_numpy(float), j.model_prob_z.to_numpy(float), j.market_prob.to_numpy(float), game)
    res["games"] = int(pd.Series(game).nunique())
    return res, acct


def report_2026(games: pd.DataFrame) -> dict:
    """The 2026 forecast log, last current-line forecast before kickoff (the lead; not evidence)."""
    f = pd.read_csv(ROOT / "data" / "forecast_log" / "cfb_2026.csv")
    f["at_t"] = pd.to_datetime(f["at"], utc=True)
    f["ko"] = pd.to_datetime(f["kickoff"], utc=True)
    f = f[(f.at_t < f.ko) & (f.early == 0) & f.market_total.notna() & f.proj_total.notna()]
    f = f.sort_values("at_t").groupby("game_id").tail(1)
    from cfbmodel import teams as T
    school = {r["abbr"]: s for s, r in T.load_teams(2026).iterrows()}        # board abbreviation -> data school name
    g = games[(games.season == 2026) & games.played][["week", "home_team", "away_team", "total"]]
    f = f.assign(home_team=f.home.map(school), away_team=f.away.map(school)).drop(columns="game_id", errors="ignore")
    f["game_id"] = f.home_team + "|" + f.away_team + "|" + f.week.astype(str)
    f = f.merge(g, on=["week", "home_team", "away_team"])
    ez, ec = f.total - f.market_total, f.total - f.proj_total
    d, se = paired(ez.abs() - ec.abs(), f.game_id)
    d2, se2 = paired(ez ** 2 - ec ** 2, f.game_id)
    return {"games": int(len(f)), "avg_miss_board": round(float(ec.abs().mean()), 4), "avg_miss_market": round(float(ez.abs().mean()), 4),
            "market_minus_board_avg": round(d, 4), "se": round(se, 4), "market_minus_board_mse": round(d2, 3), "mse_se": round(se2, 3)}


def report_ledger_tiers() -> dict:
    """2026 ledger totals in the opener and model tiers flagged at the current line (under EARLY_DAYS out)."""
    l = pd.read_csv(ROOT / "data" / "cfb" / "ledger.csv")
    l = l[(l.market == "Total") & l.tier.isin(["opener", "model"])]
    days = (pd.to_datetime(l.kickoff, utc=True) - pd.to_datetime(l.flagged_at).dt.tz_localize("UTC")).dt.total_seconds() / 86400
    l = l.assign(current_line=days < C.EARLY_DAYS)
    res = {}
    rpath = ROOT / "data" / "cfb" / "ledger_results.csv"
    r = pd.read_csv(rpath) if rpath.exists() else pd.DataFrame()
    for t, x in l.groupby("tier"):
        cur = x[x.current_line]
        out = {"all": int(len(x)), "flagged_at_current_line": int(len(cur))}
        if len(r) and "row_id" in r:
            m = cur.merge(r, on="row_id", how="left", suffixes=("", "_r"))
            c = pd.to_numeric(m.get("clv"), errors="coerce") if "clv" in m else pd.Series(dtype=float)
            p = pd.to_numeric(m.get("profit"), errors="coerce") if "profit" in m else pd.Series(dtype=float)
            if c.notna().sum():
                out["clv_mean"], out["clv_n"] = round(float(c.mean()), 4), int(c.notna().sum())
                out["clv_se"] = round(float(c.std(ddof=1) / np.sqrt(c.notna().sum())), 4) if c.notna().sum() > 1 else None
            if p.notna().sum():
                out["units"], out["graded"] = round(float(p.sum()), 2), int(p.notna().sum())
        res[t] = out
    return res


def main():
    F = frames()
    games, frame, info = F["games"], F["frame"], F["info"]
    fbs_ids = set(games.loc[games.fbs_game == 1, "game_id"])
    acct = {}
    for s in range(TUNE[0], HOLD[1] + 1):
        if s == 2020:
            continue
        p = frame[(frame.season == s) & frame.played]
        q = p[p.game_id.isin(fbs_ids)]
        acct[s] = {"played": int(len(p)), "fbs": int(len(q)), "closing_total": int(q.total_line.notna().sum()),
                   "default_total_price": int((q.total_line.notna() & (q.over_odds.isna() | q.under_odds.isna())).sum()) if "over_odds" in q else None}
    rows = frame[frame.season.between(TUNE[0], HOLD[1]) & (frame.season != 2020) & frame.played & frame.total_line.notna()
                 & frame.total.notna() & frame.game_id.isin(fbs_ids)].copy()
    rows["w"] = rows.season.map(lambda s: info[int(s)]["w_total"])
    rows["proj_cur"] = rows.total_line + rows.w * (rows.model_total - rows.total_line)
    chk = float((rows.proj_cur - rows.proj_total).abs().max())
    pc = over_probs(rows, games, rows.proj_cur.to_numpy(float))
    pz = over_probs(rows, games, rows.total_line.to_numpy(float))
    rows["cur_p"], rows["z_p"] = rows.game_id.map(pc.model_prob), rows.game_id.map(pz.model_prob)
    rows["market_p"], rows["outcome"] = rows.game_id.map(pz.market_prob), rows.game_id.map(pc.outcome)
    # current's flagged totals (reported): EV > 0 on either side at the closing total and price
    rows["cur_ev_over"], rows["cur_profit_over"] = rows.game_id.map(pc.ev), rows.game_id.map(pc.profit)
    rows["cur_ev_under"] = np.nan
    rows["cur_profit_under"] = np.nan
    for s, g in rows.groupby("season"):
        b = B.price_games(g.assign(proj_total=g.proj_cur, proj_margin=g.spread_line, model_total=g.proj_cur, model_margin=g.spread_line),
                          B.fit_distribution(games[games.fbs_game == 1], int(s)), "proj")
        u = b[(b.market == "Total") & (b.side == "under")].drop_duplicates("game_id").set_index("game_id")
        rows.loc[g.index, "cur_ev_under"] = g.game_id.map(u.ev).to_numpy()
        rows.loc[g.index, "cur_profit_under"] = g.game_id.map(u.profit).to_numpy()
    for s in acct:
        r = rows[rows.season == s]
        acct[s]["scored"] = int(len(r))
        acct[s]["pushes_dropped"] = int((r.outcome == 0).sum())
        acct[s]["matched_pct"] = round(100 * len(r) / max(acct[s]["closing_total"], 1), 1)
    zmax = float((rows.z_p - rows.market_p).abs().max())
    res = {"plan": "claude/plan-cfb-totals-weight-zero-2026-12-04.md", "check_proj_cur_matches_walk_forward_max_abs": round(chk, 6),
           "w_total": {s: info[s]["w_total"] for s in sorted(info)}, "w_total_uncapped": uncapped(frame),
           "accounting": acct, "check_z_over_equals_market_max_abs": round(zmax, 6), "tuning": period(rows, *TUNE)}
    t = res["tuning"]
    tune_ok = [t["total_miss"]["avg_diff"] < 0, t["total_miss"]["mse_diff"] < 0, t["total_brier"]["diff"] < 0]
    res["tuning_better"] = f"{sum(tune_ok)} of 3"
    shown = [s for s in range(TUNE[0], (HOLD[1] if all(tune_ok) else TUNE[1]) + 1) if s != 2020]    # holdout unread unless tuning passes
    res["by_season"] = {int(s): {"w": info[s]["w_total"], **miss(rows[rows.season == s])} for s in shown}
    if all(tune_ok):
        res["holdout"] = period(rows, *HOLD)
        res["holdout"]["book_brier_2024_25"], res["accounting_book_brier"] = book_brier(frame, games, info)
        h = res["holdout"]
        hs = [(h["total_miss"]["avg_diff"], h["total_miss"]["avg_z"]), (h["total_miss"]["mse_diff"], h["total_miss"]["mse_z"]),
              (h["total_brier"]["diff"], h["total_brier"]["z_score"]), (h["book_brier_2024_25"]["diff"], h["book_brier_2024_25"]["z_score"])]
        n = sum(tune_ok) + sum(d < 0 for d, _ in hs)
        res["verdict"] = ("PASSES the game measures (props check next)" if n == 7 and all(z <= -1 for _, z in hs)
                          else f"Trade-off: better on {n} of 7" + (" (all seven, a holdout gain under 1 SE)" if n == 7 else ""))
    else:
        res["verdict"] = f"Not kept: better on {sum(tune_ok)} of 3 tuning measures; holdout not read, props check not run."
    res["reported"] = {"2026 forecast log": report_2026(games), "2026 ledger opener/model-tier totals": report_ledger_tiers()}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("w_total", "check_proj_cur_matches_walk_forward_max_abs", "check_z_over_equals_market_max_abs",
                                          "tuning", "tuning_better", "verdict")}, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("by_season", "accounting", "reported")}, indent=1, default=str))
    if "holdout" in res:
        print(json.dumps(res["holdout"], indent=1, default=str))


if __name__ == "__main__":
    main()
