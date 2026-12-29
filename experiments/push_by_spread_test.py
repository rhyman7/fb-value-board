"""Does the margin curve under-price pushes at some spreads? (pre-set test, Dec 28, 2026)

Plan, written first: Project doc claude/plan-push-rate-by-spread-test-2026-12-28.md.

Lead. The boards' own push tables (key_numbers.pushes, Dec 28 builds) show the curve giving a push
at a spread of 10 about 3.6% of the time against 8.7% actual (NFL 2016-2025, 69 games) and 7.0%
(college 2019-2026, 143 games), each about 1.5 standard errors. The curve's key-number multipliers
are one set for every game whatever its spread (nflmodel/bets.fit_distribution).

Versions (the width is the current one in all three; every curve is anchored so each side of the
closing spread is 50% with pushes set aside):
  base  production's shape: one set of margin multipliers (pseudo-count 8), one width
  A     margin multipliers fitted separately in three bands of the closing spread's size, each shrunk
        toward the all-games multipliers with pseudo-count 8: (obs + 8 * global) / (exp + 8).
        NFL bands 0-3, 3.5-7, 7.5+; college 0-6.5, 7-13.5, 14+
  B     base, with the favourite-wins-by-exactly-the-spread bucket multiplied by a factor for that
        whole-number spread: (actual pushes + 3) / (base curve's expected pushes + 3) over the
        fitting games at that spread; spreads 1-21 (NFL) or 1-28 (college), larger ones 1; the curve
        is rescaled and anchored again

Seasons. Tuning is the seasons that gave the lead: NFL 2016-2025, college 2019-2026. Holdout is the
seasons never looked at for this: NFL 2006-2015, college 2015-2018. Tuning scores are
leave-one-season-out inside the tuning seasons (each season scored with a fit on the others), so no
holdout result is read while a version is chosen. Holdout scores use one fit on all tuning seasons,
frozen, for base and candidate alike. NFL 2026 is reported with that frozen fit, not judged.
College bowls are never scored (nflmodel.bowls); the fits still read them. College lines are rounded
to the half point as the board does; FBS games only.

Measures (candidate minus base, lower is better, one value per game, paired standard error by game):
  m1  three-way log loss at the closing spread (home covers / push / away covers), games at a
      whole-number spread other than 0.  THE MAIN MEASURE
  m2  Brier of "the game pushes", the same games
  m3  alternate-line log loss, every game: the result against the closing spread moved by
      distributions.SHIFTS (+-0.5, 1.5, 2.5, 4.5, 6.5), pushes set aside
  m4  teaser-leg log loss, every game: both 6-point legs, pushes set aside
4 measures x 2 periods = 8 per league.

Rule, written before running (CONVENTIONS.md "Model tests: the keep rule"). NFL and college are
separate pieces. A version goes to the holdout only if it is better than base on all four tuning
measures for that league; if neither is, the holdout is not read for that league (this script does
not score it). If both pass, the lower tuning m1 goes. Kept only if better on all four measures on
tuning and holdout, each holdout gain at least 1 standard error; provisional, rechecked on 2027.
Mixed, flat or under 1 SE is a trade-off for Ryan. A kept NFL version must also not be worse than
base by more than 1 SE on the stored DraftKings/FanDuel alternate spreads (2025 backfill, 2026 live),
and team totals priced from it must not be worse at their main lines: both are run only if a version
gets that far. No props check: no player projection or prop chance reads the margin curve.

Nothing here changes a board.

python experiments/push_by_spread_test.py [--cfb]   (experiments/out/push_by_spread_test_<league>.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nflmodel import bowls                   # noqa: E402
from nflmodel import data as DATA            # noqa: E402
from nflmodel import distributions as D      # noqa: E402
from nflmodel.scoring import murphy_pair     # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LEAGUE = "cfb" if "--cfb" in sys.argv else "nfl"
if LEAGUE == "nfl":
    MG = D.MARGINS
    SD0, SD_BOUNDS = 11.8, (9.0, 16.0)
    TUNE, HOLD, REPORT = (2016, 2025), (2006, 2015), (2026, 2026)
    BANDS = [(-1, 3.25), (3.25, 7.25), (7.25, 1000)]
    LMAX, ANCHOR_W, ANCHOR_IT = 21, 8.0, 14
else:
    from cfbmodel import bets as CB          # noqa: E402
    from cfbmodel import config as CC        # noqa: E402
    MG = CB.MARGINS
    SD0, SD_BOUNDS = 16.0, (10.0, 24.0)
    TUNE, HOLD, REPORT = (2019, 2026), (2015, 2018), None
    BANDS = [(-1, 6.75), (6.75, 13.75), (13.75, 1000)]
    LMAX, ANCHOR_W, ANCHOR_IT = 28, 12.0, 16
TEASE = 6.0
SHRINK_A, SHRINK_B = 8.0, 3.0
VERSIONS = ("A", "B")
MEASURES = ("m1", "m2", "m3", "m4")
OUT = ROOT / "experiments" / "out" / f"push_by_spread_test_{LEAGUE}.json"


# ---- data ---------------------------------------------------------------------------------------
def load():
    """Played games with a closing spread, and the counts at each step (sample accounting)."""
    acc = {}
    if LEAGUE == "nfl":
        g = DATA.load_games()
        g = g[g.played].copy()
        acc["played"] = g.groupby("season").size()
        g = g[g.spread_line.notna()].copy()
        acc["with_spread"] = g.groupby("season").size()
        g["scored"] = True
    else:
        root = ROOT / "data" / "cfb" / "cache"
        g = pd.concat([pd.read_csv(f) for f in sorted(root.glob("games_20*.csv"))], ignore_index=True)
        g = g[g.home_score.notna() & g.away_score.notna()].copy()
        acc["played"] = g.groupby("season").size()
        g = g[(g.home_team != CC.POOL) & (g.away_team != CC.POOL)].copy()
        acc["fbs"] = g.groupby("season").size()
        g = g[g.spread_line.notna()].copy()
        acc["with_spread"] = g.groupby("season").size()
        g["result"] = g.home_score - g.away_score
        g["spread_line"] = CB.half(g.spread_line)
        g["scored"] = ~bowls.is_bowl(g.game_id).to_numpy()
        acc["bowls_not_scored"] = g[~g.scored].groupby("season").size()
    g = g.sort_values(["season", "game_id"]).reset_index(drop=True)
    return g, acc


# ---- the curve ----------------------------------------------------------------------------------
def pmf(loc, sd, mult):
    """mult: one row per game (n x len(MG))."""
    loc = np.atleast_1d(np.asarray(loc, float))[:, None]
    p = D._cdf((MG[None, :] + 0.5 - loc) / sd) - D._cdf((MG[None, :] - 0.5 - loc) / sd)
    p = p * mult
    return p / p.sum(axis=1, keepdims=True)


def anchored(line, sd, mult):
    """The pmf centred so home covers the line half the time, pushes set aside."""
    line = np.asarray(line, float)
    lo, hi = line - ANCHOR_W, line + ANCHOR_W
    for _ in range(ANCHOR_IT):
        mid = (lo + hi) / 2
        over, push, _ = D.over_push_under(pmf(mid, sd, mult), MG, line)
        low = over / np.maximum(1 - push, 1e-9) < 0.5
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return pmf((lo + hi) / 2, sd, mult)


def band(a):
    out = np.full(len(a), len(BANDS) - 1)
    for i, (lo, hi) in enumerate(BANDS):
        out[(a > lo) & (a <= hi)] = i
    return out


def fit(h):
    """Base shape as production fits it, then A's band multipliers and B's push factors, on games h."""
    s, r = h.spread_line.to_numpy(float), h.result.to_numpy(float)
    mm = D.fit_multipliers(s, r, SD0, MG, fold=True, shrink=8)
    sd = D.fit_scale(s, r, MG, mm, bounds=SD_BOUNDS)
    mm = D.fit_multipliers(s, r, sd, MG, fold=True, shrink=8)

    # A: observed / expected by margin inside each spread band, shrunk toward the global multipliers
    b = band(np.abs(s))
    ones = np.ones((1, len(MG)))
    band_mults = []
    for i in range(len(BANDS)):
        k = b == i
        exp = D.pmf(s[k], sd, MG).sum(axis=0) if k.any() else np.zeros(len(MG))
        obs = np.zeros(len(MG))
        idx = np.clip(np.round(r[k]).astype(int) - MG[0], 0, len(MG) - 1)
        np.add.at(obs, idx, 1.0)
        exp, obs = exp + exp[::-1], obs + obs[::-1]
        band_mults.append((obs + SHRINK_A * mm) / (exp + SHRINK_A))

    # B: actual / expected pushes at each whole-number spread, under the base curve
    p = anchored(s, sd, np.broadcast_to(mm, (len(s), len(MG))))
    push_p = D.over_push_under(p, MG, s)[1]
    a = np.abs(s)
    factors = {}
    for L in range(1, LMAX + 1):
        k = a == L
        factors[L] = float(((r[k] == s[k]).sum() + SHRINK_B) / (push_p[k].sum() + SHRINK_B))
    return {"sd": float(sd), "mult": mm, "band_mults": band_mults, "factors": factors, "n": int(len(h))}


def curve(s, model, version):
    s = np.asarray(s, float)
    n = len(s)
    if version == "A":
        m = np.vstack([model["band_mults"][i] for i in band(np.abs(s))])
    else:
        m = np.broadcast_to(model["mult"], (n, len(MG))).copy()
        if version == "B":
            a = np.abs(s)
            for i in range(n):
                if a[i] % 1 == 0 and 1 <= a[i] <= LMAX:
                    m[i, int(s[i]) - MG[0]] *= model["factors"][int(a[i])]
    return anchored(s, model["sd"], m)


# ---- scoring ------------------------------------------------------------------------------------
def score(g, p):
    """Per-game values of the four measures (nan where a game is not in a measure) and the push chance."""
    s, r = g.spread_line.to_numpy(float), g.result.to_numpy(float)
    over, push, under = D.over_push_under(p, MG, s)
    whole = (np.abs(s) % 1 == 0) & (np.abs(s) > 0)
    hit = np.where(r > s, over, np.where(r < s, under, push))
    m1 = np.where(whole, -np.log(np.clip(hit, 1e-9, 1)), np.nan)
    m2 = np.where(whole, (push - (r == s)) ** 2, np.nan)

    alt, cnt = np.zeros(len(g)), np.zeros(len(g))
    for k in D.SHIFTS:
        line = s + k
        o, ps, _ = D.over_push_under(p, MG, line)
        pc = np.clip(o / np.maximum(1 - ps, 1e-9), 1e-6, 1 - 1e-6)
        ok = np.abs(r - line) > 1e-9
        alt += np.where(ok, -np.where(r > line, np.log(pc), np.log(1 - pc)), 0)
        cnt += ok
    m3 = np.where(cnt > 0, alt / np.maximum(cnt, 1), np.nan)

    tz, tc = np.zeros(len(g)), np.zeros(len(g))
    for side in (1, -1):                       # home leg needs result > s - 6; away leg result < s + 6
        line = s - side * TEASE
        o, ps, u = D.over_push_under(p, MG, line)
        pc = np.clip((o if side == 1 else u) / np.maximum(1 - ps, 1e-9), 1e-6, 1 - 1e-6)
        ok = np.abs(r - line) > 1e-9
        won = (r > line) if side == 1 else (r < line)
        tz += np.where(ok, -np.where(won, np.log(pc), np.log(1 - pc)), 0)
        tc += ok
    m4 = np.where(tc > 0, tz / np.maximum(tc, 1), np.nan)
    return {"m1": m1, "m2": m2, "m3": m3, "m4": m4, "push": np.where(whole, push, np.nan)}


def compare(rows):
    """rows: per-game frames with base_* and <version>_* columns. Candidate minus base, paired SE."""
    out = {}
    for v in VERSIONS:
        if f"{v}_m1" not in rows:
            continue
        out[v] = {}
        for m in MEASURES:
            d = (rows[f"{v}_{m}"] - rows[f"base_{m}"]).dropna().to_numpy()
            se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None
            out[v][m] = {"n": int(len(d)), "base": round(float(rows[f"base_{m}"].dropna().mean()), 6),
                         "cand": round(float(rows[f"{v}_{m}"].dropna().mean()), 6),
                         "diff": round(float(d.mean()), 6), "se": round(se, 6) if se else None,
                         "better": bool(d.mean() < 0)}
        ok = rows["base_push"].notna()
        y = (rows.result == rows.spread_line)[ok].astype(float)
        out[v]["murphy_m2"] = murphy_pair(rows.base_push[ok], rows[f"{v}_push"][ok], y)
        for part in ("current", "candidate"):
            out[v]["murphy_m2"][part].pop("bins", None)
    return out


def scored_frame(g, model, versions):
    f = g[["season", "game_id", "spread_line", "result"]].copy()
    for v in ("base",) + tuple(versions):
        for k, x in score(g, curve(g.spread_line, model, v)).items():
            f[f"{v}_{k}"] = x
    return f


def push_table(rows, versions):
    """Curve against actual pushes at the key whole-number spreads (descriptive)."""
    out = []
    a = rows.spread_line.abs()
    for L in (3, 4, 6, 7, 10, 14):
        x = rows[a == L]
        if not len(x):
            continue
        rate = float((x.result == x.spread_line).mean())
        row = {"spread": L, "n": int(len(x)), "actual": round(rate, 4),
               "actual_se": round(float(np.sqrt(rate * (1 - rate) / len(x))), 4),
               "base": round(float(x.base_push.mean()), 4)}
        for v in versions:
            row[v] = round(float(x[f"{v}_push"].mean()), 4)
        out.append(row)
    return out


def accounting(g, acc, read_holdout):
    rows = []
    a = g.spread_line.abs()
    whole = (a % 1 == 0) & (a > 0)
    for s in sorted(g.season.unique()):
        k = g.season == s
        period = ("tuning" if TUNE[0] <= s <= TUNE[1] else "holdout" if HOLD[0] <= s <= HOLD[1]
                  else "reported" if REPORT and REPORT[0] <= s <= REPORT[1] else "not used")
        row = {"season": int(s), "period": period, **{name: int(c.get(s, 0)) for name, c in acc.items()},
               "scored": int((k & g.scored).sum()), "whole_number": int((k & g.scored & whole).sum()),
               "at_spread": {str(L): int((k & g.scored & (a == L)).sum()) for L in range(1, 15)}}
        if period != "holdout" or read_holdout:      # a holdout season's results are not read unless the rule says so
            row["pushes"] = int((k & g.scored & whole & (g.result == g.spread_line)).sum())
        rows.append(row)
    return rows


def main():
    g, acc = load()
    tune = g[(g.season >= TUNE[0]) & (g.season <= TUNE[1])]
    res = {"league": LEAGUE, "tuning_seasons": list(TUNE), "holdout_seasons": list(HOLD), "bands": BANDS,
           "shrink_A": SHRINK_A, "shrink_B": SHRINK_B}

    # tuning: leave one season out, inside the tuning seasons only
    parts = []
    for s in sorted(tune.season.unique()):
        model = fit(tune[tune.season != s])
        x = tune[(tune.season == s) & tune.scored]
        parts.append(scored_frame(x, model, VERSIONS))
    trows = pd.concat(parts, ignore_index=True)
    res["tuning"] = compare(trows)
    res["tuning_pushes"] = push_table(trows, VERSIONS)

    passed = [v for v in VERSIONS if all(res["tuning"][v][m]["better"] for m in MEASURES)]
    res["passed_tuning"] = passed
    chosen = min(passed, key=lambda v: res["tuning"][v]["m1"]["diff"]) if passed else None
    res["chosen"] = chosen

    frozen = fit(tune)
    res["frozen_fit"] = {"sd": round(frozen["sd"], 3), "n": frozen["n"],
                         "factors": {str(k): round(v, 3) for k, v in frozen["factors"].items()},
                         "band_mult_at": {str(m): [round(float(bm[m - MG[0]]), 3) for bm in frozen["band_mults"]] +
                                          [round(float(frozen["mult"][m - MG[0]]), 3)] for m in (3, 6, 7, 10, 14)}}
    if chosen:                                   # the holdout is read only for a version that passed tuning
        hold = g[(g.season >= HOLD[0]) & (g.season <= HOLD[1]) & g.scored]
        hrows = scored_frame(hold, frozen, (chosen,))
        res["holdout"] = compare(hrows)
        res["holdout_pushes"] = push_table(hrows, (chosen,))
        h = res["holdout"][chosen]
        res["verdict"] = ("kept (provisional), pending the price guard and the team-totals check"
                          if all(h[m]["better"] and h[m]["se"] and -h[m]["diff"] >= h[m]["se"] for m in MEASURES)
                          else "trade-off: %d of 8" % (4 + sum(h[m]["better"] for m in MEASURES))
                          if any(h[m]["better"] for m in MEASURES) else "not kept")
    else:
        res["holdout"] = None
        res["verdict"] = "not kept: no version was better on all four tuning measures; holdout not read"
    if REPORT:
        rep = g[(g.season >= REPORT[0]) & (g.season <= REPORT[1]) & g.scored]
        if len(rep):
            res["reported_not_judged"] = {"seasons": list(REPORT), **compare(scored_frame(rep, frozen, VERSIONS))}
    res["accounting"] = accounting(g, acc, read_holdout=bool(chosen))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(LEAGUE, "verdict:", res["verdict"])
    for v in VERSIONS:
        print(" tuning", v, {m: (res["tuning"][v][m]["diff"], res["tuning"][v][m]["se"]) for m in MEASURES})
    if res["holdout"]:
        print(" holdout", chosen, {m: (res["holdout"][chosen][m]["diff"], res["holdout"][chosen][m]["se"]) for m in MEASURES})


if __name__ == "__main__":
    main()
