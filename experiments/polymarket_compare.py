"""Is Polymarket US worth adding as a fourth book? (Ryan, Dec 30, 2026; Master tracker M18.)

Plan, saved before the run: rhyman7/edge-model-archive claude/plan-polymarket-us-price-comparison-2026-12-30.md.
A price measurement, not a model test: read-only, no Odds API credits, nothing feeds a board.

RULE (fixed before the run). On player props, NFL and NBA judged apart, a cell is one player, stat, line and side
at one Polymarket US depth snapshot, before the game, where prop-ladder's price for the prop was taken within 20
minutes. Cost of a $1 payout: DK/FD implied chance; Polymarket the $10 fill p + 0.11 p (1-p); Kalshi after its fee.
In the test when Polymarket lists the prop, at least one of DK/FD/Kalshi prices it and the cheapest costs 0.50-0.90.
Polymarket passes a league if it is strictly cheapest in at least 20% of cells AND, when cheapest, beats the best of
the three by at least 1.0 cent on average. A listed prop with no $10 fill or no depth row is not best. SE by game.
Everything else printed is reported, not judged.

    python experiments/polymarket_compare.py fetch   <ladder_dir>                 # saved docs/data.json versions
    python experiments/polymarket_compare.py analyze <ladder_dir> <kalshi_data>   # kalshi-data clone (private)

Only counts and averages are written (experiments/out/polymarket_compare/summary.json): Kalshi depth rows are private.
"""
from __future__ import annotations

import concurrent.futures as cf
import glob
import json
import re
import subprocess
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEPTH, PRICES = ROOT / "data/exchange_depth/polymarket_us", ROOT / "data/polymarket_us"
OUT = ROOT / "experiments/out/polymarket_compare"
MAX_MIN, LO, HI = 20, 0.50, 0.90
STAT = {"football_player_receiving_yards": "receiving_yards", "football_player_receptions": "receiving_receptions",
        "football_player_rushing_yards": "rushing_yards", "football_player_touchdowns": "touchdowns",
        "football_player_passing_yards": "passing_yards", "football_player_passing_touchdowns": "passing_touchdowns",
        "football_player_passing_completions": "passing_completions", "football_player_passing_attempts": "passing_attempts",
        "football_player_rushing_attempts": "rushing_attempts", "football_player_interceptions_thrown": "passing_interceptions",
        "football_player_scrimmage_yards": "rushing+receiving_yards",
        "basketball_player_points": "points", "basketball_player_rebounds": "rebounds", "basketball_player_assists": "assists",
        "basketball_player_threes": "threePointersMade", "basketball_player_points_rebounds_assists": "points+rebounds+assists",
        "basketball_player_steals": "steals", "basketball_player_blocks": "blocks"}


def imp(o):
    o = np.asarray(o, float)
    return np.where(o < 0, -o / (-o + 100), 100 / (o + 100))


def fee(p, k):
    return p + k * p * (1 - p)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    return " ".join(w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv", "v"))


def ts(x):
    return pd.to_datetime(x, utc=True, format="mixed")


def depth(lg):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(DEPTH / lg / "*.gz")))], ignore_index=True)
    return d.drop_duplicates(["snapshot", "market"], keep="last").assign(s=lambda t: ts(t.snapshot))


def commits():
    out = []
    for p in range(1, 30):
        r = subprocess.run(["gh", "api", f"repos/rhyman7/prop-ladder/commits?path=docs/data.json&since=2026-12-01T00:00:00Z&until=2026-12-30T11:45:00Z&per_page=100&page={p}",
                            "--jq", '.[]|"\\(.sha) \\(.commit.committer.date)"'], capture_output=True, text=True, check=True).stdout.split("\n")
        r = [x.split() for x in r if x]
        out += r
        if len(r) < 100:
            break
    c = pd.DataFrame(out, columns=["sha", "t"])
    return c.assign(t=ts(c.t)).sort_values("t")


def near(c, s):
    m = (c.t - s).dt.total_seconds() / 60
    return list(c.sha[(m > -25) & (m < 45)])      # a save trails the price time


def fetch(d):
    d.mkdir(parents=True, exist_ok=True)
    c = commits()
    c.to_csv(d / "commits.csv", index=False)
    need = {x for lg in ("nfl", "nba") for s in depth(lg).s.unique() for x in near(c, s)}

    def one(s):
        p = d / f"{s}.json"
        if p.exists() and p.stat().st_size > 1000:
            return 1
        r = subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github.raw", f"repos/rhyman7/prop-ladder/contents/docs/data.json?ref={s}"], capture_output=True)
        if r.returncode == 0:
            p.write_bytes(r.stdout)
        return int(r.returncode == 0)
    with cf.ThreadPoolExecutor(6) as ex:
        print(len(need), "wanted,", sum(ex.map(one, sorted(need))), "saved")


def ratio(num, den, g):
    """sum(num)/sum(den) and its standard error, clustered by game."""
    t = pd.DataFrame({"n": np.asarray(num, float), "d": np.asarray(den, float), "g": np.asarray(g)}).groupby("g").sum()
    if t.d.sum() == 0:
        return None, None
    r, k = t.n.sum() / t.d.sum(), len(t)
    se = np.sqrt(((t.n - r * t.d) ** 2).sum() * k / max(k - 1, 1)) / t.d.sum()
    return float(r), float(se)


def score(c, pm="pm"):
    if not len(c):
        return {"cells": 0}
    best = (c[pm] < c.mine - 1e-9)
    s, se = ratio(best, np.ones(len(c)), c.game)
    gain = (c.mine - c[pm]).where(best)
    m, mse = ratio(gain.fillna(0), best, c.game)
    return {"cells": int(len(c)), "games": int(c.game.nunique()), "pm_best_%": round(100 * s, 2), "se": round(100 * se, 2),
            "gain_cents_when_best": None if m is None else round(100 * m, 2), "gain_se": None if m is None else round(100 * mse, 2)}


def ladder(d, sport, shas, s, cache):
    """{(player, stat): (minutes off, prop)} from the saved versions nearest s."""
    out = {}
    for h in shas:
        if h not in cache:
            j = json.loads((d / f"{h}.json").read_text())
            cache[h] = [(p["sport"], norm(p["player"]), p["stat"], ts(p.get("asOf") or j["pulledAt"]), ts(p["start"]), p) for p in j["props"] if p["sport"] in ("NFL", "NBA")]
        for sp, n, st, a, start, p in cache[h]:
            off = abs((a - s).total_seconds()) / 60
            if sp == sport and off <= MAX_MIN and start > s and ((n, st) not in out or off < out[(n, st)][0]):
                out[(n, st)] = (off, p)
    return out


def props(lg, d):
    sport, D, c = lg.upper(), depth(lg), pd.read_csv(d / "commits.csv")
    c["t"] = ts(c.t)
    L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(PRICES / lg / "*.gz")))], ignore_index=True)
    L = L[L.type.isin(STAT) & L.player.notna()].assign(s=lambda t: ts(t.snapshot), st=lambda t: ts(t.start)).sort_values("s")
    D = D[D.type.isin(STAT)]
    acc, rows, cache = defaultdict(int), [], {}
    for s, dd in D.groupby("s"):
        acc["snapshots"] += 1
        lad = ladder(d, sport, near(c, s), s, cache)
        for h in [h for h in cache if h not in set(near(c, s + pd.Timedelta(hours=1)) + near(c, s))]:
            del cache[h]
        if not lad:
            continue
        acc["snapshots_with_ladder"] += 1
        listed = L[(L.s <= s + pd.Timedelta(minutes=5)) & (L.st > s) & (L.st <= s + pd.Timedelta(hours=24))].groupby("market_slug").tail(1)
        dx = dd.set_index("market")
        for m in listed.itertuples():
            acc["listed_props"] += 1
            hit = lad.get((norm(m.player), STAT[m.type]))
            if hit is None:
                acc["no_ladder_prop"] += 1
                continue
            r = next((r for r in hit[1]["rungs"] if abs(r["l"] - (m.line - 0.5)) < 1e-6), None)
            if r is None:
                acc["no_such_rung"] += 1
                continue
            acc["matched_rungs"] += 1
            q = dx.loc[m.market_slug] if m.market_slug in dx.index else None
            for side, k, y in (("over", "o", "yes"), ("under", "u", "no")):
                b = {x: float(imp(r[f])) for x, f in (("dk", "dk" + k), ("fd", "fd" + k), ("ka", "ka" + k)) if r.get(f) is not None}
                if not b:
                    acc["side_no_price_at_my_books"] += 1
                    continue
                mine = min(b.values())
                if not LO <= mine <= HI:
                    acc["side_outside_cost_range"] += 1
                    continue
                fill = None if q is None else q[f"{y}_cost_10"]
                why = "no_depth_row" if q is None else ("no_10_fill" if pd.isna(fill) else "filled")
                acc["cell_" + why] += 1
                rows.append({"s": s, "off": hit[0], "game": m.event_slug, "stat": STAT[m.type], "side": side, "line": m.line, "dk": b.get("dk"), "fd": b.get("fd"),
                             "ka": b.get("ka"), "mine": mine, "raw": np.inf if why != "filled" else float(fill), "why": why, "true": r["po"] if k == "o" else r["pu"]})
    c = pd.DataFrame(rows)
    for n, k in (("pm", .11), ("pm095", .095), ("pm0", 0.0)):
        c[n] = np.where(np.isfinite(c.raw), fee(c.raw.where(np.isfinite(c.raw), 0.5), k), np.inf)
    j = score(c)
    out = {"judged": j, "share_mark": bool(j["pm_best_%"] >= 20), "gain_mark": bool((j["gain_cents_when_best"] or 0) >= 1.0)}
    out["passes"] = out["share_mark"] and out["gain_mark"]
    out["too_close"] = bool(abs(j["pm_best_%"] - 20) <= j["se"] or abs((j["gain_cents_when_best"] or 0) - 1) <= (j["gain_se"] or 0))
    bk = c[["dk", "fd", "ka"]].notna().sum(axis=1)
    out["reported"] = {
        "within_10_min": score(c[c.off <= 10]), "only_cells_with_a_fill": score(c[c.why == "filled"]), "dk_and_fd_both_price": score(c[c.dk.notna() & c.fd.notna()]),
        "kalshi_prices_it": score(c[c.ka.notna()]), "kalshi_does_not": score(c[c.ka.isna()]),
        "fee_0.095": score(c, "pm095"), "fee_0": score(c, "pm0"),
        "by_side": {k: score(g) for k, g in c.groupby("side")}, "by_books": {int(k): score(g) for k, g in c.groupby(bk)}, "by_stat": {k: score(g) for k, g in c.groupby("stat")},
        "by_cost": {k: score(c[(c.mine >= a) & (c.mine < b)]) for k, a, b in (("0.50-0.60", .5, .6), ("0.60-0.75", .6, .75), ("0.75-0.90", .75, .9001))}}
    # Added after the first results were seen (reported only): Kalshi's prop price has no size check, so how much
    # of the answer rests on it? The same cells with Kalshi 1c or 2c dearer, and with Kalshi left out.
    for n, extra in (("kalshi_1c_worse", .01), ("kalshi_2c_worse", .02), ("kalshi_left_out", np.inf)):
        x = c.assign(mine=c[["dk", "fd"]].assign(k=c.ka + extra).replace(np.inf, np.nan).min(axis=1))
        out["reported"][n] = score(x[x.mine.notna()])
    g = (c.mine - c.pm)[c.pm < c.mine - 1e-9]
    out["reported"]["median_gain_cents_when_best"] = round(100 * float(g.median()), 2)
    a = c[["dk", "fd", "ka", "pm"]].fillna(np.inf)
    lo = a.min(axis=1)
    out["reported"]["share_strictly_or_tied_lowest_%"] = {x: round(100 * float((a[x] <= lo + 1e-9).mean()), 1) for x in a}
    out["reported"]["average_cost_minus_best_of_mine_cents"] = round(100 * float((c.pm - c.mine)[np.isfinite(c.pm)].mean()), 2)
    b = c.pm < c.mine - 1e-9
    out["reported"]["under_ladder_true_%"] = {"pm_when_best": round(100 * float((c.pm < c.true)[b].mean()), 1), "best_of_mine_same_cells": round(100 * float((c.mine < c.true)[b].mean()), 1),
                                             "best_of_mine_all_cells": round(100 * float((c.mine < c.true).mean()), 1), "best_of_all_four_all_cells": round(100 * float((np.minimum(c.mine, c.pm) < c.true).mean()), 1)}
    out["accounting"] = dict(acc)
    return out


# ---- game lines (reported only) ---------------------------------------------------------------------
def pm_lines(lg):
    """One row per contract side: event, kind, team (the side that wins/covers) or over/under, line, $10 fill."""
    D = depth(lg)
    D = D[D.type.str.contains("full_game_(?:winner|spread|total)$", regex=True) & ~D.type.str.contains("points_full_game")]   # not team points
    name = {}
    for r in D[D.type.str.endswith("spread")].drop_duplicates(["event", "title"]).itertuples():
        name.setdefault(r.event, {})[0 if r.line < 0 else 1] = norm(r.title.split(" wins by")[0])
    out = []
    for r in D.itertuples():
        t = name.get(r.event, {})
        if len(t) < 2:
            continue
        k = r.type.rsplit("_", 1)[1]
        if k == "total":
            a, b = ("total", "over", r.line), ("total", "under", r.line)
        elif k == "winner":
            a, b = ("ml", t[0], 0.0), ("ml", t[1], 0.0)
        else:
            # Yes is always the first team at the signed line. On a + line the title names the other team
            # ("B wins by over 9.5" = No): the Yes price rises with the line in every league.
            a, b = ("spread", t[0], r.line), ("spread", t[1], -r.line)
        for (kind, side, ln), p in ((a, r.yes_cost_10), (b, r.no_cost_10)):
            out.append((r.s, r.event, kind, side, ln, p, t[0], t[1]))
    return pd.DataFrame(out, columns=["s", "event", "kind", "side", "line", "raw", "t0", "t1"])


def same(a, b):
    return a == b or a.startswith(b + " ") or b.startswith(a + " ")


def main_lines(lg):
    P = pm_lines(lg)
    f = ROOT / ("data/market/nfl_2026-12.csv" if lg == "nfl" else "data/market/cfb_2026-12.csv")
    M = pd.read_csv(f, low_memory=False)
    M = M[M.book.isin(["draftkings", "fanduel", "kalshi"]) & M.market.isin(["h2h", "spreads", "totals"])].copy()
    M["s"], M["ko"] = ts(M.snapshot), ts(M.commence)
    M["h"], M["a"] = M.home_name.map(norm), M.away_name.map(norm)
    M["cost"] = imp(M.price)
    M.loc[M.book == "kalshi", "cost"] = fee(M.cost, 0.07)
    M["kind"] = M.market.map({"h2h": "ml", "spreads": "spread", "totals": "total"})
    rows, un, ev = [], 0, P.drop_duplicates("event")
    g = M.drop_duplicates("event_id")
    for e in ev.itertuples():
        day = pd.Timestamp(e.event[-10:], tz="America/New_York")
        k = g[((g.ko.dt.tz_convert("America/New_York").dt.normalize() - day).abs() <= pd.Timedelta(hours=1)) &
              np.array([(same(h, e.t0) and same(a, e.t1)) or (same(h, e.t1) and same(a, e.t0)) for h, a in zip(g.h, g.a)])]
        if len(k) != 1:
            un += 1
            continue
        k = k.iloc[0]
        x = M[M.event_id == k.event_id]
        for s, p in P[P.event == e.event].groupby("s"):
            if s >= k.ko:
                continue
            y = x[(x.s - s).abs() <= pd.Timedelta(minutes=MAX_MIN)]
            if not len(y):
                continue
            y = y[(y.s - s).abs() == (y.s - s).abs().min()]
            for r in p.itertuples():
                team = r.side if r.kind == "total" else ("home" if same(k.h, r.side) and not (same(k.a, r.side) and len(k.a) > len(k.h)) else "away")
                z = y[(y.kind == r.kind) & (y.side == team) & ((r.kind == "ml") | (y.line == r.line))]
                if len(z) and .1 <= z.cost.min() <= .9:
                    rows.append({"game": e.event, "kind": r.kind, "mine": z.cost.min(), "pm": np.inf if pd.isna(r.raw) else fee(r.raw, .11)})
    c = pd.DataFrame(rows, columns=["game", "kind", "mine", "pm"])
    return {"all": score(c), "by_kind": {k: score(v) for k, v in c.groupby("kind")}, "pm_games": len(ev), "pm_games_unmatched": un}


def alternates(lg, kd):
    P = pm_lines(lg)
    K = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(kd / "exchange_depth/kalshi" / lg / "*.gz")))], ignore_index=True)
    K = K.assign(s=ts(K.snapshot), g=K.event.str.split("-", n=1).str[1])
    K = K[~K.type.str.contains("GAME$")]
    names = {}
    for r in K[K.type.str.contains("SPREAD")].drop_duplicates(["g", "title"]).itertuples():
        names.setdefault(r.g, set()).add(norm(r.title.split(" wins by")[0]))
    kg = {g: n for g, n in names.items() if len(n) == 2}
    day = {g: pd.to_datetime(g[:7], format="%y%b%d") for g in kg}
    pre = lambda a, b: a.startswith(b) or b.startswith(a)
    rows, un, ev = [], 0, P.drop_duplicates("event")
    ks = {g: v for g, v in K.groupby("g")}
    for e in ev.itertuples():
        d, hit = pd.Timestamp(e.event[-10:]), []
        for g, n in kg.items():
            if day[g] == d:
                a, b = sorted(n)
                for x, y in ((a, b), (b, a)):
                    if pre(x, e.t0) and pre(y, e.t1):
                        hit.append((g, x, y))
        if len({h[0] for h in hit}) > 1:
            hit = [h for h in hit if h[1] == e.t0 and h[2] == e.t1]
        if len(hit) != 1:
            un += 1
            continue
        g, n0, n1 = hit[0]
        x = ks[g]
        for s, p in P[(P.event == e.event) & (P.kind != "ml")].groupby("s"):
            y = x[(x.s - s).abs() <= pd.Timedelta(minutes=MAX_MIN)]
            if not len(y):
                continue
            y = y[(y.s - s).abs() == (y.s - s).abs().min()]
            q = {}
            for r in y.itertuples():
                if "TOTAL" in r.type:
                    q[("total", "over", r.line)], q[("total", "under", r.line)] = r.yes_cost_10, r.no_cost_10
                else:
                    f = norm(r.title.split(" wins by")[0])
                    f, o = (e.t0, e.t1) if f == n0 else (e.t1, e.t0)
                    q[("spread", f, -abs(r.line))], q[("spread", o, abs(r.line))] = r.yes_cost_10, r.no_cost_10
            for r in p.itertuples():
                k = q.get((r.kind, r.side, r.line))
                if k is not None and not pd.isna(k) and .1 <= fee(k, .07) <= .9:
                    rows.append({"game": e.event, "kind": r.kind, "mine": fee(k, .07), "pm": np.inf if pd.isna(r.raw) else fee(r.raw, .11)})
    c = pd.DataFrame(rows, columns=["game", "kind", "mine", "pm"])
    return {"all": score(c), "by_kind": {k: score(v) for k, v in c.groupby("kind")}, "pm_games": len(ev), "pm_games_unmatched": un}


def kalshi_fill(kd):
    """The football boards' flagged Kalshi bets since Dec 1 against the depth row nearest the flag (within an hour)."""
    out, n = [], defaultdict(int)
    for lg, f in (("nfl", "data/ledger.csv"), ("cfb", "data/cfb/ledger.csv")):
        B = pd.read_csv(ROOT / f)
        B = B[(B.book == "kalshi") & (B.flagged_at >= "2026-12-01") & B.market.isin(["Spread", "Total", "Moneyline"])]
        K = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(str(kd / "exchange_depth/kalshi" / lg / "*.gz")))], ignore_index=True)
        K = K.assign(s=ts(K.snapshot), g=K.event.str.split("-", n=1).str[1])
        for b in B.itertuples():
            n["flagged"] += 1
            t = ts(b.flagged_at)
            aw, hm = b.game_id.split("_")[2:4]
            day = ts(b.kickoff).tz_convert("America/New_York").strftime("%y%b%d").upper()
            x = K[(K.g == day + aw + hm) & ((K.s - t).abs() <= pd.Timedelta(hours=1))]
            if not len(x):
                n["no_depth_within_an_hour"] += 1       # the log covers the last 24 hours before a game only
                continue
            x = x[(x.s - t).abs() == (x.s - t).abs().min()]
            tm, op = (hm, aw) if b.side == "home" else (aw, hm)
            tail = x.market.str.rsplit("-", n=1).str[1]
            if b.market == "Moneyline":
                r, y = x[x.type.str.contains("GAME") & (tail == tm)], "yes"
            elif b.market == "Total":
                r, y = x[x.type.str.contains("TOTAL") & (x.line == b.line)], "yes" if b.side == "over" else "no"
            else:
                h = b.line if b.side == "home" else -b.line            # ledger line: + = home favoured
                lay = h > 0
                r, y = x[x.type.str.contains("SPREAD") & (x.line == abs(b.line)) & (tail.str.replace(r"\d+$", "", regex=True) == (tm if lay else op))], "yes" if lay else "no"
            if len(r) != 1:
                n["line_not_in_depth"] += 1
                continue
            r = r.iloc[0]
            n["matched"] += 1
            fill = r[f"{y}_cost_10"]
            n["had_a_10_fill"] += int(pd.notna(fill))
            if pd.notna(fill):
                gap = float(fill) - float(imp(b.odds))
                n["filled_at_or_better_than_flagged"] += int(gap <= 0.005)
                out.append(gap)
    return {**n, "average_fill_minus_flagged_cents": round(100 * float(np.mean(out)), 2) if out else None}


def analyze(d, kd):
    r = {"props": {lg: props(lg, d) for lg in ("nfl", "nba")}}
    r["main_lines_vs_dk_fd_kalshi"] = {lg: main_lines(lg) for lg in ("nfl", "cfb")}
    r["all_spreads_and_totals_vs_kalshi_only"] = {lg: alternates(lg, kd) for lg in ("nfl", "cfb", "nba", "cbb")}
    r["kalshi_fill_check"] = kalshi_fill(kd)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(Path(sys.argv[2]))
    else:
        analyze(Path(sys.argv[2]), Path(sys.argv[3]))
