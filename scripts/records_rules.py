"""What scripts/records_check.py checks in this repo (football boards). A new append-only log or
results file gets a line in RECORDS in the same pull request, and a line in CHECKS if it is graded."""
from __future__ import annotations

import datetime as dt
import json
import math
from itertools import combinations

LATE = dt.timedelta(hours=3)          # a build that started before kickoff may push this long after


def _started(row: dict, now: dt.datetime) -> bool:
    k = row.get("kickoff") or ""
    return bool(k) and dt.datetime.fromisoformat(k.replace("Z", "+00:00")) + LATE < now


def _archive(d: dict, now: dt.datetime) -> dict:
    """A week's archive: a game's frozen forecast once it has kicked off, every grade once given, and its box
    score once whole (`full`; the college prop results are read from it, F34, Jan 2, 2027). College
    games marked `backfilled` (the replay of weeks before the board went live) were never shown before
    kickoff and are rebuilt by each full backtest, so only their grades are held."""
    out = {f"games {g}": v for g, v in (d.get("games") or {}).items() if _started(v, now) and not v.get("backfilled")}
    out.update({f"results {g}": v for g, v in (d.get("results") or {}).items()})
    out.update({f"box score {g}": (d.get("actuals") or {}).get(g) for g in d.get("full") or []})
    return out


def _put_back(old: dict, new: dict, now: dt.datetime) -> set:
    """Games postponed after their forecast was saved (the 2027 Rose Bowl, moved a day by a storm, stopped every
    college build on Jan 2): the saved kickoff has passed, but the new one is later and has not. The forecast
    stays the board's to refresh until the new kickoff. A graded game is never open again."""
    return {f"games {g}" for g, v in (old.get("games") or {}).items()
            if g not in (old.get("results") or {}) and (n := (new.get("games") or {}).get(g))
            and (n.get("kickoff") or "") > (v.get("kickoff") or "") and not _started(n, now)}


_archive.moved = _put_back


def _day_after(row: dict, now: dt.datetime) -> bool:
    """A college game's price file is rewritten at each snapshot until kickoff; a day later its last one, the
    close, is final (a day, so a game put back by the weather is never held too soon)."""
    k = row.get("commence") or ""
    return bool(k) and dt.datetime.fromisoformat(k.replace("Z", "+00:00")) + dt.timedelta(days=1) < now


# (glob, kind, rule). rule None: no row may ever change. Otherwise it says which rows are final.
RECORDS = [
    ("data/ledger.csv", "csv", None), ("data/ledger_*.csv", "csv", None),
    ("data/bestbets*.csv", "csv", None),
    ("data/cfb/ledger.csv", "csv", None), ("data/cfb/ledger_*.csv", "csv", None),
    ("data/cfb/bestbets*.csv", "csv", None),
    ("data/recommended/*.csv", "csv", None),
    ("data/parlays/*.csv", "csv", None),
    ("data/teasers/*.csv", "csv", None),
    ("data/ol_watch/*.csv", "csv", None),
    ("data/props/prop_log/*.csv", "csv", None), ("data/props/prop_log_*.csv", "csv", None),
    ("data/props/prop_results.csv", "csv", None), ("data/props/cfb_prop_log.csv", "csv", None),
    ("data/props/history_cfb_live/*.csv", "csv", _day_after),
    ("data/props/wind_tag_log.csv", "csv", None),
    ("data/forecast_log/*.csv", "csv", None),
    ("data/market/tt_close/*.csv", "csv", None), ("data/market/gaps.csv", "csv", None),
    ("data/wind_log.csv", "csv", None), ("data/cfb/wind_log.csv", "csv", None),
    ("data/shadow/*.csv", "csv", _started),              # a game's rows are replaced until kickoff
    ("docs/archive/2*.json", "json", _archive), ("docs/cfb/archive/2*.json", "json", _archive),
    ("data/corrections/*.json", "json", lambda d, now: d),
]


# ---- consistency --------------------------------------------------------------------------------

def _f(v):
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def _profit(odds: float) -> float:
    return odds / 100 if odds > 0 else 100 / -odds


def _wlp(d: float) -> str:
    return "P" if d == 0 else "W" if d > 0 else "L"


def _dups(rows, key, path):
    seen, out = set(), []
    for r in rows:
        if r[key] in seen:
            out.append(f"{path}: duplicate {key} {r[key]}")
        seen.add(r[key])
    return out


def _settle(p: dict, r: dict) -> str | None:
    """The result the row's own final score gives, None when the score can't say (first halves)."""
    hs, as_, line, mk = _f(r["home_score"]), _f(r["away_score"]), _f(p["line"]), p["market"]
    if hs is None or as_ is None or mk.startswith("1H "):
        return None
    if mk == "Team total":
        team, ou = p["side"].split("_")
        return _wlp((1 if ou == "over" else -1) * ((hs if team == "home" else as_) - line))
    s = 1 if p["side"] in ("home", "over") else -1
    if mk == "Spread":
        return _wlp(s * (hs - as_) + line)
    if mk == "Total":
        return _wlp(s * (hs + as_ - line))
    return _wlp(s * (hs - as_)) if mk == "Moneyline" else None


def _teaser(p: dict, scores: dict) -> str | None:
    out = []
    for leg in json.loads(p["legs"]):
        sc = scores.get(leg["game_id"])
        if sc is None:
            return None
        out.append(_wlp((sc[0] - sc[1]) * (1 if leg["side"] == "home" else -1) + float(leg["teased"])))
    return "L" if "L" in out else "P" if "P" in out else "W"


def graded(picks: str, results: str, odds: str, unique_picks: bool = True):
    """Picks against results: ids, units and grades. A Best Bets pick has one entry per change, and a
    result must fit one of them."""
    def check(t) -> list[str]:
        pk, rs = t.rows(picks), t.rows(results)
        out = _dups(rs, "row_id", results) + (_dups(pk, "row_id", picks) if unique_picks else [])
        by: dict = {}
        for p in pk:
            by.setdefault(p["row_id"], []).append(p)
        scores = {}
        for r in rs:
            hs, as_ = _f(r["home_score"]), _f(r["away_score"])
            if hs is not None and as_ is not None and r["row_id"] in by:
                scores[by[r["row_id"]][0]["game_id"]] = (hs, as_)
        for r in rs:
            rid, res, u = r["row_id"], r["result"], _f(r["units"])
            if rid not in by:
                out.append(f"{results}: result with no pick {rid}")
                continue
            if res not in ("W", "L", "P", "V") or u is None:
                out.append(f"{results}: unreadable grade {rid} ({res}, {r['units']})")
                continue
            fits = False
            for p in by[rid]:
                want = {"L": -1.0, "P": 0.0, "V": 0.0}.get(res)
                if want is None:
                    o = _f(p[odds])
                    want = None if o is None else _profit(o)
                truth = _teaser(p, scores) if p["market"] == "Teaser" else _settle(p, r)
                if want is not None and abs(want - u) < 0.00011 and truth in (None, res):
                    fits = True
                    break
            if not fits:
                out.append(f"{results}: grade doesn't fit the pick {rid} ({res}, {r['units']} units, score {r['home_score']}-{r['away_score']})")
        return out
    return check


def ids(picks: str, results: str, pick_key: str, result_key: str):
    def check(t) -> list[str]:
        have = {r[pick_key] for r in t.rows(picks)}
        rs = t.rows(results)
        return _dups(rs, result_key, results) + [f"{results}: result with no pick {r[result_key]}" for r in rs if r[result_key] not in have]
    return check


def discovery(led: str, path: str):
    return ids(led, path, "row_id", "row_id")


def parlays(league: str):
    log, res = f"data/parlays/{league}_log.csv", f"data/parlays/{league}_results.csv"

    def check(t) -> list[str]:
        out = ids(log, res, "key", "key")(t)
        by = {r["key"]: r for r in t.rows(log)}
        for r in t.rows(res):
            p = by.get(r["key"])
            if p is None:
                continue
            legs = json.loads(p["legs"])
            w, l, v, u = int(float(r["legs_won"])), int(float(r["legs_lost"])), int(float(r["legs_void"])), _f(r["units"])
            want = "L" if l else "W" if w else "P"
            ok = w + l + v == len(legs) and r["result"] == want
            if ok and want == "W":
                # the legs that won aren't named, so any set of that size may give the units
                ok = any(abs(math.prod(1 + _profit(float(x["price"])) for x in c) - 1 - u) < 0.00011 for c in combinations(legs, w))
            elif ok:
                ok = u == (-1.0 if want == "L" else 0.0)
            if not ok:
                out.append(f"{res}: grade doesn't fit the legs {r['key'][:120]} ({r['result']}, {r['units']} units)")
        return out
    return check


def teasers(t) -> list[str]:
    log, res = "data/teasers/nfl_log.csv", "data/teasers/nfl_results.csv"
    have = {f"{r['game_id']}|{r['side']}" for r in t.rows(log)}
    rs = t.rows(res)
    out = _dups(rs, "key", res) + [f"{res}: result with no pick {r['key']}" for r in rs if r["key"] not in have]
    for r in rs:
        for line, col in (("line", "result"), ("dk_line", "result_dk"), ("fd_line", "result_fd"), ("bet_line", "result_bet")):
            x = _f(r[line])
            if x is not None and r[col] and r[col] != _wlp(_f(r["margin"]) + x + 6):          # graded at the six-point teased number
                out.append(f"{res}: {col} doesn't fit the score {r['key']}")
    return out


def teaser_prices(t) -> list[str]:
    """The real teaser prices (nflmodel/teaserprices.py): a published teaser, a book Ryan uses, a price in range."""
    f = "data/teasers/nfl_prices.csv"
    have = {"price_check"} | {r["row_id"] for r in t.rows("data/recommended/nfl_picks.csv") if r["track"] == "nfl_wong_teaser"}   # price_check: a book's price, no teaser
    return [f"{f}: bad row {r['at']} {r['row_id']} {r['book']} {r['price']}" for r in t.rows(f)
            if r["row_id"] not in have or r["book"] not in ("draftkings", "fanduel") or not -200 <= (_f(r["price"]) or -999) <= 120]


def props(t) -> list[str]:
    res = "data/props/prop_results.csv"
    log = {}
    out = []
    for f in t.match("data/props/prop_log/*.csv"):
        for r in t.rows(f):
            if r["row_id"] in log:
                out.append(f"{f}: duplicate row_id {r['row_id']}")
            log[r["row_id"]] = (r["side"], r["line"], r["price"])
    rs = t.rows(res)
    out += _dups(rs, "row_id", res)
    for r in rs:
        p = log.get(r["row_id"])
        if p is None:
            out.append(f"{res}: result with no pick {r['row_id']}")
            continue
        u, y = _f(r["profit_flat"]), _f(r["actual"])
        if r["result"] == "void":
            ok = u == 0
        else:
            d = (1 if p[0] == "over" else -1) * (y - float(p[1])) if y is not None else None
            want = None if d is None else "push" if d == 0 else "win" if d > 0 else "loss"
            ok = r["result"] == want and abs(u - {"win": _profit(float(p[2])), "loss": -1.0, "push": 0.0}[want]) < 0.00011
        if not ok:
            out.append(f"{res}: grade doesn't fit the pick {r['row_id']} ({p[0]} {p[1]}, actual {r['actual']}, {r['result']}, {r['profit_flat']})")
    return out


def college_props(t) -> list[str]:
    """One logged row per game, player, market and line. College prop grades are not stored: the page works
    them out from this log, the game's box score and its closing prices, and all three are held in RECORDS."""
    f = "data/props/cfb_prop_log.csv"
    return _dups([{"line": "|".join((r["game_id"], r["player_id"], r["market"], r["line"]))} for r in t.rows(f)], "line", f)


CHECKS = [
    ("NFL ledger", graded("data/ledger.csv", "data/ledger_results.csv", "odds_net")),
    ("College ledger", graded("data/cfb/ledger.csv", "data/cfb/ledger_results.csv", "odds_net")),
    ("NFL ledger discovery", discovery("data/ledger.csv", "data/ledger_discovery.csv")),
    ("College ledger discovery", discovery("data/cfb/ledger.csv", "data/cfb/ledger_discovery.csv")),
    ("NFL Best Bets record", graded("data/bestbets.csv", "data/bestbets_results.csv", "odds_net", False)),
    ("NFL Best Bets, first appearance", graded("data/bestbets.csv", "data/bestbets_first_results.csv", "odds_net", False)),
    ("College Best Bets record", graded("data/cfb/bestbets.csv", "data/cfb/bestbets_results.csv", "odds_net", False)),
    ("College Best Bets, first appearance", graded("data/cfb/bestbets.csv", "data/cfb/bestbets_first_results.csv", "odds_net", False)),
    ("NFL Recommended picks", graded("data/recommended/nfl_picks.csv", "data/recommended/nfl_results.csv", "odds")),
    ("College Recommended picks", graded("data/recommended/cfb_picks.csv", "data/recommended/cfb_results.csv", "odds")),
    ("NFL parlays", parlays("nfl")), ("College parlays", parlays("cfb")),
    ("NFL same-game pairs", ids("data/parlays/nfl_sgp_log.csv", "data/parlays/nfl_sgp_results.csv", "key", "key")),
    ("College same-game pairs", ids("data/parlays/cfb_sgp_log.csv", "data/parlays/cfb_sgp_results.csv", "key", "key")),
    ("NFL teaser sides", teasers),
    ("NFL teaser prices", teaser_prices),
    ("NFL prop log", props),
    ("College prop log", college_props),
]


# ---- flags: right, but incomplete (Outstanding tracker F34, Jan 2, 2027) ----------------------------
# A blank closing price passed every check, and 43 graded derivative bets sat with none before anyone saw it.
# A flag is (time graded, text): a warning in the run that adds it, and one phone alert from the Watchdog.
# It never stops a push.

NO_CLOSE = ("Teaser", "Team total")   # no closing price by design: team totals and first halves (F23), and teasers


def no_close(results: str, picks: str):
    """Graded bets with no closing line value, one flag per file and grading run."""
    def flag(t) -> list[tuple[str, str]]:
        market = {r["row_id"]: r["market"] for r in t.rows(picks)}
        by: dict = {}
        for r in t.rows(results):
            m = market.get(r["row_id"], "")
            if not r["clv"] and r["result"] != "V" and m not in NO_CLOSE and not m.startswith("1H "):
                by.setdefault(r["graded_at"], []).append(r["row_id"])
        return [(at, f"{len(x)} graded {at} UTC with no closing price, e.g. {x[0]}") for at, x in sorted(by.items())]
    return flag


PROP_GAP = 0.25   # a normal NFL game leaves under 6% of its graded props without a close (Weeks 14-17, 2026); a missed snapshot, all


def props_no_close(t) -> list[tuple[str, str]]:
    """NFL games whose props were graded with no closing snapshot."""
    game = {r["row_id"]: r["game_id"] for f in t.match("data/props/prop_log/*.csv") for r in t.rows(f)}
    by: dict = {}
    for r in t.rows("data/props/prop_results.csv"):
        if r["result"] != "void" and r["row_id"] in game:
            x = by.setdefault(game[r["row_id"]], ["", 0, 0])
            x[0], x[1], x[2] = max(x[0], r["graded"]), x[1] + 1, x[2] + (not r["close_price"])
    return [(at, f"{g}: {miss} of {n} graded props have no closing price") for g, (at, n, miss) in sorted(by.items()) if miss > PROP_GAP * n]


FLAGS = [
    ("NFL ledger", no_close("data/ledger_results.csv", "data/ledger.csv")),
    ("College ledger", no_close("data/cfb/ledger_results.csv", "data/cfb/ledger.csv")),
    ("NFL Best Bets", no_close("data/bestbets_results.csv", "data/bestbets.csv")),
    ("College Best Bets", no_close("data/cfb/bestbets_results.csv", "data/cfb/bestbets.csv")),
    ("NFL Recommended picks", no_close("data/recommended/nfl_results.csv", "data/recommended/nfl_picks.csv")),
    ("College Recommended picks", no_close("data/recommended/cfb_results.csv", "data/recommended/cfb_picks.csv")),
    ("NFL props", props_no_close),
]
