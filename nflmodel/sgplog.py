"""Same-game pairs: a record of the Parlays page's same-game links (fix B5, Dec 4, 2026).

The Parlays record (parlaylog.py) logs only different-game parlays, so the page's same-game
links (a quarterback's yards with his receivers', both quarterbacks, a side with the total, a
player's prop with his team covering) had no live record. This logs, each week, the same-game
pairs the fitted link lifts most, as **record-only rows: no stake, no units**, with
both legs, the joint chance the page prices, and the result, so the links can be graded.

Which pairs. Every time the leg files are written, for this week's games still to kick off:
the pool is the record's own (legs with a DraftKings or FanDuel price, chance 35-95%); every
pair of two legs from one game that the books allow and that has a fitted link is priced the
way the page prices it (site/parlays.html jointGroup for two legs: pairRho, bothWin, tdNested);
and for each game and each kind of link the pair the link makes likeliest relative to the two
legs' product (largest joint / product, joint above product and at least 10%: the stacks a
same-game parlay is built from, not a near-contradiction no one would play) is logged:

  gg    a side with the game's total          gl    a player's prop with a side or the total
  self  two of one player's props             team  two teammates' props
  opp   props of players on opposite teams

so one row per game and kind (key sgp|<game>|<kind>), the first time it appears, never
rewritten (data/parlays/<league>_sgp_log.csv). `qb` marks a pair with a quarterback in it.

Grading (data/parlays/<league>_sgp_results.csv), from the board's frozen weekly archive with
parlaylog.leg_result: W when both legs win, L when either loses, P when a leg pushes or is void
(a void pair says nothing about the link and stays out of the summary). The summary in
docs/parlays/record_<league>.json ("sgp") sets, per kind, how often both legs won against the
joint chance priced and against the plain product of the two legs: the link is earning its place
when "both won" sits nearer the joint chance than the product. Nothing on the page reads it yet.

Since fix H10 (Dec 14, 2026) `chance` and `product` (and the `_v` pair) are logged on the graded
footing, P(both win | not a push), so a pair with a whole-number spread or total is compared like
with like (`graded`); legs carry their push chance `h`. The pair is still chosen on the page's own
chance (`joint`). Three rows logged before (NFL CIN_CLE gg, SF_NYG gl week 13; college ILL_UNC gg)
counted a push as a win and stored no `h`; they are left as logged (append-only).
"""
from __future__ import annotations

import datetime as dt
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import bowls, config as C
from . import parlaylog as PL

DIR = C.DATA / "parlays"
KINDS = ("gg", "gl", "self", "team", "opp")
COLS = ["logged_at", "league", "season", "week", "kind", "qb", "key", "game", "ko", "rho", "nested",
        "chance", "product", "chance_v", "product_v", "legs"]
RCOLS = ["key", "league", "kind", "graded_at", "result", "leg_results"]
P_MIN = 0.10            # a pair's joint chance at least this: what a same-game suggestion could be


# --------------------------------------------------------------------------
# The page's pricing of two legs from one game (site/parlays.html), ported line for line
# --------------------------------------------------------------------------

def _phi_inv(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239]
    b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572]
    c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783]
    d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416]
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > 1 - pl:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def both_win(pa: float, pb: float, rho: float) -> float:
    """P(both win), Gaussian copula with latent correlation rho (the page's bothWin)."""
    if not rho:
        return pa * pb
    h, k = _phi_inv(pa), _phi_inv(pb)
    n, s = 24, 0.0
    for i in range(n + 1):
        r = rho * i / n
        w = 1 if i in (0, n) else (4 if i % 2 else 2)
        q = 1 - r * r
        s += w * math.exp(-(h * h - 2 * r * h * k + k * k) / (2 * q)) / math.sqrt(q)
    return min(max(pa * pb + (rho / n / 3) * s / (2 * math.pi), 0.0), min(pa, pb))


def _bucket(s) -> str:
    s = abs(s or 0)
    return "0-3" if s <= 3 else "3.5-7" if s <= 7 else "7.5+"


def _cfb_bucket(s) -> str:
    s = abs(s or 0)
    return "0-3" if s <= 3 else "3.5-7" if s <= 7 else "7.5-13" if s <= 13 else "13.5-20.5" if s <= 20.5 else "21+"


def _role(l: dict):
    return (l.get("c") or {}).get("r")


def pair_rho(a: dict, b: dict, games: dict, corr: dict, league: str):
    """(kind, rho, known), or None when the books would not allow the pair (the page's pairRho)."""
    cg, cp = corr.get("game") or {}, corr.get("props") or {}
    ga, gb = a["m"] != "prop", b["m"] != "prop"
    if ga and gb:
        if (a["m"] == "total") == (b["m"] == "total"):
            return None
        sd, tt = (b, a) if a["m"] == "total" else (a, b)
        g = games.get(a["g"]) or {}
        fav = g.get("home") if (g.get("spread") or 0) >= 0 else g.get("away")
        r = cg.get(f"gg|fav|over|{_cfb_bucket(g.get('spread'))}") if league == "cfb" else None
        if r is None:
            r = cg.get(f"gg|fav|over|{_bucket(g.get('spread'))}")
        if r is None:
            return ("gg", 0.0, False)
        if (sd.get("c") or {}).get("tm") != fav:
            r = -r
        if (tt.get("c") or {}).get("k") == "under":
            r = -r
        return ("gg", r, True)
    if not ga and not gb:
        pa, pb = (a.get("c") or {}).get("p"), (b.get("c") or {}).get("p")
        if pa == pb and a.get("s") == b.get("s"):
            return None
        kind = "self" if pa == pb else ("team" if a.get("tm") == b.get("tm") else "opp")
        if kind != "self" and (not _role(a) or not _role(b)):
            return (kind, 0.0, False)
        if kind == "self":
            key = "self|" + "|".join(sorted([a["s"], b["s"]]))
        else:
            key = kind + "|" + "|".join(sorted([f"{a['s']}@{_role(a)}", f"{b['s']}@{_role(b)}"]))
        r = cp.get(key)
        if r is None:
            return (kind, 0.0, False)
        if (a.get("d") == "under") != (b.get("d") == "under"):
            r = -r
        return (kind, r, True)
    p, gl = (b, a) if ga else (a, b)
    if not _role(p):
        return ("gl", 0.0, False)
    what = "over" if gl["m"] == "total" else "cover"
    r = cg.get(f"gl|{p['s']}@{_role(p)}|{what}")
    if r is None:
        return ("gl", 0.0, False)
    if what == "cover" and (gl.get("c") or {}).get("tm") != p.get("tm"):
        r = -r
    if (gl.get("c") or {}).get("k") == "under":
        r = -r
    if p.get("d") == "under":
        r = -r
    return ("gl", r, True)


def td_nested(a: dict, b: dict, corr: dict, w: str = "w"):
    """A QB's TD passes over L with a teammate's anytime TD: the page's tdNested, or None."""
    T = corr.get("td")
    if not T or a["m"] != "prop" or b["m"] != "prop" or a.get("tm") != b.get("tm"):
        return None
    qb = a if a.get("s") == "pass_td" else b if b.get("s") == "pass_td" else None
    if qb is None:
        return None
    rc = b if qb is a else a
    if rc.get("s") != "anytime_td" or qb.get("d") != "over" or rc.get("d") != "over" or _role(qb) != "QB":
        return None
    L = min((0.5, 1.5, 2.5), key=lambda x: abs(x - float(qb["L"])))
    ab = T.get(f"{_role(rc)}|{L}")
    if not ab:
        return None
    pq = min(max(qb[w] + (qb.get("h") or 0), 1e-4), 1 - 1e-4)
    z = math.log(pq / (1 - pq))
    q = 1 / (1 + math.exp(-(ab[0] + ab[1] * z)))
    return min(rc[w] * q, rc[w], pq)


def joint(a: dict, b: dict, rho: float, corr: dict, w: str = "w") -> tuple[float, float, bool]:
    """(joint chance, product, nested) for two legs on chance field w ('w' or 'wv'), as jointGroup."""
    wa, wb = a[w] + (a.get("h") or 0), b[w] + (b.get("h") or 0)
    nest = td_nested(a, b, corr, w)
    r = max(-0.9, min(0.95, rho))
    p = nest if nest is not None else both_win(wa, wb, r)
    return p, wa * wb, nest is not None


def graded(a: dict, b: dict, rho: float, corr: dict, w: str = "w") -> tuple[float, float]:
    """(joint chance, product) on the footing the pair is graded on: both legs win, given the pair
    is not set aside as a push (fix H10, Dec 14, 2026; review F-06). grade() calls a pair W only
    when both legs win and leaves out any pair with a push and no loss, so the chance compared with
    "both won" is P(both win) / (1 - P(a push and no loss)). `joint` (what the page shows) is the
    chance neither leg loses, which counted a push as a win. Without a push chance they are equal."""
    p_nl, prod_nl, _ = joint(a, b, rho, corr, w)
    if not ((a.get("h") or 0) or (b.get("h") or 0)):
        return p_nl, prod_nl
    p_w, prod_w, _ = joint({**a, "h": 0.0}, {**b, "h": 0.0}, rho, corr, w)
    return p_w / (1 - (p_nl - p_w)), prod_w / (1 - (prod_nl - prod_w))


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------

def _wv(l: dict) -> dict:
    return {**l, "wv": l.get("wv", l["w"])}


def _slim(l: dict) -> dict:
    out = {"g": l["g"], "m": l["m"], "lab": l["lab"], "L": l.get("L"), "d": l.get("d"), "s": l.get("s"),
           "tm": (l.get("c") or {}).get("tm") or l.get("tm"), "p": (l.get("c") or {}).get("p"), "k": (l.get("c") or {}).get("k"),
           "r": _role(l), "w": l["w"], "wv": l.get("wv", l["w"]), "h": l.get("h") or 0.0}
    for b in ("dk", "fd"):
        if (l.get("bk") or {}).get(b) is not None:
            out[b] = int(l["bk"][b])
    return out


def pairs(data: dict, league: str, now: dt.datetime) -> list[dict]:
    """This week's top pair per game and kind of link (see the module note)."""
    games, corr = data["games"], data.get("corr") or {}
    seen, by_game = set(), {}
    for c in PL.candidates(data, now):                      # one entry per leg and book: keep each leg once
        l = c["leg"]
        k = PL._leg_key(l)
        if k not in seen:
            seen.add(k)
            by_game.setdefault(l["g"], []).append((c, _wv(l)))
    best = {}
    for g, legs in by_game.items():
        for (ca, a), (cb, b) in itertools.combinations(legs, 2):
            pr = pair_rho(a, b, games, corr, league)
            if pr is None or not pr[2]:
                continue
            kind, rho, _ = pr
            p, prod, nest = joint(a, b, rho, corr)
            if p < P_MIN or p <= prod:                        # a pair the link makes likelier, and playable
                continue
            move = math.log(p / prod)
            if (g, kind) not in best or move > best[(g, kind)]["move"]:
                # logged on the footing the pair is graded on (H10): chosen on the page's chance above
                pg, prodg = graded(a, b, rho, corr)
                pv, prodv = graded(a, b, rho, corr, "wv")
                legs2 = sorted([a, b], key=PL._leg_key)
                best[(g, kind)] = {"move": move, "kind": kind, "game": g, "ko": ca["ko"], "week": ca["week"],
                                   "qb": int(_role(a) == "QB" or _role(b) == "QB"), "rho": round(rho, 4), "nested": int(nest),
                                   "chance": round(pg, 4), "product": round(prodg, 4), "chance_v": round(pv, 4),
                                   "product_v": round(prodv, 4), "legs": [_slim(x) for x in legs2]}
    return list(best.values())


def snapshot(data: dict, league: str, now: dt.datetime | None = None, root: Path = DIR) -> int:
    """Log this week's pairs whose game and kind are not in the log yet. Returns rows added."""
    now = now or dt.datetime.now(dt.timezone.utc)
    rows = pairs(data, league, now)
    if not rows:
        return 0
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{league}_sgp_log.csv"
    have = set(pd.read_csv(path, usecols=["key"])["key"]) if path.exists() else set()
    new = []
    for r in rows:
        key = f"sgp|{r['game']}|{r['kind']}"
        if key in have:
            continue
        new.append({**r, "key": key, "logged_at": now.strftime("%Y-%m-%d %H:%M"), "league": league, "season": data.get("season"),
                    "legs": json.dumps(r["legs"], separators=(",", ":"))})
    if not new:
        return 0
    pd.DataFrame(new)[COLS].to_csv(path, mode="a", header=not path.exists(), index=False)
    return len(new)


# --------------------------------------------------------------------------
# Grading and the summary
# --------------------------------------------------------------------------

def grade(league: str, now: dt.datetime | None = None, root: Path = DIR) -> int:
    now = now or dt.datetime.now(dt.timezone.utc)
    path, rpath = root / f"{league}_sgp_log.csv", root / f"{league}_sgp_results.csv"
    if not path.exists():
        return 0
    log = pd.read_csv(path)
    done = set(pd.read_csv(rpath, usecols=["key"])["key"]) if rpath.exists() else set()
    todo = log[~log["key"].isin(done)]
    settle = PL.settler(league, todo["season"].dropna().astype(int).unique()) if len(todo) else None
    cache, out = {}, []
    for r in todo.itertuples(index=False):
        if pd.isna(r.week) or pd.isna(r.season):
            continue
        k = (int(r.season), int(r.week))
        if k not in cache:
            cache[k] = PL._archive(league, *k)
        if not cache[k]:
            continue
        res = [PL.leg_result(l, cache[k], settle) for l in json.loads(r.legs)]
        if any(x is None for x in res):
            continue
        result = "L" if "L" in res else "P" if "P" in res else "W"
        out.append({"key": r.key, "league": league, "kind": r.kind, "graded_at": now.strftime("%Y-%m-%d %H:%M"),
                    "result": result, "leg_results": "".join(res)})
    if out:
        pd.DataFrame(out)[RCOLS].to_csv(rpath, mode="a", header=not rpath.exists(), index=False)
    return len(out)


def summary(league: str, root: Path = DIR) -> dict:
    """Per kind of link: both won against the joint chance priced and the legs' plain product."""
    path, rpath = root / f"{league}_sgp_log.csv", root / f"{league}_sgp_results.csv"
    if not path.exists():
        return {"kinds": {}, "pending": 0}
    log = pd.read_csv(path)
    res = pd.read_csv(rpath) if rpath.exists() else pd.DataFrame(columns=RCOLS)
    m = log.merge(res[["key", "result"]], on="key", how="left")
    # a same-game pair in a college bowl is left out (Ryan, Dec 20, 2026; nflmodel/bowls.py)
    if league == "cfb" and len(m):
        m = m[~m["game"].map(bowls.is_bowl_key)]

    def block(x):
        g = x[x["result"].isin(["W", "L"])]
        n = len(g)
        hit = (g["result"] == "W").astype(float)
        out = {"logged": int(len(x)), "graded": n, "void": int((x["result"] == "P").sum())}
        if n:
            out.update({"both_won": round(float(hit.mean()), 4),
                        "both_won_se": round(float(hit.std(ddof=1) / math.sqrt(n)), 4) if n > 1 else None,
                        "chance": round(float(g["chance"].mean()), 4), "product": round(float(g["product"].mean()), 4),
                        "chance_v": round(float(g["chance_v"].mean()), 4), "product_v": round(float(g["product_v"].mean()), 4),
                        # squared error of each pricing against what happened: lower is better
                        "brier_joint": round(float(((g["chance_v"] - hit) ** 2).mean()), 5),
                        "brier_product": round(float(((g["product_v"] - hit) ** 2).mean()), 5)})
        return out
    kinds = {k: block(m[m["kind"] == k]) for k in KINDS}
    kinds["qb"] = block(m[m["qb"] == 1])
    return {"note": "Record only, no stake (fix B5). Same-game pairs the fitted link lifts most, one per game and kind.",
            "kinds": kinds, "all": block(m), "pending": int(m["result"].isna().sum())}


def update(data: dict, league: str) -> dict:
    n_new = snapshot(data, league)
    n_graded = grade(league)
    s = summary(league)
    print(f"  same-game pairs {league}: {n_new} logged, {n_graded} graded, {s['pending']} waiting")
    return s
