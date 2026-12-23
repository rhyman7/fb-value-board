"""Pre-set test N5 (Dec 23, 2026): the NFL "market shrug" lead on its unread 2019-25 holdout.

    PFF_DATA_DIR=<pff-data clone> python experiments/market_shrug_holdout_n5.py --stage tuning
    PFF_DATA_DIR=<pff-data clone> python experiments/market_shrug_holdout_n5.py --stage holdout   (once)

Rule written before running (Project doc claude/plan-n5-market-shrug-holdout-2026-12-23.md). Lead: on
2014-18, when a starter was newly out and the line moved zero or away from that news between the opener
and the close, the news side beat the closing spread by 3.1 (1.05) points (market_shrug_test.py, Part 1).

Definitions as market_shrug_test.py: news points, news game (1.0+ either way), move (close minus
nfelo's opener, signed toward the news side). The bet is the news side at the closing spread, one a game.
Versions   A  the line moved zero or away      B  the line moved away
Measures   1 margin beyond the close toward the news side, tuning 2014-18, above 0
           2 return at the closing spread and price (-110 where none is stored), tuning, above 0
           3 as 1 on the holdout 2019-25, above 0 by 1 SE     4 as 2 on the holdout, above 0 by 1 SE
           5 return at the better of DraftKings/FanDuel just before kickoff (best line, then price),
             holdout 2020-25, above 0 by 1 SE
Rule: a version must be above 0 on 1 and 2; the higher measure 1 / SE is chosen; only its holdout is
read, once. Kept only if all 5 pass on 100+ bets each; anything else is a trade-off for Ryan or not
kept. 2026 and the followed games are reported, not judged. No props check: nothing here moves a
projection or a price. The bet is made at the close, so closing line value is about minus the vig by
construction and is not a measure.
The holdout stage refuses to run if its output exists (use --verify to check a second run is identical).
Writes experiments/out/market_shrug_holdout_n5_{tuning,holdout}.json: totals only, no player or PFF rows.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from nflmodel import model, odds as O  # noqa: E402
import market_shrug_test as M  # noqa: E402
import new_absences_test as N  # noqa: E402

TUNE, HOLD = (2014, 2018), (2019, 2025)
VERSIONS = {"A": lambda m: m <= 0, "B": lambda m: m < 0}
NAMES = {"A": "zero or away", "B": "away only"}
RETAIL = ("draftkings", "fanduel")
MIN_BETS = 100


def frame() -> tuple[pd.DataFrame, bool]:
    base, rows, R, avail, op, pff = N.frames()
    t, _ = N.team_counts(rows, R, avail)
    f = N.attach(base, t).merge(op[["game_id", "open_spread"]], on="game_id", how="left")
    df = M.raw_model(f, list(model.MARGIN_FEATS))
    df["news"] = df["per_starter"] * df["d_n_news"]
    df["side"] = np.sign(df["news"])
    df["move"] = (df["spread_line"] - df["open_spread"]) * df["side"]
    df["news_game"] = (df["news"].abs() >= M.NEWS_MIN) & df["open_spread"].notna() & df["spread_line"].notna() & df["played"]
    return df, pff


def profit(edge: np.ndarray, price: np.ndarray) -> np.ndarray:
    """Units won on 1 staked: edge is the margin beyond the line toward the bet's side."""
    dec = np.array([O.american_to_decimal(p) for p in price])
    return np.where(edge > 0, dec - 1, np.where(edge < 0, -1.0, 0.0))


def stat(x) -> dict:
    x = np.asarray(x, float)
    if len(x) < 2:
        return {"n": int(len(x))}
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    return {"n": int(len(x)), "mean": round(float(m), 4), "se": round(float(se), 4), "z": round(float(m / se), 2)}


def at_close(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["edge"] = g["side"] * (g["result"] - g["spread_line"])
    p = pd.Series(np.where(g["side"] > 0, g.get("home_spread_odds", np.nan), g.get("away_spread_odds", np.nan)), index=g.index).astype(float)
    g["priced"] = p.notna()
    g["ret"] = profit(g["edge"].to_numpy(), p.fillna(-110).to_numpy())
    return g


def summary(g: pd.DataFrame) -> dict:
    g = at_close(g)
    return {"margin": stat(g["edge"]), "return": stat(g["ret"]),
            "record": f"{int((g.edge > 0).sum())}-{int((g.edge < 0).sum())}-{int((g.edge == 0).sum())}",
            "by_season": {int(s): {"record": f"{int((x.edge > 0).sum())}-{int((x.edge < 0).sum())}-{int((x.edge == 0).sum())}",
                                   "margin": round(float(x.edge.mean()), 2), "return": round(float(x.ret.mean()), 3)} for s, x in g.groupby("season")}}


def retail(g: pd.DataFrame) -> pd.DataFrame:
    """The news side at the better of DK/FD in the closing snapshot (2020 on)."""
    import pinnacle_grade as PG
    lg = PG.League("nfl")
    games = lg.games()
    out = []
    for s in sorted(x for x in g.season.unique() if x >= 2020):
        _, q = PG.quotes("nfl", int(s), games, lg.team_names(int(s)))
        for r in g[g.season == s].itertuples():
            k = "home" if r.side > 0 else "away"
            c = [(b["spread_line"], b[f"{k}_spread_odds"]) for bk in RETAIL if (b := (q.get(r.game_id) or {}).get(bk)) and all(b.get(x) is not None and not pd.isna(b.get(x)) for x in ("spread_line", f"{k}_spread_odds"))]
            if not c:
                continue
            line, odds = max(c, key=lambda t: (-t[0] * r.side, O.american_to_decimal(t[1])))
            out.append({"season": s, "game_id": r.game_id, "edge": r.side * (r.result - line), "odds": odds, "gap": abs(line - r.spread_line)})
    x = pd.DataFrame(out, columns=["season", "game_id", "edge", "odds", "gap"])
    x["ret"] = profit(x["edge"].to_numpy(float), x["odds"].to_numpy(float)) if len(x) else []
    return x


def accounting(df: pd.DataFrame, per, bets: pd.DataFrame, shop: pd.DataFrame | None = None) -> list[dict]:
    rows, b = [], at_close(bets) if len(bets) else bets
    for s in range(per[0], per[1] + 1):
        g = df[(df.season == s) & df.played]
        x = b[b.season == s] if len(b) else b
        o = {"season": s, "played": len(g), "with_opener": int(g.open_spread.notna().sum()), "with_close": int(g.spread_line.notna().sum()),
             "news_games": int(g.news_game.sum()), "bets": len(x), "bets_with_a_stored_price": int(x.priced.sum()) if len(x) else 0}
        if shop is not None:
            o["bets_with_a_dk_fd_quote"] = int((shop.season == s).sum()) if s >= 2020 else None
        rows.append(o)
    return rows


def tuning(df: pd.DataFrame, pff: bool) -> dict:
    t = df[df.news_game & df.season.between(*TUNE)]
    res = {"quarterback_prior_pff": pff, "versions": {v: summary(t[k(t.move)]) for v, k in VERSIONS.items()},
           "reported": {"no move": summary(t[t.move == 0]), "followed": summary(t[t.move >= 0.5])}}
    ok = [v for v, r in res["versions"].items() if r["margin"]["mean"] > 0 and r["return"]["mean"] > 0]
    res["chosen"] = max(ok, key=lambda v: res["versions"][v]["margin"]["z"]) if ok else None
    res["accounting"] = accounting(df, TUNE, t[VERSIONS[res["chosen"] or "A"](t.move)])
    return res


def holdout(df: pd.DataFrame, v: str) -> dict:
    news = df[df.news_game]
    h = news[news.season.between(*HOLD)]
    b = h[VERSIONS[v](h.move)]
    shop, m = retail(b), summary(b)
    five = stat(shop["ret"])
    ms = {"3 margin beyond the close": m["margin"], "4 return at the close": m["return"], "5 return at DK/FD": five}
    good = {k: bool(x.get("z", -9) >= 1 and x["n"] >= MIN_BETS) for k, x in ms.items()}
    y = news[(news.season == 2026)]
    return {"version": v, "measures": ms, "passes": good, "record": m["record"], "by_season": m["by_season"],
            "dk_fd_by_season": {int(s): {"n": len(x), "return": round(float(x.ret.mean()), 3)} for s, x in shop.groupby("season")},
            "dk_fd_line_gap_from_consensus": {"mean": round(float(shop.gap.mean()), 2), "over_1_point": int((shop.gap > 1).sum())},
            "accounting": accounting(df, HOLD, b, shop),
            "reported_not_judged": {"followed games": {k: x for k, x in summary(h[h.move >= 0.5]).items() if k != "by_season"},
                                    "2026 to date": {k: x for k, x in summary(y[VERSIONS[v](y.move)]).items() if k != "by_season"}},
            "verdict": "all 5 pass: kept, provisional" if all(good.values()) else
                       f"{2 + sum(good.values())} of 5: " + ("not kept" if not any(good.values()) else "a trade-off for Ryan, not kept by the rule")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("tuning", "holdout"), required=True)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    path = HERE / "out" / f"market_shrug_holdout_n5_{a.stage}.json"
    if a.stage == "holdout" and path.exists() and not a.verify:
        raise SystemExit("the holdout has been read; --verify only checks that a second run is identical")
    df, pff = frame()
    if a.stage == "tuning":
        res = tuning(df, pff)
    else:
        v = json.loads((HERE / "out" / "market_shrug_holdout_n5_tuning.json").read_text())["chosen"]
        if not v:
            raise SystemExit("no version passed tuning: the holdout is not read")
        res = holdout(df, v)
    text = json.dumps(res, indent=1, default=str)
    if path.exists() and a.verify:
        print("identical to the first run:", path.read_text() == text)
        return
    path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
