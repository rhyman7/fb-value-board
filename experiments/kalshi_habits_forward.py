"""Dec 15, 2026 (D13): run by rhyman7/kalshi-data's maker-fill.yml (score = yes); the raw batches live there.
Forward test of two Kalshi resting-order habits on games after Nov 30, 2026 (Ryan, Dec 2, 2026).

The rule was written before any December data was looked at, in the Project doc
`claude/plan-kalshi-resting-order-forward-test-2026-12-02.md`, and is repeated here. A measurement of betting
habits, not a model change: nothing here feeds the boards, the ledger, the alerts or the grades. No key, no
Odds API credits. Run it only after both fetches are in (experiments/kalshi_maker_fill.py --fetch-only into
experiments/out/kalshi_maker_fill/forward_1 and forward_2); it reads those folders and nothing else from Kalshi.

    python experiments/kalshi_habits_forward.py

Games: NFL and college football kicking off Dec 1, 2026 through Jan 10, 2027, finished. Posted price as on
Dec 1 (option A): the break-even cent against Pinnacle's no-vig chance, net of the maker fee, resting below
Kalshi's quote. Fills from Kalshi's hourly candles: certain (traded through), possible (traded at), none.

Pieces, each judged on its own:
  Piece 1  re-check and re-post: an order ends at the next stored change of the break-even cent for the same
           game, market, side and line, and the order at the new price takes over; otherwise it rests until
           kickoff. Compared with the same orders left until kickoff. An order with no whole hour before the
           next change counts as unfilled.
  Piece 2  post 2 cents below the break-even cent (only where that is 1c or more), left until kickoff.
           Compared with the order at the break-even cent at the same moment, left until kickoff.

Measures, per order posted (an unfilled order counts as zero; per $1 risked, net of the maker fee; candidate
minus comparison, paired, standard errors clustered by game):
  1 EV at Pinnacle's close, certain fills only      2 EV at Kalshi's last pregame price, certain fills only
  3 EV at Pinnacle's close, certain + possible      4 EV at Kalshi's last pregame price, certain + possible
  5 the candidate's own per-order EV at Pinnacle's close, certain + possible
Rule: a piece passes only if measures 1-4 each favour the candidate by at least 2 standard errors and measure 5
is above zero by at least 1 standard error. Anything else is reported as a trade-off or a fail. A pass is
provisional and is rechecked on the 2027 regular season.

College bowls are left out of everything here (Ryan's Dec 20, 2026 decision; added to this script Dec 23, 2026,
second review F8, before either batch was opened; addendum in the plan). College Football Playoff games count.
`college_bowls` finds them by matching each event's teams and kickoff to the college board's week-20 games. A
Playoff pairing books listed that was never played (both teams known, no such game) is left out too. Any other
college game kicking off from Dec 14, 2026 that can't be matched stops the run: it could be a bowl.

Reported, not judged: fill shares and hours to fill by league, market and gap; realized return; the taker
comparison; NFL and college separately; college regular season against Playoff games (kickoff on or after
Dec 14, 2026, ET); Piece 1's share of orders cut short and median window. Writes
experiments/out/kalshi_maker_fill/forward_result.json.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]
import kalshi_maker_fill as K  # noqa: E402

BASE = K.OUT
PARTS = ("forward_1", "forward_2")
BET = ["event_id", "market", "side", "line"]
BOWLS_FROM = int(pd.Timestamp("2026-12-14", tz="America/New_York").timestamp())
MEASURES = [("pin", "mk_ev_pclose", ("certain",)), ("kal", "mk_ev_kclose", ("certain",)),
            ("pin", "mk_ev_pclose", ("certain", "possible")), ("kal", "mk_ev_kclose", ("certain", "possible"))]


def load():
    rows, cand, summ = [], {}, {}
    for p in PARTS:
        d = BASE / p
        rows.append(pd.read_csv(d / "rows_unscored.csv.gz"))
        cand.update(json.loads(gzip.open(d / "candles.json.gz", "rt").read()))
        summ[p] = json.loads((d / "summary.json").read_text())
    r = pd.concat(rows, ignore_index=True).drop_duplicates(["event_id", "market", "side", "line", "t0", "post"])
    r["line"] = r["line"].fillna(0.0)
    return r.reset_index(drop=True), cand, summ


def postseason_games(root: Path = ROOT) -> pd.DataFrame:
    """The college board's 2026 postseason games (week 20): the frozen archive, then the live board."""
    out = {}
    for f in (root / "docs" / "cfb" / "archive" / "2026_w20.json", root / "docs" / "cfb" / "data.json"):
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        gs = d.get("games") or (d.get("slate") or {}).get("games") or []
        for g in (gs.values() if isinstance(gs, dict) else gs):
            if str(g.get("id", "")).startswith("2026_20_") and g.get("game_id") is not None:
                out.setdefault(str(g["game_id"]), {"game_id": str(g["game_id"]), "home_team": g["home_name"], "away_team": g["away_name"], "kickoff": g["kickoff"]})
    return pd.DataFrame(list(out.values()), columns=["game_id", "home_team", "away_team", "kickoff"])


def college_bowls(rows: pd.DataFrame, games: pd.DataFrame | None = None) -> tuple[set, set]:
    """The event_ids among `rows` to leave out: (college bowl games, by nflmodel/bowls.py; Playoff pairings listed
    ahead of time and never played)."""
    from nflmodel import bowls, market as M
    ev = rows[rows["league"] == "cfb"].drop_duplicates("event_id")
    if ev.empty:
        return set(), set()
    games = (postseason_games() if games is None else games).copy()
    plain = lambda s: s.str.replace("['\u2019]", "", regex=True)      # "Ragin' Cajuns" at one book, "Ragin Cajuns" at another
    ev = ev.reindex(columns=M.COLS)
    for d, cols in ((games, ("home_team", "away_team")), (ev, ("home_name", "away_name"))):
        for c in cols:
            d[c] = plain(d[c])
    names = {n: n for c in ("home_team", "away_team") for n in games[c]}
    m = M.match_games(ev, games, "cfb", names)
    lost = m[m["game_id"].isna() & (pd.to_datetime(m["commence"], utc=True) >= pd.Timestamp(BOWLS_FROM, unit="s", tz="UTC"))]
    known = {M._norm(n) for n in names}
    known |= {M._norm(a) for k, v in M.CFB_ALIASES.items() for a in (k, v) if M._norm(k) in known or M._norm(v) in known}
    phantom = lost["home_name"].map(M._norm).isin(known) & lost["away_name"].map(M._norm).isin(known)
    never, lost = set(lost.loc[phantom, "event_id"]), lost[~phantom]
    if len(lost):
        raise SystemExit("not scored: these college games can't be told bowl from Playoff: "
                         + "; ".join(f"{r.away_name} at {r.home_name}, {r.commence}" for r in lost.itertuples()))
    return set(m.loc[m["game_id"].notna() & m["game_id"].map(lambda v: v is not None and bowls.is_bowl(v)), "event_id"]), never


def per_order(d: pd.DataFrame, col: str, states) -> pd.Series:
    """EV per order posted: the column where the order filled, 0 where it did not; NaN where it filled but the
    closing price is missing (dropped from that measure)."""
    hit = d["fill"].isin(states)
    return pd.Series(np.where(hit, d[col], 0.0), index=d.index).where(~(hit & d[col].isna()))


def paired(cand_d, comp_d, col, states):
    a, b = per_order(cand_d, col, states), per_order(comp_d, col, states)
    ok = a.notna() & b.notna()
    return K.mean_se((a - b)[ok], cand_d["event_id"][ok])


def judge(cand_d, comp_d):
    out, ok = {}, True
    for i, (nm, col, st) in enumerate(MEASURES, 1):
        m = paired(cand_d, comp_d, col, st)
        out[f"m{i}_{nm}_{'+'.join(st)}"] = m
        ok &= bool(m and m["se"] and m["mean"] >= 2 * m["se"])
    own = K.mean_se(per_order(cand_d, "mk_ev_pclose", ("certain", "possible")), cand_d["event_id"])
    out["m5_own_pin_certain+possible"] = own
    ok &= bool(own and own["se"] and own["mean"] >= own["se"])
    out["passes"] = ok
    return out


def shares(d):
    return {s: round(float((d["fill"] == s).mean()), 4) for s in ("certain", "possible", "none")} | {"orders": int(len(d)), "games": int(d["event_id"].nunique())}


def realized(d):
    return {tag: K.mean_se(per_order(d, "mk_ret", st), d["event_id"]) for tag, st in (("certain", ("certain",)), ("certain+possible", ("certain", "possible")))}


def main() -> int:
    all_rows, cand, summ = load()
    bowl, never = college_bowls(all_rows)                       # Dec 20, 2026 decision: bowls are never scored
    left_out = {k: {"games": len(v), "rows": int(all_rows["event_id"].isin(v).sum())} for k, v in (("college_bowls", bowl), ("never_played", never))}
    all_rows = all_rows[~all_rows["event_id"].isin(bowl | never)].reset_index(drop=True)
    rows = all_rows[all_rows["ticker"].notna()].copy()
    base = K.fills(rows, cand)
    base = base[base["fill"].notna()].copy()                    # at least one whole hour before kickoff

    # Piece 1: the window ends at the next row for the same bet (a new break-even cent), or kickoff
    a = rows.sort_values(BET + ["t0"]).copy()
    a["end"] = a.groupby(BET)["t0"].shift(-1).fillna(a["tk"]).clip(upper=a["tk"])
    fa = K.fills(a.assign(tk=a["end"]), cand)[["fill", "window_hours"]]
    p1 = base.copy()
    p1["fill"] = fa.loc[p1.index, "fill"].fillna("none")        # no whole hour before the next change: unfilled
    p1["window_hours"] = fa.loc[p1.index, "window_hours"]
    cut = (a.loc[p1.index, "end"] < a.loc[p1.index, "tk"])

    # Piece 2: two cents below the break-even cent, same posting moments, left until kickoff
    r2 = rows.loc[base.index]
    r2 = r2[r2["post"] - 2 >= 1].copy()
    r2["post"] = r2["post"] - 2
    r2["gap"] = r2["ask"] - r2["post"]
    p2 = K.fills(r2, cand)
    comp2 = base.loc[p2.index]

    res = {"rule": "claude/plan-kalshi-resting-order-forward-test-2026-12-02.md",
           "fetch": {p: {k: s.get(k) for k in ("run_utc", "window", "fetch", "rows_accounting", "matching")} for p, s in summ.items()},
           "left_out": left_out,
           "accounting": K.accounting(K.fills(all_rows, cand)),
           "piece1_recheck_and_repost": judge(p1, base),
           "piece2_two_cents_below": judge(p2, comp2)}
    res["piece1_recheck_and_repost"].update(share_cut_short=round(float(cut.mean()), 3),
                                            median_window_hours={"piece": float(p1["window_hours"].median()), "comparison": float(base["window_hours"].median())})
    rep = {}
    for name, d in (("comparison_leave_until_kickoff", base), ("piece1", p1), ("piece2", p2)):
        rep[name] = {"all": shares(d), "realized_per_order": realized(d)}
        for lg, g in d.groupby("league"):
            rep[name][lg] = shares(g)
        cfb = d[d["league"] == "cfb"]
        rep[name]["cfb_regular_season"] = shares(cfb[cfb["tk"] < BOWLS_FROM])
        rep[name]["cfb_playoff"] = shares(cfb[cfb["tk"] >= BOWLS_FROM])
    rep["by_league_market_gap_and_taker"] = K.analyse(base)
    res["reported_not_judged"] = rep
    (BASE / "forward_result.json").write_text(json.dumps(res, indent=1, default=str))
    for k in ("piece1_recheck_and_repost", "piece2_two_cents_below"):
        print(k, json.dumps(res[k], default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
