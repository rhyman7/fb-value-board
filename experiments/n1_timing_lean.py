"""N1: timing advice from the model's lean, football (NFL and college).

Pre-set test, Review tracker item N1. Plan (saved before any run, approved by Ryan Dec 19, 2026):
claude/plan-n1-timing-from-model-lean-2026-12-19.md (Project doc). The rule, word for word in
substance:

- A game gets a call at FLAG TIME if the model's own number is far enough from the line:
  spreads |model margin - line| >= 2 points, totals |model total - line| >= 3 points. The side
  the model leans to is "take it now", the other side "can wait"; below the gap, no call.
- Model's own number: the shadow log's live `model_margin` / `model_total` (before the market
  blend). FLAG TIME: the first shadow build in game week (kickoff within 8 days, before
  kickoff) that has the game and a DraftKings or FanDuel line in data/market/ at or before that
  build. Line at flag time: the DK/FD midpoint at the newest snapshot at or before the flag time.
  Close: the DK/FD midpoint at the last snapshot before kickoff.
- Pieces (judged on their own): NFL spreads, NFL totals, college spreads, college totals.
- Measures, over called games (one row per game, so the SE is clustered by game):
    1. points: average line move toward the model's side, flag time -> close;
    2. direction: share moved toward minus share moved away (no move counts as neither).
- Windows: TUNING = flag time before 2026-12-20 05:00 UTC (already-seen stretch; a gate only:
  a piece goes on only if both measures are above zero there). HOLDOUT = flag time on or after
  2026-12-20 05:00 UTC, read once after 2027 week 8 (with the Nov 2, 2027 P2 task). A piece
  passes only if it passed the gate and both holdout measures are above zero by at least
  1 standard error. Under 100 called holdout games: can't be judged, keeps "No timing call".
- Reported, not judged: price change at the same line (best DK/FD price for the model's side,
  when the close has the same line as the flag), lead time (> 48 h or not), DraftKings alone and
  FanDuel alone, favourites and underdogs (spreads).

Nothing on any board changes. 0 Odds API credits.

    git worktree add ../shadow-log origin/shadow-log      # once
    python experiments/n1_timing_lean.py --shadow ../shadow-log --stage tuning
    python experiments/n1_timing_lean.py --shadow ../shadow-log --stage holdout   # Nov 2, 2027

Writes experiments/out/n1_timing_lean_<stage>.json. The holdout stage refuses to run before
2027-10-27 and refuses to run twice.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nflmodel import bowls, market as M  # noqa: E402

OUT = HERE / "out"
CUT = pd.Timestamp("2026-12-20 05:00", tz="UTC")
HOLDOUT_NOT_BEFORE = pd.Timestamp("2027-10-27", tz="UTC")
GAP = {"spread": 2.0, "total": 3.0}
RETAIL = ("draftkings", "fanduel")
WEEK = pd.Timedelta(days=8)


def shadow_games(shadow: Path, league: str) -> pd.DataFrame:
    """One row per (build, game): built, game_id, kickoff, model_margin, model_total."""
    parts = []
    for f in sorted((shadow / league).glob("*.csv.gz")):
        with gzip.open(f, "rt") as fh:
            x = pd.read_csv(fh, dtype=str)
        x = x[(x["col"] == "live") & (x["kind"] == "game") & x["qty"].isin(["kickoff", "model_margin", "model_total"])]
        parts.append(x)
    if not parts:
        return pd.DataFrame(columns=["built", "game_id", "kickoff", "model_margin", "model_total"])
    x = pd.concat(parts, ignore_index=True)
    x["value"] = pd.to_numeric(x["value"], errors="coerce")
    w = x.pivot_table(index=["built", "key"], columns="qty", values="value", aggfunc="last").reset_index()
    w = w.rename(columns={"key": "game_id"})
    w["built"] = pd.to_datetime(w["built"], utc=True)
    w["kickoff"] = pd.to_datetime(w["kickoff"], unit="s", utc=True)
    if league == "cfb":
        # Bowls were week 1 ids (2026_01_X) in builds before the H1 relabel (Dec 13, 2026) and
        # week 20 ids after it: the same game, so the old id takes the new one.
        ids = set(w["game_id"])
        old = w["game_id"].str.match(r"^\d{4}_01_")
        new = w["game_id"].str.replace(r"^(\d{4})_01_", r"\1_20_", regex=True)
        w.loc[old & new.isin(ids), "game_id"] = new[old & new.isin(ids)]
        # college bowls are never scored (Ryan, Dec 20, 2026; dated addendum in the plan, before the
        # holdout was read); Playoff games stay in
        w = w[~w["game_id"].map(bowls.is_bowl_key)]
    return w.sort_values(["game_id", "built"]).reset_index(drop=True)


def games_table(sg: pd.DataFrame, league: str) -> tuple[pd.DataFrame, dict | None]:
    """game_id, home_team, away_team, kickoff in market.match_games' shape (ids are
    season_week_AWAY_HOME). College teams go by school name, with the books' names mapped."""
    g = sg.groupby("game_id", as_index=False)["kickoff"].last()
    ab = g["game_id"].str.split("_", n=3, expand=True)
    g["away_team"], g["home_team"] = ab[2], ab[3]
    if league == "nfl":
        return g, None
    from cfbmodel import teams
    t = teams.load_teams(2026)
    to_school = {r["abbr"]: school for school, r in t.iterrows()}
    g["away_team"], g["home_team"] = g["away_team"].map(to_school), g["home_team"].map(to_school)
    names = {r["name"]: school for school, r in t.iterrows()}
    return g, names


def retail_lines(league: str, games: pd.DataFrame, names: dict | None) -> pd.DataFrame:
    """Per snapshot, game and book: home spread line (positive = home favoured), total line, and
    the prices of each side. From every stored month."""
    rows = M.load(league, months=99)
    rows = rows[rows["book"].isin(RETAIL) & rows["market"].isin(["spreads", "totals"])]
    m = M.match_games(rows, games, league, names)
    unmatched = m["game_id"].isna().sum()
    m = m[m["game_id"].notna()].copy()
    m["snap"] = pd.to_datetime(m["snapshot"], utc=True)
    out = []
    for (snap, gid, book), x in m.groupby(["snap", "game_id", "book"]):
        r = {"snap": snap, "game_id": gid, "book": book}
        sp = x[x["market"] == "spreads"]
        h = sp[sp["side"] == "home"]
        a = sp[sp["side"] == "away"]
        if len(h) and pd.notna(h["line"].iloc[-1]):
            r["spread"] = -float(h["line"].iloc[-1])          # book's home point -3.5 -> home by 3.5
            r["p_home"] = h["price"].iloc[-1]
            r["p_away"] = a["price"].iloc[-1] if len(a) else np.nan
        tt = x[x["market"] == "totals"]
        o = tt[tt["side"] == "over"]
        u = tt[tt["side"] == "under"]
        if len(o) and pd.notna(o["line"].iloc[-1]):
            r["total"] = float(o["line"].iloc[-1])
            r["p_over"] = o["price"].iloc[-1]
            r["p_under"] = u["price"].iloc[-1] if len(u) else np.nan
        out.append(r)
    df = pd.DataFrame(out)
    df.attrs["unmatched_rows"] = int(unmatched)
    return df


def implied(american: float) -> float:
    if pd.isna(american):
        return np.nan
    return 100 / (american + 100) if american > 0 else -american / (-american + 100)


def mid_at(lines: pd.DataFrame, gid: str, when: pd.Timestamp, market: str, book: str | None = None):
    """(snapshot time, midpoint line, {book: (line, price of each side)}) at the newest snapshot
    at or before `when` that has the market, or None."""
    x = lines[(lines["game_id"] == gid) & (lines["snap"] <= when)]
    if book:
        x = x[x["book"] == book]
    x = x[x[market].notna()] if market in x else x.iloc[0:0]
    if x.empty:
        return None
    s = x["snap"].max()
    y = x[x["snap"] == s]
    return s, float(y[market].mean()), {r["book"]: r for _, r in y.iterrows()}


def rows_for(league: str, shadow: Path) -> tuple[pd.DataFrame, dict]:
    sg = shadow_games(shadow, league)
    acct = {"games_in_shadow_log": int(sg["game_id"].nunique())}
    games, names = games_table(sg, league)
    acct["games_without_team_names"] = int(games[["home_team", "away_team"]].isna().any(axis=1).sum())
    lines = retail_lines(league, games.dropna(subset=["home_team", "away_team"]), names)
    acct["market_rows_unmatched"] = lines.attrs.get("unmatched_rows", 0)
    acct["market_rows_unmatched_note"] = "rows for games not in the shadow log (before its first week) or not on the board"
    out = []
    drops: dict[str, int] = {}
    now = pd.Timestamp.now(tz="UTC")
    for gid, b in sg.groupby("game_id"):
        ko = b["kickoff"].iloc[-1]
        b = b[(b["built"] < ko) & (ko - b["built"] <= WEEK)]
        if ko > now:
            drops["games not kicked off yet (no close)"] = drops.get("games not kicked off yet (no close)", 0) + 1
            continue
        if b.empty:
            drops["no build in game week (game in the log's first days)"] = drops.get("no build in game week (game in the log's first days)", 0) + 1
            continue
        for market, mcol in (("spread", "model_margin"), ("total", "model_total")):
            flag = None
            for _, row in b.iterrows():
                if pd.isna(row.get(mcol)):
                    continue
                at = mid_at(lines, gid, row["built"], market)
                if at is not None:
                    flag = (row, at)
                    break
            if flag is None:
                drops[f"{market}: no DK/FD line at or before a game-week build"] = drops.get(f"{market}: no DK/FD line at or before a game-week build", 0) + 1
                continue
            row, (fsnap, fline, fbooks) = flag
            close = mid_at(lines, gid, ko - pd.Timedelta(seconds=1), market)
            if close is None:
                drops[f"{market}: no close"] = drops.get(f"{market}: no close", 0) + 1
                continue
            csnap, cline, cbooks = close
            model = float(row[mcol])
            gap = model - fline
            side = np.sign(gap)
            rec = {"league": league, "market": market, "game_id": gid, "kickoff": ko, "flag": row["built"],
                   "flag_snap": fsnap, "close_snap": csnap, "model": model, "line_flag": fline, "line_close": cline,
                   "gap": gap, "called": abs(gap) >= GAP[market], "window": "holdout" if row["built"] >= CUT else "tuning",
                   "lead_h": (ko - row["built"]).total_seconds() / 3600}
            rec["move"] = (cline - fline) * side if side != 0 else 0.0
            # model side is the favourite (spreads): it leans to the home side and the home side is favoured, or the reverse
            if market == "spread":
                rec["model_side_fav"] = bool((side > 0 and fline > 0) or (side < 0 and fline < 0))
            for bk in RETAIL:
                f1 = mid_at(lines, gid, row["built"], market, bk)
                c1 = mid_at(lines, gid, ko - pd.Timedelta(seconds=1), market, bk)
                rec[f"move_{bk}"] = ((c1[1] - f1[1]) * side) if (f1 and c1 and side != 0) else np.nan
            # price change at the same line, best DK/FD price for the model's side (reported only)
            pcol = ("p_home" if side > 0 else "p_away") if market == "spread" else ("p_over" if side > 0 else "p_under")
            same = []
            for bk in RETAIL:
                fb, cb = fbooks.get(bk), cbooks.get(bk)
                if fb is not None and cb is not None and fb[market] == cb[market]:
                    same.append(implied(cb[pcol]) - implied(fb[pcol]))
            rec["price_move_same_line"] = float(np.mean(same)) if same else np.nan
            out.append(rec)
    acct["drops"] = drops
    return pd.DataFrame(out), acct


def mean_se(v: pd.Series) -> dict:
    v = v.dropna().astype(float)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "se": None}
    se = float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else None
    return {"n": n, "mean": round(float(v.mean()), 4), "se": round(se, 4) if se is not None else None}


def score(x: pd.DataFrame) -> dict:
    c = x[x["called"]]
    d = np.sign(c["move"])
    res = {"games_with_flag_and_close": int(len(x)), "called": int(len(c)),
           "points": mean_se(c["move"]), "direction": mean_se(d),
           "toward_pct": round(float((d > 0).mean() * 100), 1) if len(c) else None,
           "away_pct": round(float((d < 0).mean() * 100), 1) if len(c) else None,
           "reported": {
               "price_move_same_line": mean_se(c["price_move_same_line"]),
               "lead_over_48h": mean_se(c.loc[c["lead_h"] > 48, "move"]),
               "lead_48h_or_less": mean_se(c.loc[c["lead_h"] <= 48, "move"]),
               "draftkings_alone": mean_se(c["move_draftkings"]),
               "fanduel_alone": mean_se(c["move_fanduel"]),
           }}
    if "model_side_fav" in c and len(c):
        res["reported"]["model_side_favourite"] = mean_se(c.loc[c["model_side_fav"] == True, "move"])  # noqa: E712
        res["reported"]["model_side_underdog"] = mean_se(c.loc[c["model_side_fav"] == False, "move"])  # noqa: E712
    return res


def verdict(r: dict, stage: str) -> str:
    p, d = r["points"], r["direction"]
    if r["called"] == 0 or p["mean"] is None:
        return "no called games"
    if stage == "tuning":
        return "passes the gate" if (p["mean"] > 0 and d["mean"] > 0) else "fails the gate (not read on the holdout)"
    if r["called"] < 100:
        return "can't be judged (under 100 called games): keeps No timing call"
    ok = all(m["se"] is not None and m["mean"] - m["se"] > 0 for m in (p, d))
    return "passes" if ok else "does not pass"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shadow", type=Path, default=HERE.parent.parent / "shadow-log")
    ap.add_argument("--stage", choices=["tuning", "holdout"], required=True)
    a = ap.parse_args()
    out = OUT / f"n1_timing_lean_{a.stage}.json"
    if a.stage == "holdout":
        if pd.Timestamp.now(tz="UTC") < HOLDOUT_NOT_BEFORE:
            sys.exit("holdout is read once, after 2027 week 8 (not before 2027-10-27)")
        if out.exists():
            sys.exit(f"{out} exists: the holdout is read once")
    res = {"stage": a.stage, "cut": str(CUT), "gaps": GAP, "pieces": {}, "accounting": {}}
    for league in ("nfl", "cfb"):
        rows, acct = rows_for(league, a.shadow)
        res["accounting"][league] = acct
        if rows.empty:
            continue
        w = rows[rows["window"] == a.stage]
        acct[f"{a.stage}_rows_by_market"] = {m: int((w["market"] == m).sum()) for m in ("spread", "total")}
        for market in ("spread", "total"):
            r = score(w[w["market"] == market])
            r["verdict"] = verdict(r, a.stage)
            res["pieces"][f"{league}_{market}"] = r
    OUT.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: (v["called"], v["points"], v["direction"], v["verdict"]) for k, v in res["pieces"].items()}, indent=1))
    print(json.dumps(res["accounting"], indent=1))


if __name__ == "__main__":
    main()
