"""The Best Bets record: only the bets on each week's Best bets card, as the card showed them
when each game kicked off. Both boards (data/bestbets.csv and data/cfb/bestbets.csv, with
bestbets_results.csv beside each).

Why a second record. The ledger (ledger.py) writes a bet down the first time anything flags it,
at that first price: it is the record of acting on the board's first word. The Best bets card
(#bestbets, best-bets.pdf) is what a bettor works from on the day, and it changes as news and
prices come in: bets drop off, books and prices change, stakes move with the caps. This record
is that card: for every game, the bets on the card at the last build before kickoff, at the
book, line, price and stake it named, graded on the result and on closing line value against
Pinnacle's close the same way as the ledger (ledger.grade_frame).

What is on the card (the page's ON_CARD, site/template.html): every bet with a tier that carries
a stake (from Dec 17, 2026, Master tracker M45), except the model tier on the NFL board, which
carries no stake while its haircut is 0 and is in Model leans instead. Stake: sheet.taken_stake (the book's stake, else the bucket stake), after the
game and weekly caps. Book, line and price: ledger._taken.

bestbets.csv (append-only, written by the Update Actions): one row each time a card entry is
new, changes book, line, price or stake, or leaves the card, for games that have not kicked
off: row_id (game|market|side), at (UTC), season, week, game_id, data_id, kickoff, market,
side, pick, tier, book, line, odds, odds_net, ev, stake, anchor_spread, anchor_total, on_card
(1 on the card, 0 taken off), claim_ev, claim_basis (the edge that made it a bet at the card's
quote, `ledger._claim`: price, bucket or model; from Dec 17, 2026, Master tracker M6; empty on
older rows). The record reads, per row_id, the last entry before kickoff; a
row whose last entry is on_card 0 was not on the final card and is not counted.
bestbets_results.csv (append-only): the ledger's result columns per graded row_id.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from . import bowls, ledger as L, sheet as SH

COLS = ["row_id", "at", "season", "week", "game_id", "data_id", "kickoff", "market", "side", "pick", "tier",
        "book", "line", "odds", "odds_net", "ev", "stake", "anchor_spread", "anchor_total", "on_card",
        "claim_ev", "claim_basis"]
SAME = ["book", "line", "odds", "stake"]          # a change in any of these is a new entry


def on_card(b: dict, league: str) -> bool:
    """A bet the Best bets card lists (the page's ON_CARD): a tiered bet that carries a stake
    (`sheet.taken_stake`; Master tracker M45, Dec 17, 2026: tracked kinds, the model's $0 edges and
    openers no book prices well enough stay on the board, off the card). On the NFL board the
    model tier is never on it."""
    t = b.get("tier")
    return bool(t) and not (t == "model" and league == "nfl") and SH.taken_stake(b) > 0


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(path, dtype={"row_id": str, "game_id": str, "data_id": str, "at": str})
    for c in COLS:
        if c not in df:
            df[c] = np.nan
    return df[COLS]


def _last(df: pd.DataFrame, before: dict | None = None) -> pd.DataFrame:
    """The last entry per row_id (before its kickoff, when `before` maps row_id -> kickoff)."""
    if df.empty:
        return df
    d = df
    if before is not None:
        d = d[[str(a).replace(" ", "T") < str(before.get(r, "9999")).replace("Z", "") for r, a in zip(d["row_id"], d["at"])]]
    return d.sort_values("at", kind="stable").groupby("row_id", sort=False).tail(1)


def _moved(df: pd.DataFrame) -> pd.Series:
    """Entries under an id their game has since left: a game moved to another week gets a new id, and
    the log has later entries for the same game (`data_id`) under another one. Those bets were on a card
    that no longer exists (Outstanding tracker L4, Dec 31, 2026; Ryan's OK on the before-and-after)."""
    t = df.groupby(["data_id", "game_id"])["at"].max().reset_index()
    end = t.groupby("data_id")["at"].max()
    old = {(d, g) for d, g, a in zip(t["data_id"], t["game_id"], t["at"]) if str(a) < str(end[d])}
    return pd.Series([(d, g) in old for d, g in zip(df["data_id"], df["game_id"])], index=df.index, dtype=bool)


def _na(x) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x))


def _same(a: dict, b: dict) -> bool:
    if _na(a.get("claim_basis")) and not _na(b.get("claim_basis")):
        return False    # logged before claims were saved (Dec 17, 2026): one new entry carries the claim
    for k in SAME:
        x, y = a.get(k), b.get(k)
        if _na(x) or _na(y):
            if _na(x) != _na(y):
                return False
            continue
        try:
            if abs(float(x) - float(y)) > 1e-6:
                return False
        except (TypeError, ValueError):
            if str(x) != str(y):
                return False
    return True


def record(slate_games: list[dict], season: int, kickoffs: dict, path: Path, league: str, now: dt.datetime | None = None) -> int:
    """Log the card for every game that has not kicked off: new entries, changes, and bets
    that left it. kickoffs: game id -> UTC Timestamp. Returns the entries written."""
    now = now or dt.datetime.now(dt.timezone.utc)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    last = {r["row_id"]: r for r in _last(_read(path)).to_dict("records")}
    rows = []
    for g in slate_games:
        gid = str(g["id"])
        ko = kickoffs.get(g["id"], kickoffs.get(gid))
        if ko is None or pd.Timestamp(ko) <= pd.Timestamp(now):
            continue
        seen = set()
        for b in L.sheet_bets(g):
            rid = f"{gid}|{b['market']}|{b['side']}"
            if not on_card(b, league):
                continue
            seen.add(rid)
            t = L._taken(b, g)
            row = {"row_id": rid, "at": stamp, "season": season, "week": g.get("week"), "game_id": gid,
                   "data_id": str(g.get("game_id", gid)), "kickoff": pd.Timestamp(ko).strftime("%Y-%m-%dT%H:%MZ"),
                   "market": b["market"], "side": b["side"], "pick": b["pick"], "tier": b.get("tier"),
                   "book": t["book"], "line": t["line"], "odds": t["odds"], "odds_net": t["odds_net"], "ev": t["ev"],
                   "stake": round(SH.taken_stake(b), 4), "anchor_spread": g["market"]["spread"], "anchor_total": g["market"]["total"], "on_card": 1,
                   "claim_ev": t.get("claim_ev"), "claim_basis": t.get("claim_basis")}
            prev = last.get(rid)
            if prev is None or int(prev.get("on_card") or 0) == 0 or not _same(prev, row):
                rows.append(row)
        for rid, prev in last.items():                  # on the card last time, gone now
            here = rid.startswith(gid + "|") or str(prev.get("data_id")) == str(g.get("game_id", gid))   # or its old id, when the game moved weeks (L4)
            if here and rid not in seen and int(prev.get("on_card") or 0) == 1:
                rows.append({**{k: prev.get(k) for k in COLS}, "at": stamp, "on_card": 0})
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        L.widen_header(path, COLS)
        pd.DataFrame(rows, columns=COLS).to_csv(path, mode="a", header=not path.exists(), index=False)
    return len(rows)


def final(path: Path, now: dt.datetime | None = None) -> pd.DataFrame:
    """The card as it stood at each game's kickoff (games that have kicked off), on-card rows only."""
    df = _read(path)
    if df.empty:
        return df
    now = now or dt.datetime.now(dt.timezone.utc)
    df = df[~_moved(df)]
    df = df.assign(kickoff=L.real_kickoffs(df))   # the schedule's kickoff, as the ledger reads it (F24, L4)
    ko = dict(zip(df["row_id"], df["kickoff"].astype(str)))
    f = _last(df, ko)
    f = f[(f["on_card"].astype(float) == 1) & (pd.to_datetime(f["kickoff"], utc=True) <= pd.Timestamp(now))]
    return f.reset_index(drop=True)


def first(path: Path, now: dt.datetime | None = None) -> pd.DataFrame:
    """The bets `final` grades, each at its FIRST card entry (review item I11, Dec 19, 2026): the
    book, line and price when it was first listed (on_card = 1), which is when it could first be
    placed. Tier and stake stay the final entry's, so the groups match the headline. `first_at`
    is that entry's time."""
    f = final(path, now)
    if f.empty:
        return f.assign(first_at=pd.Series(dtype=str))
    df = _read(path)
    key = lambda x: x["data_id"].astype(str) + "|" + x["market"].astype(str) + "|" + x["side"].astype(str)   # not row_id: a moved game's bet keeps its first listing (L4)
    oc = df[df["on_card"].astype(float) == 1].sort_values("at", kind="stable")
    oc = oc.assign(k=key(oc)).groupby("k", sort=False).head(1).set_index("k")
    f = f.copy()
    ks = key(f)
    for c in ("book", "line", "odds", "odds_net"):
        f[c] = [oc.at[r, c] if r in oc.index else v for r, v in zip(ks, f[c])]
    f["first_at"] = [oc.at[r, "at"] if r in oc.index else a for r, a in zip(ks, f["at"])]
    return f


def grade_first(path: Path, results_path: Path, scores: dict, close: dict | None = None, curve=None,
                now: dt.datetime | None = None, halves: dict | None = None) -> int:
    """Grade each record bet at its first card entry (I11) into its own append-only results file,
    with the same scores, closes and key-number curve as `grade`. Reported, not judged."""
    return L.grade_frame(first(path, now), results_path, scores, close, curve, now, halves)


def first_summary(path: Path, results_path: Path, now: dt.datetime | None = None) -> dict | None:
    """The record at first appearance (I11): bets with a stake and all bets, each with CLV and its
    standard error clustered by game, and the median hours from first listing to kickoff."""
    if not results_path.exists():
        return None
    f = bowls.drop_bowls(first(path, now))   # college bowls never count (Ryan, Dec 20, 2026)
    if f.empty:
        return None
    res = L._read(results_path, L.RES_COLS)
    x = f.merge(res.drop(columns=["graded_at"]), on="row_id", how="inner")
    if x.empty:
        return None
    for c in ("stake", "ev", "units", "clv"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    hrs = (pd.to_datetime(x["kickoff"], utc=True) - pd.to_datetime(x["first_at"].astype(str).str.replace(" ", "T"), utc=True)).dt.total_seconds() / 3600

    def rec(y):
        r = L._rec(y)
        c = y[y["clv"].notna()]
        r["clv_se_game"] = _clustered_se(c["clv"], c["game_id"]) if len(c) > 1 else None
        return r
    return {"staked": rec(x[x["stake"].fillna(0) > 0]), "all": rec(x),
            "median_hours": round(float(hrs.median()), 1) if hrs.notna().any() else None}


def _clustered_se(v: pd.Series, g: pd.Series) -> float:
    """Standard error of the mean of v, clustered by g."""
    v = v.astype(float).to_numpy()
    d = pd.Series(v - v.mean()).groupby(g.to_numpy()).sum()
    return round(float(np.sqrt((d ** 2).sum()) / len(v)), 4)


def grade(path: Path, results_path: Path, scores: dict, close: dict | None = None, curve=None,
          now: dt.datetime | None = None, halves: dict | None = None) -> int:
    """Grade the final card's rows whose games have a score (ledger.grade_frame)."""
    return L.grade_frame(final(path, now), results_path, scores, close, curve, now, halves)


def summary(path: Path, results_path: Path, now: dt.datetime | None = None, first_path: Path | None = None) -> dict:
    """For data.json: the record overall, by week, by tier and by market, and every row (newest
    first); plus `pending`, this week's card bets not yet kicked off (counted when they do)."""
    # college bowls: graded, but left out of the record and not listed (Ryan, Dec 20, 2026; nflmodel/bowls.py)
    f = bowls.drop_bowls(final(path, now))
    df = _read(path)
    pending = 0
    if not df.empty:
        now_ts = pd.Timestamp(now or dt.datetime.now(dt.timezone.utc))
        cur = bowls.drop_bowls(_last(df[~_moved(df)]))
        cur = cur.assign(kickoff=L.real_kickoffs(cur))
        pending = int(((cur["on_card"].astype(float) == 1) & (pd.to_datetime(cur["kickoff"], utc=True) > now_ts)).sum())
    if f.empty:
        empty = L._rec(pd.DataFrame(columns=COLS + ["result", "units", "clv"]))
        return {"since": None, "all": empty, "by_week": [], "by_tier": {}, "by_market": {}, "rows": [], "pending": pending,
                "staked": empty, "no_stake": empty}
    res = L._read(results_path, L.RES_COLS)
    x = f.merge(res.drop(columns=["graded_at"]), on="row_id", how="left")
    for c in ("stake", "ev", "units", "clv", "odds", "odds_net", "line", "claim_ev"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x["claim_basis"] = x["claim_basis"].where(x["claim_basis"].notna(), None)
    out = {"since": str(df["at"].min())[:10], "all": L._rec(x), "pending": pending,
           "by_week": [{"season": int(s), "week": int(w), **L._rec(y)} for (s, w), y in x.groupby(["season", "week"])],
           "by_tier": {t: L._rec(y) for t, y in x.groupby("tier")},
           "by_market": {m: L._rec(y) for m, y in x.groupby("market")},
           "by_books": L.by_books(x),
           # review item B9 (Dec 19, 2026): the headline counts bets with a stake; until M45 (Dec 17,
           # 2026) the college card also listed the model's no-stake bets, kept here as no_stake.
           "staked": L._rec(x[x["stake"].fillna(0) > 0]), "no_stake": L._rec(x[~(x["stake"].fillna(0) > 0)]),
           # review item I11 (Dec 19, 2026): the same bets graded at their first card entry; reported, not judged
           "first": first_summary(path, first_path, now) if first_path is not None else None}
    rows = x.sort_values(["kickoff", "game_id", "market", "side"], ascending=[False, True, True, True])
    out["rows"] = [{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()}
                   for r in rows.drop(columns=["anchor_spread", "anchor_total", "on_card"]).to_dict("records")]
    return out
