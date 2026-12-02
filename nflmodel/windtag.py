"""The tracked "wind under" tag on the NFL Props section (Dec 2, 2026). Display and record only.

Tested Dec 1, 2026 (FEATURES.md "Wind and yardage props"; Project docs
claude/wind-prop-unders-results-2026-12-01.md and claude/plan-wind-under-prop-tag-2026-12-02.md):
the under at the better of DraftKings / FanDuel's main line, close snapshot, in outdoor games
forecast 10-19 mph on game morning, passed its pre-set rule for QB passing yards and WR/TE
receiving yards. Ryan chose (Dec 2) a tracked tag, not a bet: it never feeds stakes, the Bet sheet,
Parlays, the model or the college board.

Which props: main-line `pass_yds` for QBs and `rec_yds` for WRs and TEs, in a game the board lists
as outdoors or open (`docs/data.json` slate), once the latest wind forecast logged on game day
(`data/wind_log.csv`, a fetch on the kickoff's America/New_York date, before kickoff) is
10-19 mph (`slate.WIND_LO/HI`). The first props run that sees this logs the prop in
`data/props/wind_tag_log.csv` (append-only, one row per game, player and stat, never rewritten);
the tag then stays with the mph it was logged at, whatever later forecasts say.

Graded at the better of DK/FD's main-line under (highest line, then best price), flat $1, at the close
snapshot where the prop log has one, else at the last snapshot it stored (most 2026 games have no close
rows), from the prop log and the props results; `graded_at` says which. Reading rule (fixed Dec 2, 2026): read
once, after the 2027 season. A piece above 0 by at least 1 standard error (clustered by game) is
proposed for a small stake; a piece below 0 comes off the page; anything else stays a tag.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C, proplog as PLOG
from .slate import WIND_HI, WIND_LO

LOG = C.DATA / "props" / "wind_tag_log.csv"
WIND_LOG = C.DATA / "wind_log.csv"
SLATE = C.DOCS / "data.json"
COLS = ["game_id", "player_id", "player", "team", "pos", "stat", "market", "line", "kickoff", "tagged_at", "wind_mph"]
PIECES = {"pass_yds": ("QB",), "rec_yds": ("WR", "TE")}
PIECE_NAME = {"pass_yds": "QB passing yards", "rec_yds": "WR/TE receiving yards"}
BOOKS = ("draftkings", "fanduel")
ET = "America/New_York"


def read() -> pd.DataFrame:
    return pd.read_csv(LOG, dtype={"player_id": str}) if LOG.exists() else pd.DataFrame(columns=COLS)


def _slate() -> pd.DataFrame:
    try:
        games = json.loads(SLATE.read_text())["slate"]["games"]
    except Exception:
        return pd.DataFrame(columns=["game_id", "roof", "kickoff"])
    return pd.DataFrame([{"game_id": g["id"], "roof": g.get("roof"), "kickoff": g.get("kickoff")} for g in games])


def game_day_wind(now: pd.Timestamp | None = None) -> dict:
    """{game_id: mph} for outdoor slate games whose latest game-day forecast (fetched on the kickoff's
    ET date, before kickoff and before `now`) is in the band."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
    sl = _slate()
    sl = sl[sl["roof"].isin(["outdoors", "open"]) & sl["kickoff"].notna()]
    if sl.empty or not WIND_LOG.exists():
        return {}
    w = pd.read_csv(WIND_LOG, usecols=["game_id", "fetched", "wind_mph"])
    w = w[w["game_id"].isin(sl["game_id"]) & w["wind_mph"].notna()].copy()
    if w.empty:
        return {}
    w["fetched"] = pd.to_datetime(w["fetched"], utc=True)
    ko = pd.to_datetime(sl.set_index("game_id")["kickoff"], utc=True)
    w["ko"] = w["game_id"].map(ko)
    day = w["fetched"].dt.tz_convert(ET).dt.date == w["ko"].dt.tz_convert(ET).dt.date
    w = w[day & (w["fetched"] < w["ko"]) & (w["fetched"] <= now)]
    last = w.sort_values("fetched").groupby("game_id").tail(1)
    return {g: float(m) for g, m in zip(last["game_id"], last["wind_mph"]) if WIND_LO <= m < WIND_HI}


def update(rec: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Log props newly tagged this run (main lines of the qualifying stats in tagged games).
    `rec` is propboard.records(). Returns the whole log."""
    log = read()
    winds = game_day_wind(now)
    if not winds or rec is None or rec.empty:
        return log
    alt = rec["market"].astype(str).str.endswith("_alternate")
    ok = rec[~alt & rec["game_id"].isin(winds)]
    ok = ok[[s in PIECES and p in PIECES[s] for s, p in zip(ok["stat"], ok["pos"])]]
    if ok.empty:
        return log
    have = set(zip(log["game_id"], log["player_id"].astype(str), log["stat"]))
    stamp = PLOG._now()
    new = []
    for (g, pid, s), x in ok.groupby(["game_id", "player_id", "stat"]):
        if (g, str(pid), s) in have:
            continue
        r = x.iloc[0]
        new.append({"game_id": g, "player_id": str(pid), "player": r["player"], "team": r["team"], "pos": r["pos"], "stat": s,
                    "market": r["market"], "line": float(x["line"].min()), "kickoff": r.get("commence"),
                    "tagged_at": stamp, "wind_mph": round(winds[g], 1)})
    if new:
        log = pd.concat([log, pd.DataFrame(new, columns=COLS)], ignore_index=True)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(new, columns=COLS).to_csv(LOG, mode="a", header=not LOG.exists() or LOG.stat().st_size == 0, index=False)
    return log


def tags(log: pd.DataFrame | None = None) -> dict:
    """{(game_id, player_id, stat): mph} for the page."""
    log = read() if log is None else log
    return {(g, str(p), s): float(m) for g, p, s, m in zip(log["game_id"], log["player_id"], log["stat"], log["wind_mph"])}


def _profit(price: float) -> float:
    return price / 100.0 if price > 0 else 100.0 / -price


def grade(log: pd.DataFrame | None = None, plog: pd.DataFrame | None = None, res: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per logged tag with the close under (best of DK/FD's main line) and the result."""
    log = read() if log is None else log
    if log.empty:
        return pd.DataFrame(columns=COLS + ["close_line", "close_under", "close_book", "graded_at", "actual", "profit"])
    plog = PLOG.read_log() if plog is None else plog
    res = PLOG.read_results() if res is None else res
    act = res.dropna(subset=["actual"]).drop_duplicates("row_id").set_index("row_id")["actual"] if len(res) else pd.Series(dtype=float)
    void = set(res.loc[res["result"] == "void", "row_id"]) if len(res) else set()
    rows = []
    for t in log.to_dict("records"):
        x = plog[(plog["game_id"] == t["game_id"]) & (plog["player_id"].astype(str) == str(t["player_id"])) & (plog["market"] == t["market"])]
        best, snap = None, None
        # the close where the log has it; otherwise the last stored snapshot (most games have no close
        # rows in the 2026 log: only the late windows got a close run)
        if (x["snapshot"] == "close").any():
            use, snap = x[x["snapshot"] == "close"], "close"
        elif len(x):
            last = x["time"].max()
            use = x[x["time"] == last]
            snap = str(use["snapshot"].iloc[0])
        else:
            use = x
        for r in use.to_dict("records"):
            try:
                bk = json.loads(r["books"]) if isinstance(r["books"], str) else {}
            except ValueError:
                bk = {}
            for name in BOOKS:
                px = bk.get(name)
                if px and len(px) > 1 and px[1] is not None:
                    cand = (float(r["line"]), _profit(float(px[1])), float(px[1]), name)
                    if best is None or cand[:2] > best[:2]:
                        best = cand
        ids = list(x["row_id"])
        a = next((act[i] for i in ids if i in act.index), np.nan)
        is_void = pd.isna(a) and any(i in void for i in ids)
        out = {**t, "close_line": None, "close_under": None, "close_book": None, "graded_at": snap, "actual": a, "profit": None}
        if best is not None:
            out.update(close_line=best[0], close_under=best[2], close_book=best[3])
            if not pd.isna(a):
                out["profit"] = 0.0 if a == best[0] else (best[1] if a < best[0] else -1.0)
        out["void"] = bool(is_void)
        rows.append(out)
    return pd.DataFrame(rows)


def record(graded: pd.DataFrame) -> dict:
    """Per piece: tagged, graded, W-L-P, return per $1 and its SE (clustered by game)."""
    out = {}
    for s in PIECES:
        x = graded[graded["stat"] == s] if len(graded) else graded
        g = x[x["profit"].notna()] if len(x) else x
        n = len(g)
        rec = {"name": PIECE_NAME[s], "tagged": int(len(x)), "graded": int(n)}
        if n:
            p = g["profit"].astype(float)
            rec.update(w=int((p > 0).sum()), l=int((p < 0).sum()), p=int((p == 0).sum()), ret=round(float(p.mean()), 4),
                       at_close=int((g["graded_at"] == "close").sum()))
            cl = (p - p.mean()).groupby(g["game_id"].to_numpy()).sum()
            rec["se"] = round(float(np.sqrt((cl ** 2).sum() * len(cl) / (len(cl) - 1)) / n), 4) if len(cl) > 1 else None
        out[s] = rec
    return out
