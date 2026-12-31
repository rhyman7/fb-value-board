"""The bet ledger: every bet the board flagged, at the price it was first flagged, graded
against the result and the sharp book's closing line. Both boards (data/ledger.csv and
data/cfb/ledger.csv, with ledger_results.csv beside each).

Why. The archive freezes each game at kickoff, so its record is the board's last word. A
bettor acts on the first word: the ledger writes a bet down the first time the board flags
it (a stake on the shown basis, or a price that beats the sharp line) and never changes the
row. Grading adds the result and the closing line value against the sharp book's last quote
before kickoff. Realized return and CLV on these rows are the live record of the board.

ledger.csv (append-only, one row per game, market and side, written by the Update Actions):
    row_id, flagged_at (UTC), season, week, game_id (the board's id), data_id (the data's
    game id; the same as game_id on the NFL board), kickoff (UTC), market, side, pick, tier,
    book, line, odds, odds_net, ev, stake, anchor, anchor_spread, anchor_total, model_margin,
    model_total
ledger_status.csv (append-only, beside ledger.csv; from Oct 31, 2026): one row each time a
    ledger row's place on the sheet changes before kickoff: row_id, at (UTC), on_sheet (1 put
    back, 0 withdrawn). A row is on the sheet when it is first written; its status at kickoff
    is the last change before then. Lets the live record be read both ways: every bet ever
    flagged (what a bettor acting on the first word did) and only the bets still on the sheet
    at kickoff (the board's last word), so the news process can be judged.
ledger_results.csv (append-only, one row per graded row_id):
    row_id, graded_at, home_score, away_score, result (W/L/P), units (on one unit risked),
    close_line, close_prob, clv, close_book, close_novig, close_at
    close_at (added Dec 19, 2026, review item I5) is the closing snapshot's time (UTC); rows
    graded before were filled once by fill_close_at_once where the stored snapshots give the same
    close. close_prob is the sharp close carried to the bet's own line and price through the
    key-number curve (what clv is measured on); close_novig is the closing book's raw no-vig
    chance for the bet's side at its own closing line (power method on moneylines,
    proportional on spreads and totals, as bets.curves anchors them), and close_book names
    that book (Pinnacle, else the fallback that closed the game). Added Dec 4, 2026 (fix B2),
    backfilled on the rows graded before by scripts/backfill_close_novig.py. A moneyline's
    close_line is blank (before Dec 3, 2026 it held the game's closing total; the backfill
    cleared those).

Derivative bets (nflmodel/derivs.py, from Oct 30, 2026) are rows like any other, with market
"Team total" (side home_over, home_under, away_over, away_under; `line` the team's total),
"1H Spread", "1H Total" or "1H Moneyline". First-half rows are graded on the half-time score
(`halves` in grade; the row waits until it is on file) and carry no closing line value yet.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from . import bowls
from . import odds as O

COLS = ["row_id", "flagged_at", "season", "week", "game_id", "data_id", "kickoff", "market", "side", "pick", "tier",
        "book", "line", "odds", "odds_net", "ev", "stake", "anchor", "anchor_spread", "anchor_total",
        "model_margin", "model_total", "claim_ev", "claim_basis"]
STATUS_COLS = ["row_id", "at", "on_sheet"]
RES_COLS = ["row_id", "graded_at", "home_score", "away_score", "result", "units", "close_line", "close_prob", "clv",
            "close_book", "close_novig"]
# The live ledger's results add close_at, the closing snapshot's time (review item I5, Dec 19, 2026).
# Recommended and the Best Bets record keep RES_COLS.
LEDGER_RES_COLS = RES_COLS + ["close_at"]
CLOSE_FRESH_MIN = 60       # a close taken within this many minutes of kickoff counts as fresh (I5)
FLAG_TIERS = ("price", "opener", "wind")       # flagged even with no stake sized

# Second review F24 (Dec 29, 2026; Ryan's OK). A row's `kickoff` is the time saved when the bet was first
# logged: in college often a midnight placeholder, and in either league stale once a game is moved. The
# records read the schedule's own kickoff instead, handed over once per build (set_clock); the saved
# time is the fallback, and no ledger row is edited. The clock also holds the league's market snapshot
# times, because the market files store a price only when it changes: a close's `close_at` says when it
# last changed, and the last snapshot before kickoff says when it was last seen (fresh_age_min).
_CLOCK: dict = {"kickoffs": {}, "snaps": None}


def set_clock(kickoffs: dict | None = None, snapshots=None) -> None:
    """kickoffs: game id or data id -> kickoff (UTC); snapshots: the league's market snapshot times.
    Called by each pipeline before any record is read. With nothing set every record reads the saved
    kickoff and `close_at` alone, as before F24."""
    ko = {}
    for k, v in (kickoffs or {}).items():
        t = pd.Timestamp(v) if v is not None else pd.NaT
        if pd.isna(t):
            continue
        ko[str(k)] = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    _CLOCK["kickoffs"] = ko
    s = pd.to_datetime(pd.Series(list(snapshots)), utc=True, errors="coerce").dropna() if snapshots is not None and len(snapshots) else None
    _CLOCK["snaps"] = pd.DatetimeIndex(sorted(set(s))) if s is not None and len(s) else None


def real_kickoffs(x: pd.DataFrame) -> list:
    """Each row's kickoff as text: the schedule's (set_clock) by data id, then game id, else the saved one."""
    ko = _CLOCK["kickoffs"]
    if not ko or not len(x):
        return list(x["kickoff"])
    ids = [x[c].astype(str) if c in x.columns else [""] * len(x) for c in ("data_id", "game_id")]
    out = []
    for d, g, k in zip(ids[0], ids[1], x["kickoff"]):
        t = ko.get(d, ko.get(g))
        out.append(t.strftime("%Y-%m-%dT%H:%MZ") if t is not None else k)
    return out


def one_bet(x: pd.DataFrame) -> pd.DataFrame:
    """The ledger with each bet once: a game moved to another week gets a new game id, so its bets are
    flagged again under it (Outstanding tracker L4, Dec 31, 2026; Ryan's OK on the before-and-after). The
    first flag of a game (`data_id`), market and side is kept; no row in the file is changed."""
    if not len(x) or "data_id" not in x.columns:
        return x
    y = x.sort_values("flagged_at", kind="stable")
    again = y.duplicated(["data_id", "market", "side"]) & y["data_id"].notna()
    return x[~again.reindex(x.index)]


def last_seen(kickoff) -> pd.Timestamp | None:
    """The last market snapshot before `kickoff` (set_clock), or None when no snapshot times are set."""
    snaps = _CLOCK["snaps"]
    if snaps is None:
        return None
    try:
        k = pd.Timestamp(kickoff)
    except (TypeError, ValueError):
        return None
    if pd.isna(k):
        return None
    k = k.tz_localize("UTC") if k.tzinfo is None else k.tz_convert("UTC")
    i = snaps.searchsorted(k, side="left") - 1
    return snaps[i] if i >= 0 else None


def _read(path: Path, cols: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path, dtype={"row_id": str, "game_id": str, "data_id": str})
    for c in cols:
        if c not in df:
            df[c] = np.nan
    return df[cols]


def _taken(b: dict, g: dict) -> dict:
    """The book, line and price the bet would be placed at: the retail book with the best
    price (the one beating the sharp line, for a price bet); the anchor's own line and price
    only when no book quotes the side. Also the edge that made it a bet (`_claim`)."""
    if b.get("other_only") and b.get("books"):              # H-D1: logged at the other book's price, at no stake
        q = next((x for x in b["books"] if x["book"] == (b.get("other_beats") or {}).get("book")), None)
        if q:
            return {"book": q["book"], "line": q.get("line"), "odds": q["odds"], "odds_net": q.get("odds_net", q["odds"]),
                    "ev": q["ev"], "stake": 0.0, **_claim(b, q)}
    if b.get("books") and b.get("best") is not None:
        pick = (b.get("beats_sharp") if b.get("tier") == "price" and b.get("beats_sharp")
                else b.get("bucket_book") or b["best"])     # a bucket stake is placed at the book chosen on price (sheet.bucket_stakes)
        q = next((x for x in b["books"] if x["book"] == pick), None)
        if q:
            return {"book": q["book"], "line": q.get("line"), "odds": q["odds"], "odds_net": q.get("odds_net", q["odds"]),
                    "ev": q["ev"], "stake": q.get("stake", 0.0), **_claim(b, q)}
    mk, side = b["market"], b["side"]
    sp, to = g["market"]["spread"], g["market"]["total"]
    line = (-sp if side == "home" else sp) if mk == "Spread" else to if mk == "Total" else None
    return {"book": g.get("anchor") or "consensus", "line": line, "odds": b["odds"], "odds_net": b["odds"], "ev": b["ev"], "stake": b.get("stake", 0.0),
            "claim_ev": b["ev"], "claim_basis": "model"}


CLAIM_BASES = ("price", "bucket", "model")   # what `claim_ev` measures (fix H6, Dec 14, 2026)


def _claim(b: dict, q: dict) -> dict:
    """The edge that made the side a bet, at the quote it is logged at (fix H6, Dec 14, 2026; the
    record's "Claimed EV" used to be the model's `ev` for every kind):
      price   a price bet (and a side that beats the sharp line only at BetMGM): the book's price
              against Pinnacle's no-vig number, `ev_line`
      bucket  an opener or wind bet the model sizes nothing for: the bucket's own edge at this
              book (`sheet.bucket_ev`: the sharp line's chance plus the bucket's lift)
      model   anything else, and an opener or wind bet the model itself sized: the model's `ev`"""
    from . import sheet as SH
    if (b.get("other_only") or b.get("tier") == "price") and q.get("ev_line") is not None:
        return {"claim_ev": q["ev_line"], "claim_basis": "price"}
    if b.get("tier") in ("opener", "wind") and not float(q.get("stake") or 0) > 0:
        e = SH.bucket_ev(q, b.get("bucket_lift"))
        if e is not None:
            return {"claim_ev": e, "claim_basis": "bucket"}
    return {"claim_ev": q["ev"], "claim_basis": "model"}


def sheet_bets(g: dict) -> list[dict]:
    """A game's bets and its derivative sides together (both carry a tier)."""
    return list(g.get("bets") or []) + list(g.get("derivs") or [])


def flagged(b: dict) -> bool:
    """A bet the board records: a stake on the market-adjusted basis, a price or opener or
    wind flag (sized or not), a tracked model-tier side (no stake), or a side that beats the
    sharp line only at a book Ryan does not bet (`other_only`, H-D1; no stake)."""
    if b.get("other_only"):
        return True                 # beats the sharp line only at a book Ryan does not bet (H-D1): recorded, no stake
    if not b.get("tier"):
        return False
    stake = max(float(b.get("stake") or 0), max((float(q.get("stake") or 0) for q in b.get("books") or []), default=0.0))
    # `tracked`: a model-tier side that used to carry a small stake and no longer does
    # (sheet.model_no_stake); it is still recorded, at no stake, so the "Model edges" record goes on
    return stake > 0 or b.get("tier") in FLAG_TIERS or bool(b.get("tracked"))


def record(slate_games: list[dict], season: int, kickoffs: dict, path: Path, now: dt.datetime | None = None) -> int:
    """Append every newly flagged bet on games that have not kicked off. kickoffs: game id ->
    UTC Timestamp. Returns the rows added."""
    now = now or dt.datetime.now(dt.timezone.utc)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    have = set(_read(path, COLS)["row_id"]) if path.exists() else set()
    rows = []
    for g in slate_games:
        gid = str(g["id"])
        ko = kickoffs.get(g["id"], kickoffs.get(gid))
        if ko is None or pd.Timestamp(ko) <= pd.Timestamp(now):
            continue
        for b in sheet_bets(g):
            rid = f"{gid}|{b['market']}|{b['side']}"
            if rid in have or not flagged(b):
                continue
            t = _taken(b, g)
            if not t["stake"] and b.get("bucket_stake"):
                t["stake"] = b["bucket_stake"]          # sized from the bucket's record (sheet.bucket_stakes)
            rows.append({"row_id": rid, "flagged_at": stamp, "season": season, "week": g.get("week"), "game_id": gid,
                         "data_id": str(g.get("game_id", gid)), "kickoff": pd.Timestamp(ko).strftime("%Y-%m-%dT%H:%MZ"), "market": b["market"], "side": b["side"],
                         "pick": b["pick"], "tier": PRICE_OTHER if b.get("other_only") else (b.get("tier") or ""), **t,
                         "anchor": g.get("anchor"), "anchor_spread": g["market"]["spread"], "anchor_total": g["market"]["total"],
                         "model_margin": g["model"]["margin"], "model_total": g["model"]["total"]})
            have.add(rid)
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        widen_header(path, COLS)
        pd.DataFrame(rows, columns=COLS).to_csv(path, mode="a", header=not path.exists(), index=False)
    track(slate_games, kickoffs, path, now)
    return len(rows)


def widen_header(path: Path, cols: list[str]) -> bool:
    """Add new trailing columns to an append-only file written before they existed (fix H6, Dec 14,
    2026: `claim_ev`, `claim_basis`): the header gains the names and every older row gains empty
    fields, as text, so no existing value is reread or reformatted. Only when the file's columns
    are a leading part of `cols`; anything else is left alone. Returns whether it changed."""
    if not path.exists():
        return False
    lines = path.read_text().splitlines(keepends=True)
    if not lines:
        return False
    have = lines[0].rstrip("\r\n").split(",")
    if have == cols or have != cols[:len(have)]:
        return False
    extra = "," * (len(cols) - len(have))
    out = [",".join(cols) + "\n"] + [ln.rstrip("\r\n") + extra + "\n" for ln in lines[1:] if ln.strip()]
    path.write_text("".join(out))
    return True


def status_path(path: Path) -> Path:
    return path.with_name(path.stem + "_status.csv")


def _last_status(path: Path) -> dict:
    """{row_id: (on_sheet bool, at)} from the status log, the last change per row."""
    sp = status_path(path)
    if not sp.exists():
        return {}
    st = pd.read_csv(sp, dtype={"row_id": str, "at": str}).sort_values("at", kind="stable")
    return {r.row_id: (bool(int(r.on_sheet)), r.at) for r in st.itertuples(index=False)}


def track(slate_games: list[dict], kickoffs: dict, path: Path, now: dt.datetime | None = None) -> int:
    """For every ledger row whose game is on the board and has not kicked off, note when it
    leaves the sheet (no longer flagged) or comes back (ledger_status.csv). A game moved to another
    week is followed under its new id by its data id (L4). Returns the changes."""
    if not path.exists():
        return 0
    now = now or dt.datetime.now(dt.timezone.utc)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    led = _read(path, COLS)
    last = _last_status(path)
    games = {str(g["id"]): g for g in slate_games}
    by_data = {str(g["game_id"]): g for g in slate_games if g.get("game_id") is not None}
    changes = []
    for r in led.itertuples(index=False):
        g = games.get(str(r.game_id)) or by_data.get(str(r.data_id))
        if g is None:
            continue
        ko = kickoffs.get(g["id"], kickoffs.get(str(g["id"])))
        if ko is None or pd.Timestamp(ko) <= pd.Timestamp(now):
            continue
        b = next((x for x in sheet_bets(g) if x["market"] == r.market and x["side"] == r.side), None)
        on = bool(b is not None and flagged(b))
        if on != last.get(r.row_id, (True, None))[0]:
            changes.append({"row_id": r.row_id, "at": stamp, "on_sheet": int(on)})
    if changes:
        sp = status_path(path)
        pd.DataFrame(changes, columns=STATUS_COLS).to_csv(sp, mode="a", header=not sp.exists(), index=False)
    return len(changes)


def settle(market: str, side: str, line, margin: float, total: float, half: tuple | None = None) -> tuple[str, float] | None:
    """W/L/P and units on one unit risked at even money (the price is applied by the caller).
    margin and total are the game's; `half` is (half-time margin, half-time total) for the
    first-half markets, and None when it is not on file yet (the row is left ungraded).
    Team totals read the team's points from the margin and total."""
    if market.startswith("1H "):
        if half is None:
            return None
        margin, total = half
        market = market[3:]
    if market == "Team total":
        team, ou = side.split("_")
        pts = (total + margin) / 2 if team == "home" else (total - margin) / 2
        diff = (1 if ou == "over" else -1) * (pts - float(line))
    else:
        s = 1 if side in ("home", "over") else -1
        if market == "Spread":
            diff = s * margin + float(line)
        elif market == "Total":
            diff = s * (total - float(line))
        else:
            diff = s * margin
    return ("P", 0.0) if diff == 0 else ("L", -1.0) if diff < 0 else ("W", 1.0)


def grade(path: Path, results_path: Path, scores: dict, close: dict | None = None, curve=None,
          now: dt.datetime | None = None, halves: dict | None = None) -> int:
    """Append a result for every ledger row whose game has a final score and no result yet.
    scores: data game id (str) -> (home_score, away_score); close: data game id (str) -> the
    sharp book's closing quote (market.closing_quotes); curve(df) -> bets.curves(..., "line")
    for the CLV; halves: data game id (str) -> (home half-time score, away half-time score),
    for the first-half rows (one with no half-time score on file waits)."""
    return grade_frame(_read(path, COLS), results_path, scores, close, curve, now, halves, cols=LEDGER_RES_COLS)


def grade_frame(led: pd.DataFrame, results_path: Path, scores: dict, close: dict | None = None, curve=None,
                now: dt.datetime | None = None, halves: dict | None = None, cols: list[str] = RES_COLS) -> int:
    """grade() on rows already in hand (ledger columns: row_id, data_id, market, side, line,
    odds_net, anchor_spread, anchor_total); the Best Bets record (nflmodel/bestbets.py) uses it."""
    if led.empty:
        return 0
    done = set(_read(results_path, cols)["row_id"]) if results_path.exists() else set()
    now = now or dt.datetime.now(dt.timezone.utc)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    close = close or {}
    halves = halves or {}
    rows = []
    for r in led.itertuples(index=False):
        if r.row_id in done or r.data_id not in scores:
            continue
        hs, as_ = scores[r.data_id]
        if hs is None or as_ is None or (isinstance(hs, float) and np.isnan(hs)):
            continue
        margin, total = float(hs) - float(as_), float(hs) + float(as_)
        h = halves.get(r.data_id)
        half = (float(h[0]) - float(h[1]), float(h[0]) + float(h[1])) if h is not None and all(x is not None and not (isinstance(x, float) and np.isnan(x)) for x in h) else None
        settled = settle(r.market, r.side, r.line, margin, total, half)
        if settled is None:
            continue
        res, u = settled
        if res == "W":
            o = float(r.odds_net)
            u = round(o / 100 if o > 0 else 100 / -o, 4)
        cv = _clv(r, close.get(r.data_id), curve)
        rows.append({"row_id": r.row_id, "graded_at": stamp, "home_score": hs, "away_score": as_, "result": res, "units": u, **cv})
    if rows:
        _append_results(results_path, rows, cols)
    return len(rows)


def _append_results(results_path: Path, rows: list[dict], cols: list[str] = RES_COLS) -> None:
    """Append graded rows under RES_COLS. A file written before a column was added (close_book
    and close_novig, Dec 4, 2026) is first rewritten with the new columns empty, so the appended
    rows never run past its header; no existing value changes."""
    if results_path.exists():
        have = list(pd.read_csv(results_path, nrows=0).columns)
        if have != cols:
            _read(results_path, cols).to_csv(results_path, index=False)
    pd.DataFrame(rows, columns=cols).to_csv(results_path, mode="a", header=not results_path.exists(), index=False)


def _clv(r, close: dict | None, curve) -> dict:
    """The EV of the price taken at the sharp book's closing no-vig chance, carried to the
    bet's own line through the key-number curve (archive.closing_value, on the ledger's row)."""
    empty = {"close_line": None, "close_prob": None, "clv": None, "close_book": None, "close_novig": None, "close_at": None}
    if not close or curve is None:
        return empty
    mk, side = r.market, r.side
    need = {"Spread": ("spread_line", "home_spread_odds", "away_spread_odds"), "Total": ("total_line", "over_odds", "under_odds"),
            "Moneyline": ("home_moneyline", "away_moneyline")}.get(mk)
    if need is None or any(k not in close for k in need):          # derivative rows: no closing value yet
        return empty
    row = {"game_id": r.data_id, "spread_line": close.get("spread_line", r.anchor_spread), "total_line": close.get("total_line", r.anchor_total),
           **{k: close.get(k, np.nan) for k in ("home_spread_odds", "away_spread_odds", "over_odds", "under_odds", "home_moneyline", "away_moneyline")}}
    from . import bets as B
    cv = curve(pd.DataFrame([row]))
    line = None if mk == "Moneyline" else (-float(r.line) if (mk == "Spread" and side == "home") else float(r.line))
    p, push = B._side_prob(cv, 0, mk, side, line)
    # a moneyline has no closing line: it used to carry the game's closing total (fixed Dec 3, 2026)
    return {"close_line": close.get("spread_line") if mk == "Spread" else close.get("total_line") if mk == "Total" else None,
            "close_prob": round(p / (1 - push), 4), "clv": round(float(O.expected_value(p, float(r.odds_net), push)), 4),
            **raw_close(close, mk, side)}


def raw_close(close: dict | None, mk: str, side: str) -> dict:
    """The closing book's own no-vig chance for the bet's side at its own closing line, with no
    key-number curve (fix B2, Dec 4, 2026): power method on moneylines, proportional on spreads
    and totals, the way bets.curves anchors each market. Stored beside the curve-adjusted
    close_prob so the two can be compared; it is not used for clv or for picking bets."""
    out = {"close_book": None, "close_novig": None, "close_at": None}
    if not close:
        return out
    pair = {"Spread": ("home_spread_odds", "away_spread_odds", "home"), "Total": ("over_odds", "under_odds", "over"),
            "Moneyline": ("home_moneyline", "away_moneyline", "home")}.get(mk)
    if pair is None:
        return out
    a, b = close.get(pair[0], np.nan), close.get(pair[1], np.nan)
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return out
    if not (np.isfinite(a) and np.isfinite(b)):
        return out
    fa, fb = (O.no_vig_power if mk == "Moneyline" else O.no_vig)(a, b)
    p = float(fa if side == pair[2] else fb)
    if not np.isfinite(p):
        return out
    return {"close_book": close.get("close_book"), "close_novig": round(p, 4), "close_at": close.get("updated")}


DISC_COLS = ["row_id", "at", "ref", "flag_prob", "disc"]
DISC_MARKETS = ("Spread", "Total", "Moneyline")


def discovery_path(path: Path) -> Path:
    """The discovery log beside a ledger (ledger.csv -> ledger_discovery.csv)."""
    return path.with_name(path.stem + "_discovery.csv")


def discovery_needed(path: Path, results_path: Path) -> dict:
    """{row_id: (data_id, flagged_at as a UTC Timestamp)} for the graded game-line rows with no
    entry in the discovery log yet: the rows whose flag-time Pinnacle quote is still to be read."""
    led, res = _read(path, COLS), _read(results_path, RES_COLS)
    if led.empty or res.empty:
        return {}
    dp = discovery_path(path)
    done = set(_read(dp, DISC_COLS)["row_id"]) if dp.exists() else set()
    x = led[led["row_id"].isin(set(res.loc[res["result"].notna(), "row_id"])) & ~led["row_id"].isin(done)
            & led["market"].isin(DISC_MARKETS)]
    return {r.row_id: (str(r.data_id), pd.Timestamp(str(r.flagged_at), tz="UTC")) for r in x.itertuples(index=False)}


def fill_discovery(path: Path, results_path: Path, flag: dict, close: dict, curve, now: dt.datetime | None = None) -> int:
    """Append to the discovery log (ledger_discovery.csv, append-only) one entry per graded
    game-line row not logged yet: how far Pinnacle's own no-vig chance for the bet, at the bet's
    line and price, moved between the moment the board flagged it and kickoff ("Pinnacle moved
    our way", Nov 30, 2026). `disc` is the CLV at Pinnacle's close minus the CLV at Pinnacle's
    flag-time quote, both through the key-number curve (`_clv`); positive means Pinnacle came to
    the bet. flag: row_id -> Pinnacle's quote at flag time (market.quotes_at); close: data_id ->
    Pinnacle's own closing quote (market.closing_quotes with no fallback: DraftKings and FanDuel
    are not a sharp reference). A row with no Pinnacle quote at either time is logged with ref
    "none" and never looked at again. Returns the entries added."""
    need = discovery_needed(path, results_path)
    if not need or curve is None:
        return 0
    led = _read(path, COLS).set_index("row_id", drop=False)
    now = now or dt.datetime.now(dt.timezone.utc)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    rows = []
    for rid in need:
        r = led.loc[rid]
        fq, cq = flag.get(rid), close.get(str(r.data_id))
        a = _clv(r, fq, curve) if fq else None
        b = _clv(r, cq, curve) if cq else None
        if a and b and a["clv"] is not None and b["clv"] is not None:
            rows.append({"row_id": rid, "at": stamp, "ref": "pinnacle", "flag_prob": a["close_prob"], "disc": round(b["clv"] - a["clv"], 4)})
        else:
            rows.append({"row_id": rid, "at": stamp, "ref": "none", "flag_prob": None, "disc": None})
    dp = discovery_path(path)
    pd.DataFrame(rows, columns=DISC_COLS).to_csv(dp, mode="a", header=not dp.exists(), index=False)
    return len(rows)


def open_rows(path: Path, now: dt.datetime | None = None) -> dict:
    """{row_id: (data_id, flagged_at as a UTC Timestamp)} for the game-line rows whose game has
    not kicked off: the bets the sheet's "Pinnacle since flagged" note is read for (pin_moves)."""
    led = _read(path, COLS)
    if led.empty:
        return {}
    now = pd.Timestamp(now or dt.datetime.now(dt.timezone.utc))
    x = led[(pd.to_datetime(led["kickoff"], utc=True, errors="coerce") > now) & led["market"].isin(DISC_MARKETS)]
    return {r.row_id: (str(r.data_id), pd.Timestamp(str(r.flagged_at), tz="UTC")) for r in x.itertuples(index=False)}


def pin_moves(slate_games: list[dict], path: Path, flag: dict, now_q: dict, curve) -> int:
    """Put `pin_move` on each sheet bet that is in the ledger and that Pinnacle quoted both when it
    was flagged and now ("Pinnacle since flagged", Nov 30, 2026; display only): `ev`, the change
    in the CLV of the ledger's price between Pinnacle's flag-time quote and its current one (the
    same measure as fill_discovery, with now in place of the close); `pts`, Pinnacle's line move
    toward the bet for spreads and totals; `since`, the flag time (UTC). flag / now_q: row_id ->
    Pinnacle's quote (market.quotes_at). Returns the bets marked."""
    led = _read(path, COLS).set_index("row_id", drop=False)
    n = 0
    for g in slate_games:
        for b in sheet_bets(g):
            b.pop("pin_move", None)
            rid = f"{g['id']}|{b['market']}|{b['side']}"
            if rid not in led.index or rid not in flag or rid not in now_q:
                continue
            r = led.loc[rid]
            a, c = _clv(r, flag[rid], curve), _clv(r, now_q[rid], curve)
            if a["clv"] is None or c["clv"] is None:
                continue
            pts = None
            key = {"Spread": "spread_line", "Total": "total_line"}.get(r.market)
            if key and flag[rid].get(key) is not None and now_q[rid].get(key) is not None:
                d = float(now_q[rid][key]) - float(flag[rid][key])
                pts = round(d if r.side in ("home", "over") else -d, 1) + 0.0
            b["pin_move"] = {"ev": round(c["clv"] - a["clv"], 4), "pts": pts, "since": str(r.flagged_at)}
            n += 1
    return n


SPORTSBOOKS = ("draftkings", "fanduel")        # the sportsbooks Ryan bets: props, teasers, parlays and boosts live here

# The switch for Kalshi closing to Ryan (second review F19, his decision of Dec 29, 2026; Master M20).
# None = Kalshi is one of his books, as it has been since Nov 26, 2026, and nothing below changes anything.
# Set to "YYYY-MM-DD" (a US Eastern day) ONLY by his dated decision in claude/fix-decisions.md: from that
# day Kalshi is a price he sees, like BetMGM. It is still shopped and shown; it never qualifies, stakes or
# headlines a bet; and it has no "pay no more than" ceiling. Rows already in the records are not touched:
# a Kalshi bet flagged before that day still counts as his (`mine_mask`), one flagged on or after it does
# not. Kalshi reopening to him is a new dated decision: clear this and note the gap in CONVENTIONS.md.
KALSHI_UNTIL: str | None = None


def _et_day(when=None) -> str:
    """The US Eastern calendar day of `when` (a time, a "2026-12-29 14:05" UTC string as the records
    write it, or None for now), as YYYY-MM-DD; "" when it can't be read."""
    try:
        t = pd.Timestamp.now(tz="UTC") if when is None else pd.Timestamp(when)
        if t is pd.NaT:
            return ""
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        return t.tz_convert("America/New_York").strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return ""


def kalshi_mine(when=None) -> bool:
    """Is Kalshi one of Ryan's books at `when` (now when None)?"""
    if KALSHI_UNTIL is None:
        return True
    d = _et_day(when)
    return bool(d) and d < KALSHI_UNTIL           # a time that can't be read is not counted as his


def my_books(when=None) -> tuple:
    """The books that may make a bet, take a stake or headline a side at `when` (now when None)."""
    return SPORTSBOOKS + (("kalshi",) if kalshi_mine(when) else ())


def mine_mask(x: pd.DataFrame, at: str | None = None) -> pd.Series:
    """Which record rows were logged at one of Ryan's books AS OF THE DAY THEY WERE FLAGGED: DraftKings
    and FanDuel always, Kalshi until KALSHI_UNTIL. `at` is the row's time column (`flagged_at` in the
    ledger, `at` in the card record; found when not given). With KALSHI_UNTIL None this is exactly the
    old `book in MY_BOOKS`."""
    book = x["book"].astype(str).str.lower()
    if KALSHI_UNTIL is None:
        return book.isin(SPORTSBOOKS + ("kalshi",))
    col = at or next((c for c in ("flagged_at", "at") if c in x.columns), None)
    if col is None:
        return book.isin(my_books())
    day = x[col].map(lambda v: _et_day(v) if pd.notna(v) and str(v) else "")
    return book.isin(SPORTSBOOKS) | (book.eq("kalshi") & (day < KALSHI_UNTIL) & day.ne(""))


def books_text(joiner: str = "and", when=None) -> str:
    """His books in words, for page and alert text: "DraftKings, FanDuel and Kalshi" today."""
    return f"DraftKings, FanDuel {joiner} Kalshi" if kalshi_mine(when) else f"DraftKings {joiner} FanDuel"


MY_BOOKS = my_books()                          # everywhere he bets game lines NOW (Kalshi added Nov 26, 2026; priced after its
                                               # fee, `odds_net`). Code that chooses a book calls my_books(); a record uses mine_mask.


PRICE_NO_SHARP = "price_cons"                  # the record's name for a price bet flagged on a game the sharp book did not quote
PRICE_OTHER = "price_other"                    # beat the sharp line only at a book Ryan does not bet (BetMGM); logged at no stake
                                               # from Dec 13, 2026 (H-D1), its own kind so the price record and clv_guard hold his books only
NO_BOOK = "consensus"                          # the book logged when no sportsbook quoted the side (`_taken`)


def counted(x: pd.DataFrame) -> pd.Series:
    """Rows that count toward the record: those logged at a price a book offered. A row logged
    at the consensus line (no book quoted the side) is not a bet anyone could place, so it is
    listed, marked `counted: false`, and left out of every total and of the stake rule
    (`sheet.clv_guard`). Both boards, Dec 3, 2026."""
    return ~x["book"].astype(str).str.lower().eq(NO_BOOK)


def by_books(x: pd.DataFrame) -> dict:
    """The record split by where the bet would be placed: `mine` (DraftKings, FanDuel and
    Kalshi, where Ryan bets; Kalshi since Nov 26, 2026, applied to every row) and `other` (BetMGM). The other rows are still
    logged, since a price that beats the sharp line there says something about the method, but
    the record that counts for his betting is `mine`."""
    mine = mine_mask(x)
    return {"mine": _rec(x[mine]), "other": _rec(x[~mine])}


def _rec(x: pd.DataFrame, basis: str | None = None) -> dict:
    g = x[x["result"].notna()]
    w, l, p = int((g.result == "W").sum()), int((g.result == "L").sum()), int((g.result == "P").sum())
    staked = float(g["stake"].fillna(0).sum())
    profit = float((g["stake"].fillna(0) * g["units"]).sum())
    clv = g[g["clv"].notna()]
    return {"n": int(len(x)), "graded": int(len(g)), "w": w, "l": l, "p": p,
            "win_pct": round(w / (w + l), 4) if w + l else None,
            "units": round(float(g["units"].sum()), 2) if len(g) else 0.0,
            "roi": round(float(g["units"].mean()), 4) if len(g) else None,
            "staked": round(staked, 4), "profit": round(profit, 4),
            "return": round(profit / staked, 4) if staked > 0 else None,
            "clv_n": int(len(clv)), "clv": round(float(clv["clv"].mean()), 4) if len(clv) else None,
            "clv_se": round(float(clv["clv"].std(ddof=1) / np.sqrt(len(clv))), 4) if len(clv) > 1 else None,
            "beat_close": int((clv["clv"] > 0).sum()), **_claimed(x, basis), **_disc(g)}


TIER_BASIS = {"price": "price", PRICE_OTHER: "price", "opener": "bucket", "wind": "bucket"}   # what each kind's bets were claimed on


def _claimed(x: pd.DataFrame, basis: str | None = None) -> dict:
    """`claimed_ev`: the mean edge that made the rows bets (`claim`, set in `summary`; fix H6,
    Dec 14, 2026), over `claimed_n` rows, with `claimed_basis` (price, bucket, model, or mixed)
    and `model_ev`, the model's own mean EV that the column showed before. With `basis` (a kind's
    own, TIER_BASIS) only the rows claimed on it count, so a kind never mixes its own edge with
    the model's EV of rows logged before the column; none yet gives None. A frame with no
    `claim` (the Best Bets record) keeps the model's EV, as before."""
    if not len(x):
        return {"claimed_ev": None, "claimed_n": 0, "claimed_basis": basis, "model_ev": None}
    m = round(float(x["ev"].mean()), 4)
    if "claim" not in x:
        return {"claimed_ev": m, "claimed_n": int(len(x)), "claimed_basis": "model", "model_ev": m}
    y = x[x["claim_basis"] == basis] if basis else x
    bases = sorted(set(y["claim_basis"].dropna()))
    return {"claimed_ev": round(float(y["claim"].mean()), 4) if len(y) else None, "claimed_n": int(len(y)),
            "claimed_basis": basis or (bases[0] if len(bases) == 1 else "mixed"), "model_ev": m}


def _claims(x: pd.DataFrame) -> pd.DataFrame:
    """Each row's `claim` and `claim_basis` (fix H6). New rows carry them from `_taken`. A price
    row logged before the column (Dec 14, 2026) has its price edge rebuilt from what is already
    stored: the CLV of its price at Pinnacle's flag-time quote, through the same curve, is its
    `clv` less `disc` (`fill_discovery`), the `ev_line` the board saw when it flagged the bet up
    to the snapshot it read (`claim_derived`); the files are not changed. Anything else logged
    before keeps the model's `ev` (an opener or wind row's bucket rate at the time is not stored)."""
    x = x.copy()
    have = x["claim_ev"].notna()
    x["claim"] = x["claim_ev"].astype(float)
    x["claim_basis"] = x["claim_basis"].astype(object)
    x["claim_derived"] = False
    # disc was measured against Pinnacle's own close, so only where the graded close is Pinnacle's
    old_price = (~have & x["tier"].isin(("price", PRICE_OTHER)) & x["clv"].notna() & x["disc"].notna()
                 & x["close_book"].astype(str).str.lower().eq("pinnacle"))
    x.loc[old_price, "claim"] = (x.loc[old_price, "clv"].astype(float) - x.loc[old_price, "disc"].astype(float)).round(4)
    x.loc[old_price, "claim_basis"] = "price"
    x.loc[old_price, "claim_derived"] = True
    rest = x["claim"].isna()
    x.loc[rest, "claim"] = x.loc[rest, "ev"].astype(float)
    x.loc[rest, "claim_basis"] = "model"
    return x


def _disc(g: pd.DataFrame) -> dict:
    """Pinnacle moved our way (fill_discovery): the average move, its standard error and how many
    moved toward the bet, over the graded rows Pinnacle quoted at both times."""
    d = g[g["disc"].notna()]["disc"].astype(float) if "disc" in g else pd.Series(dtype=float)
    return {"disc_n": int(len(d)), "disc": round(float(d.mean()), 4) if len(d) else None,
            "disc_se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4) if len(d) > 1 else None,
            "disc_toward": int((d > 0.0005).sum())}


def summary(path: Path, results_path: Path) -> dict:
    """The ledger with its results for data.json: rows (newest first, each with `kept`: still on
    the sheet at kickoff, and `counted`: logged at a book's price) and records overall, for the
    rows kept and withdrawn, by tier, by market and by week. Every record is over the counted
    rows only (`counted`); `not_counted` is the record of the rest, for the page's note."""
    led = one_bet(_read(path, COLS))
    if led.empty:
        empty = _rec(led.assign(result=np.nan, units=np.nan, clv=np.nan, claim=np.nan))
        return {"since": None, "rows": [], "all": empty, "kept": empty, "withdrawn": empty, "not_counted": empty, "by_tier": {}, "by_market": {}, "by_week": []}
    res = _read(results_path, RES_COLS)
    x = led.merge(res.drop(columns=["graded_at"]), on="row_id", how="left")
    # college bowls: graded, but left out of every record and not listed (Ryan, Dec 20, 2026; nflmodel/bowls.py)
    x = bowls.drop_bowls(x)
    dp = discovery_path(path)
    disc = _read(dp, DISC_COLS) if dp.exists() else pd.DataFrame(columns=DISC_COLS)
    x = x.merge(disc[["row_id", "disc"]].drop_duplicates("row_id"), on="row_id", how="left")
    x["tier"] = x["tier"].fillna("").replace("", "model")
    # price bets flagged against the consensus line (no Pinnacle quote; the sheet stopped flagging
    # them Dec 3, 2026, sheet.annotate) are their own kind in every record, so "Price beats
    # Pinnacle" and its stake rule (sheet.clv_guard reads by_tier) hold only bets that did
    x.loc[(x["tier"] == "price") & (x["anchor"].astype(str).str.lower() == NO_BOOK), "tier"] = PRICE_NO_SHARP
    x = _claims(x)
    x["kickoff"] = real_kickoffs(x)               # F24: the schedule's kickoff, not the one saved when the bet was logged
    # on the sheet at kickoff: the last status change before kickoff (none: it never left)
    sp = status_path(path)
    st = pd.read_csv(sp, dtype={"row_id": str, "at": str}) if sp.exists() else pd.DataFrame(columns=STATUS_COLS)
    ko = dict(zip(x["row_id"], x["kickoff"].astype(str)))
    st = st[[str(a).replace(" ", "T") < str(ko.get(rid, "9999")).replace("Z", "") for rid, a in zip(st["row_id"], st["at"])]] if len(st) else st
    last = st.sort_values("at", kind="stable").groupby("row_id")["on_sheet"].last() if len(st) else pd.Series(dtype=int)
    x["kept"] = x["row_id"].map(lambda r: bool(int(last[r])) if r in last.index else True)
    x["counted"] = counted(x)
    every, x = x, x[x["counted"]]
    out = {"since": str(led["flagged_at"].min())[:10], "all": _rec(x), "not_counted": _rec(every[~every["counted"]]),
           "kept": _rec(x[x["kept"]]), "withdrawn": _rec(x[~x["kept"]]),
           "by_tier": {t: _rec(y, TIER_BASIS.get(t)) for t, y in x.groupby("tier")},
           "by_market": {m: _rec(y) for m, y in x.groupby("market")},
           "by_books": by_books(x),
           "by_week": [{"season": int(s), "week": int(w), **_rec(y)} for (s, w), y in x.groupby(["season", "week"])]}
    rows = every.sort_values(["kickoff", "game_id", "market", "side"], ascending=[False, True, True, True])
    out["rows"] = [{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()}
                   for r in rows.drop(columns=["anchor_spread", "anchor_total", "model_margin", "model_total", "claim_ev"]).to_dict("records")]
    return out


def close_age_min(kickoff, close_at) -> float | None:
    """Minutes from the close's snapshot to kickoff (I5); None when either is missing."""
    try:
        k, c = pd.Timestamp(kickoff), pd.Timestamp(close_at)
    except (TypeError, ValueError):
        return None
    if pd.isna(k) or pd.isna(c):
        return None
    k = k.tz_localize("UTC") if k.tzinfo is None else k.tz_convert("UTC")
    c = c.tz_localize("UTC") if c.tzinfo is None else c.tz_convert("UTC")
    return (k - c).total_seconds() / 60


def fresh_age_min(kickoff, close_at) -> float | None:
    """Minutes before kickoff that the close was last seen (F24): the later of `close_at` (when the
    closing price last changed) and the last market snapshot before kickoff (last_seen). None when the
    row has no close time. Without snapshot times it is close_age_min."""
    a = close_age_min(kickoff, close_at)
    if a is None:
        return None
    seen = last_seen(kickoff)
    if seen is None:
        return a
    b = close_age_min(kickoff, seen)
    return a if b is None else min(a, b) if a >= 0 else a


def fill_close_at_once(path: Path, results_path: Path, close: dict, mark: Path, now: dt.datetime | None = None) -> dict | None:
    """One-time fill of close_at on rows graded before Dec 19, 2026 (review item I5; Ryan's OK).
    Only the blank close_at cell is written, and only where today's closing lookup gives the same
    close the row was graded on (same close_book and close_novig within 0.0001); any other row
    stays blank. Every other value of every row is unchanged (checked before writing). Writes
    `mark` (counts) so it runs once; returns the counts, or None when already done."""
    if mark.exists() or not results_path.exists():
        return None
    res = pd.read_csv(results_path, dtype=str, keep_default_na=False)
    before = res.copy()
    if "close_at" not in res.columns:
        res["close_at"] = ""
    led = _read(path, COLS)[["row_id", "data_id", "market", "side"]]
    m = res.merge(led, on="row_id", how="left")
    n = {"rows": len(res), "had": 0, "filled": 0, "no_close": 0, "differs": 0}
    for i, r in m.iterrows():
        if res.at[i, "close_at"]:
            n["had"] += 1
            continue
        q = (close or {}).get(r["data_id"]) if isinstance(r["data_id"], str) else None
        if not q or not r["close_book"]:
            n["no_close"] += 1
            continue
        rc = raw_close(q, r["market"], r["side"])
        try:
            same = rc["close_book"] == r["close_book"] and abs(float(rc["close_novig"]) - float(r["close_novig"])) < 1e-4
        except (TypeError, ValueError):
            same = False
        if not same or not rc.get("close_at"):
            n["differs"] += 1
            continue
        res.at[i, "close_at"] = rc["close_at"]
        n["filled"] += 1
    cols = [c for c in before.columns]
    assert res[cols].equals(before[cols]), "close_at fill would change another column"
    assert len(res) == len(before)
    res = res[[c for c in LEDGER_RES_COLS if c in res.columns] + [c for c in res.columns if c not in LEDGER_RES_COLS]]
    res.to_csv(results_path, index=False)
    n["done_at"] = (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%d %H:%M")
    mark.parent.mkdir(parents=True, exist_ok=True)
    import json
    mark.write_text(json.dumps(n, indent=1) + "\n")
    return n
