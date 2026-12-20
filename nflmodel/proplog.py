"""The prop log: what we priced, what the books offered, what happened.

  data/props/prop_log/         append-only, one file per week (2026-W51.csv: the UTC ISO week of
                               each row's `time`; a single prop_log.csv until Dec 18, 2026,
                               review item B1, because GitHub refuses files over 100 MB).
                               Read it with read_log() only. One row per run x player x market x line x
                               side: the time, every book's price, the vig-free market
                               chance (scaling and power), ours, the edge, EV, stake,
                               whether it was flagged and why not. Rows are never edited.
  data/props/prop_log_tags.csv append-only. The market-only tags (propmarket.market_tags:
                               book gap, middle, ladder gap, the book, the side to take) by
                               row_id, for log rows that carry one. A sibling file, as
                               prop_log_new.csv, because the log's own header is fixed:
                               a column added to LOG_COLS is written only to a log file
                               whose header has it (`_append` writes the columns the file
                               was created with), so rows never go out of step with the
                               header, and old rows carry no tags.
  data/props/prop_results.csv  append-only. One row per graded log row (by row_id): the
                               result and, for flagged bets, the closing price and the
                               closing line value.
  data/props/snapshots.csv     which events have had their pricing ("flag") and closing
                               ("close") snapshot, so credits are not spent twice.
  data/props/weekly_summary.csv  rebuilt from the two logs on every grading run.
  data/props/summary.json        the same, plus calibration of the live probabilities.

Closing line value is the early test of a real edge: wins and losses take hundreds of
bets to mean anything, but beating the closing price shows up much sooner.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json

import numpy as np
import pandas as pd

from . import config as C, odds as O, players_data as PD, propdist as D

DIR = C.DATA / "props"
LOG = DIR / "prop_log.csv"               # the single file until Dec 18, 2026 (B1): split once into LOG_DIR
LOG_DIR = DIR / "prop_log"               # one file per UTC ISO week of each row's `time` (2026-W51.csv); code uses _log_dir()
LOG_SIZE_WARN_MB = 80                    # GitHub refuses files over 100 MB
LOG_NEW = DIR / "prop_log_new.csv"       # our chance from the new projections, by row_id (append-only)
LOG_TAGS = DIR / "prop_log_tags.csv"     # market-only tags by row_id (append-only; Oct 2026)
RESULTS = DIR / "prop_results.csv"
SNAPS = DIR / "snapshots.csv"
WEEKLY = DIR / "weekly_summary.csv"
SUMMARY = DIR / "summary.json"

LOG_COLS = ["row_id", "time", "snapshot", "season", "week", "game_id", "event_id", "commence", "player_id", "player",
            "team", "pos", "market", "stat", "line", "side", "proj", "books", "n_books", "sharp", "one_sided", "hold",
            "books_market", "price", "book", "fair", "fair_scaled", "our_p", "our_push", "edge", "ev", "kelly", "stake", "flagged",
            "why_not", "role_clear", "status"]
NEW_COLS = ["row_id", "proj_new", "our_p_new", "our_push_new", "edge_new", "ev_new"]
TAG_COLS = ["row_id", "book_gap", "middle", "ladder_gap", "tag_book", "take"]
RES_COLS = ["row_id", "graded", "actual", "result", "profit_flat", "close_line", "close_price", "close_fair",
            "clv_fair", "clv_ev", "clv_note"]


def _now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def row_id(*parts) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


def _header(path) -> list[str] | None:
    """The columns an existing append-only file was created with (None if it is new)."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open(newline="") as f:
        return next(csv.reader(f))


def _week_of(t: str) -> str:
    """'2026-12-18 13:30:25' -> '2026-W51' (the UTC ISO week of a log row's `time`)."""
    y, w, _ = dt.datetime.strptime(str(t)[:19], "%Y-%m-%d %H:%M:%S").isocalendar()
    return f"{y}-W{w:02d}"


def _read(path) -> str:
    """A file's text with its line endings kept (Path.read_text(newline=...) needs Python 3.13; the Actions run 3.12)."""
    with open(path, newline="") as fh:
        return fh.read()


def _log_dir():
    """The weekly-file folder: LOG without its .csv (so a test that points LOG elsewhere moves both)."""
    return LOG.with_suffix("")


def log_files(directory=None) -> list:
    """The weekly log files in order (oldest first); the old single file if not split yet."""
    d = _log_dir() if directory is None else directory
    if d.is_dir():
        return sorted(d.glob("*.csv"))
    old = d.parent / (d.name + ".csv")
    return [old] if old.exists() else []


def log_text(directory=None) -> str:
    """The whole log as one CSV text: the header once, then every weekly file's rows in order.
    Rows are written in time order, so this is exactly the old single file (checked Dec 18, 2026)."""
    out, head = [], None
    for f in log_files(directory):
        lines = _read(f).splitlines(keepends=True)
        if not lines:
            continue
        if head is None:
            head = lines[0]
            out.append(head)
        elif lines[0] != head:
            raise ValueError(f"{f.name}: header differs from the first weekly file")
        out.extend(lines[1:])
    return "".join(out)


def split_log_once() -> int:
    """One-time (B1, Dec 18, 2026): split the single prop_log.csv into weekly files, check the
    weekly files join back to the old file byte for byte, then delete it. Returns rows moved
    (0 if already done). The append-only rows are not touched."""
    if not LOG.exists():
        return 0
    raw = _read(LOG)
    lines = raw.splitlines(keepends=True)
    if len(lines) < 2:          # empty or header only: nothing to move; _log_file_for takes its header
        return 0
    head, weeks = lines[0], {}
    for ln in lines[1:]:
        weeks.setdefault(_week_of(next(csv.reader([ln]))[1]), []).append(ln)
    _log_dir().mkdir(parents=True, exist_ok=True)
    if any(_log_dir().glob("*.csv")):
        raise SystemExit(f"{_log_dir()} already has files and {LOG.name} still exists: fix by hand")
    for wk, rows in weeks.items():
        (_log_dir() / f"{wk}.csv").write_text(head + "".join(rows), newline="")
    if log_text() != raw:
        for f in _log_dir().glob("*.csv"):
            f.unlink()
        raise SystemExit(f"{LOG.name}: weekly files don't join back to the old file; nothing changed")
    LOG.unlink()
    n = len(lines) - 1
    print(f"prop log: split {n} rows into {len(weeks)} weekly files under {_log_dir().name}/, checked; {LOG.name} removed")
    return n


def _log_file_for(t: str):
    """The weekly file a row written at `t` goes in, created with the log's fixed header."""
    f = _log_dir() / f"{_week_of(t)}.csv"
    if not f.exists():
        prev = log_files()
        head = _header(prev[-1]) if prev else None
        _log_dir().mkdir(parents=True, exist_ok=True)
        with f.open("w", newline="") as fh:
            csv.writer(fh).writerow(head or LOG_COLS)
        if LOG.exists() and len(_read(LOG).splitlines()) < 2:
            LOG.unlink()        # a header-only old file: its header now lives in the weekly file
    return f


def _append(path, cols, rows: list[dict]):
    """Append rows. An existing file keeps its own header: columns it was created without
    are not written to it (a new column goes to new files only), so rows always line up."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    have = _header(path)
    new = have is None
    cols = cols if new else have
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({c: _fmt(r.get(c)) for c in cols})


def _fmt(v):
    if isinstance(v, dict):
        return json.dumps(v, separators=(",", ":"))
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else round(float(v), 5)
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    return "" if v is None else v


def game_week(game_id, default=None):
    """The NFL week in a board game id ("2026_14_MIN_NE" -> 14), else `default` (open item A12, Dec 15,
    2026). The log's `week` column is this from Dec 15, 2026; rows before then carry the board's week at
    the time, one less for 6,803 rows priced before the board turned over, so readers take it from here."""
    try:
        return int(str(game_id).split("_")[1])
    except (IndexError, ValueError):
        return default


def append_priced(priced: pd.DataFrame, snapshot: str, season: int, week: int) -> int:
    """Append priced sides to the log. Rows that carry our_p_new also go to the new-projection
    log, under the same row_id. Each row's `week` is its game's (game_week), not the board's: the
    daily run prices next week's games before the board turns over (open item A12)."""
    if priced is None or priced.empty:
        return 0
    t = _now()
    rows = []
    for r in priced.to_dict("records"):
        r.update(time=t, snapshot=snapshot, season=season, week=game_week(r.get("game_id"), week))
        r["row_id"] = row_id(t, snapshot, r["game_id"], r["player_id"], r["market"], r["line"], r["side"])
        rows.append(r)
    split_log_once()
    out = _log_file_for(t)
    _append(out, LOG_COLS, rows)
    if out.stat().st_size > LOG_SIZE_WARN_MB * 1e6:
        print(f"WARNING: {out.relative_to(C.DATA.parent)} is {out.stat().st_size / 1e6:.1f} MB "
              "(GitHub refuses files over 100 MB): split the prop log more finely")
    new = [r for r in rows if r.get("our_p_new") is not None and not (isinstance(r.get("our_p_new"), float) and np.isnan(r["our_p_new"]))]
    _append(LOG_NEW, NEW_COLS, new)
    tagged = [r for r in rows if _text(r.get("book_gap")) or _text(r.get("tag_book"))]   # rows with a tag
    _append(LOG_TAGS, TAG_COLS, tagged)
    return len(rows)


def _text(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


def read_log(**kw) -> pd.DataFrame:
    """The whole prop log (every weekly file, B1). Keyword arguments go to pd.read_csv."""
    text = log_text()
    if not text:
        return pd.DataFrame(columns=LOG_COLS)
    kw.setdefault("dtype", {"player_id": str})
    return pd.read_csv(io.StringIO(text), **kw)


def read_new() -> pd.DataFrame:
    return pd.read_csv(LOG_NEW) if LOG_NEW.exists() else pd.DataFrame(columns=NEW_COLS)


def read_tags() -> pd.DataFrame:
    return pd.read_csv(LOG_TAGS, dtype={"book_gap": str, "tag_book": str, "take": str}) if LOG_TAGS.exists() else pd.DataFrame(columns=TAG_COLS)


def read_results() -> pd.DataFrame:
    return pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame(columns=RES_COLS)


def snapshots() -> pd.DataFrame:
    return pd.read_csv(SNAPS) if SNAPS.exists() else pd.DataFrame(columns=["event_id", "kind", "time", "markets", "rows"])


def record_snapshot(event_id, kind, markets, nrows):
    _append(SNAPS, ["event_id", "kind", "time", "markets", "rows"],
            [{"event_id": event_id, "kind": kind, "time": _now(), "markets": " ".join(markets), "rows": nrows}])


# --------------------------------------------------------------------------
# Grading
# --------------------------------------------------------------------------

# rush_yds and carries are settled on the official line, kneel-downs included (players_data.SETTLE);
# a box-score cache without the kneel columns grades without them, as before Nov 9, 2026
STAT_COLS = {"rec_yds": ["rec_yds"], "receptions": ["receptions"], "rush_yds": ["rush_yds", "kneel_yds"], "carries": ["carries", "kneels"],
             "pass_yds": ["pass_yds"], "pass_att": ["pass_att"], "completions": ["completions"], "pass_td": ["pass_td"],
             "ints": ["ints"], "anytime_td": ["rec_td", "rush_td"]}
SETTLE_EXTRA = PD.SETTLE_EXTRA   # pass_att + spikes, anytime_td + other_td, from settle_extra_<season>.csv (G7)


def outcomes(seasons) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Box scores and game-day availability from the board's caches (refreshed daily by
    the Update board run)."""
    pg, av = [], []
    for s in seasons:
        p = C.CACHE / f"player_games_{s}.csv"
        a = C.CACHE / f"player_avail_{s}.csv"
        if p.exists():
            pg.append(pd.read_csv(p, dtype={"player_id": str}))
        if a.exists():
            av.append(pd.read_csv(a, dtype={"player_id": str}))
    return (pd.concat(pg, ignore_index=True) if pg else pd.DataFrame(),
            pd.concat(av, ignore_index=True) if av else pd.DataFrame())


# An active player with no box-score line is graded as a zero only if the snap counts show him on the
# field (any snap: offense, defense or special teams); with no snap the books void the prop (FanDuel:
# void "only when a player does not play a snap"; DraftKings: one snap). Fix B1, Dec 4, 2026.
NO_SNAP_WAIT_DAYS = 7     # how long to wait for a game's snap counts; after that, void (B17, Dec 19, 2026)


def snap_info(seasons) -> tuple[set, set, set]:
    """From the board's snap-count caches (nflverse, refreshed daily): the (game_id, player_id) pairs
    that took any snap, the games the counts cover, and the players with a pfr id (only they can be
    matched to the counts, so only their absence means no snap)."""
    pairs, games = set(), set()
    for s in seasons:
        f = C.CACHE / f"snaps_{int(s)}.csv"
        if f.exists():
            x = pd.read_csv(f, dtype={"player_id": str}, usecols=["game_id", "player_id"])
            pairs |= set(zip(x["game_id"], x["player_id"]))
            games |= set(x["game_id"])
    bio = C.CACHE / "bio.csv"
    ids = set()
    if bio.exists():
        b = pd.read_csv(bio, dtype={"player_id": str}, usecols=["player_id", "pfr_id"])
        ids = set(b.loc[b["pfr_id"].notna(), "player_id"])
    return pairs, games, ids


def no_stats_status(r: dict, snaps: tuple[set, set, set], now: dt.datetime | None = None) -> str:
    """For an active player with no box-score line: 'zero' (he played and recorded nothing, or his
    snaps can't be checked), 'void' (the snap counts cover the game and he isn't in them, or they
    still don't cover it NO_SNAP_WAIT_DAYS after kickoff) or 'wait' (the game's snap counts aren't
    in yet). Until Dec 19, 2026 the last case graded as a zero; Prop Ladder and the books void it
    (review item B17). No 2026 game had reached it: every logged game was in the snap counts."""
    pairs, games, ids = snaps
    key = (r["game_id"], str(r["player_id"]))
    if key in pairs or str(r["player_id"]) not in ids:
        return "zero"
    if r["game_id"] in games:
        return "void"
    now = now or dt.datetime.now(dt.timezone.utc)
    kick = pd.to_datetime(r.get("commence") or r.get("time"), utc=True, errors="coerce")
    if pd.notna(kick) and now - kick.to_pydatetime() < dt.timedelta(days=NO_SNAP_WAIT_DAYS):
        return "wait"
    return "void"


class Settle:
    """Did he play, and what did he record: the one rule every NFL prop settlement uses (the prop
    log, the Props pages' refresh lines and the Parlays record's prop legs; fix H7, Dec 14, 2026).

    status() returns 'pending' (the game isn't in the box scores yet), 'box' (he has a box-score
    line), 'zero' (active, no stat line, and on the field or not checkable: a real 0), 'void' (not
    active, or active with no snap of any kind) or 'wait' (active, no stats, snap counts not in yet).
    The box scores, availability and snap counts are read once, the snap counts only when needed."""

    def __init__(self, seasons):
        self.seasons = sorted({int(s) for s in seasons})
        pg, av = outcomes(self.seasons)
        self.box = pg.set_index(["game_id", "player_id"]) if len(pg) else pd.DataFrame()
        ex = [pd.read_csv(f, dtype={"player_id": str}) for s in self.seasons
              if (f := C.CACHE / f"settle_extra_{s}.csv").exists()]
        ex = pd.concat(ex, ignore_index=True) if ex else pd.DataFrame(columns=["game_id", "player_id", "spikes", "other_td"])
        self.extra = ex.groupby(["game_id", "player_id"])[["spikes", "other_td"]].sum()   # fix G7, Dec 16, 2026
        self.games = set(pg["game_id"]) if len(pg) else set()
        a = av[av["active"] == 1] if len(av) else av
        self.act = set(zip(a["season"], a["week"], a["team"], a["player_id"])) if len(a) else set()
        self._snaps = None

    def status(self, game_id, player_id, season, week, teams, commence=None, now=None) -> str:
        week = game_week(game_id, week)                 # the game's week, whatever the row says (A12)
        if game_id not in self.games:
            return "pending"
        pid = str(player_id)
        if (game_id, pid) in self.box.index or ((game_id, pid) in self.extra.index and self.extra.loc[(game_id, pid), "other_td"] > 0):
            return "box"                                # a return or fumble-recovery TD is a played game too (G7)
        if not any((int(season), int(week), t, pid) in self.act for t in teams):
            return "void"                               # not active: the books void it
        if self._snaps is None:
            self._snaps = snap_info(self.seasons)
        return no_stats_status({"game_id": game_id, "player_id": pid, "commence": commence}, self._snaps, now)

    def value(self, game_id, player_id, stat) -> float:
        """The settled number: the box score (kneel-downs counted on rushing, STAT_COLS) plus, from
        settle_extra, spikes on pass attempts and return / fumble-recovery TDs on anytime TD
        (SETTLE_EXTRA, fix G7, Dec 16, 2026); 0 with neither."""
        key = (game_id, str(player_id))
        y = 0.0
        if key in self.box.index:
            cols = [c for c in STAT_COLS[stat] if c in self.box.columns]
            y = float(self.box.loc[[key], cols].sum(axis=1).sum())
        extra = SETTLE_EXTRA.get(stat)
        if extra and key in self.extra.index:
            y += float(self.extra.loc[key, extra])
        return y


def grade() -> int:
    """Grade every logged pricing row whose game is in the box scores and that has no result
    yet. A player who did not play (not active, no stats) is 'void', as the books settle it; so is
    an active player with no stats whom the snap counts show never took a snap (no_stats_status).
    The rule is Settle's, shared with the Props pages and the Parlays record."""
    log = read_log()
    if log.empty:
        return 0
    done = set(read_results()["row_id"])
    todo = log[(log["snapshot"] == "flag") & ~log["row_id"].isin(done)]
    if todo.empty:
        return 0
    st = Settle(todo["season"].dropna().astype(int).unique())
    if not st.games:
        return 0
    todo = todo[todo["game_id"].isin(st.games)]
    close = log[log["snapshot"] == "close"]
    out = []
    for r in todo.to_dict("records"):
        rec = grade_row(r, st, close)
        if rec is not None:
            out.append(rec)
    _append(RESULTS, RES_COLS, out)
    return len(out)


def grade_row(r: dict, st: "Settle", close: pd.DataFrame) -> dict | None:
    """One pricing row's result and closing line value; None while it waits for snap counts.
    Shared by grade() and the one-time regrades (scripts/regrade_wrong_week.py)."""
    status = st.status(r["game_id"], r["player_id"], r["season"], r["week"], [r["team"]],
                       commence=r.get("commence") or r.get("time"))
    if status == "wait":
        return None
    rec = {"row_id": r["row_id"], "graded": _now()}
    if status == "void":
        rec.update(result="void", profit_flat=0.0)
        return rec
    y = st.value(r["game_id"], r["player_id"], r["stat"])
    line = float(r["line"])
    win = y > line if r["side"] == "over" else y < line
    push = y == line
    dec = float(O.american_to_decimal(r["price"]))
    rec.update(actual=y, result="push" if push else ("win" if win else "loss"),
               profit_flat=0.0 if push else (dec - 1 if win else -1.0))
    # closing line value, for the side we priced
    c = close[(close["game_id"] == r["game_id"]) & (close["player_id"] == r["player_id"]) &
              (close["market"] == r["market"]) & (close["side"] == r["side"])]
    if len(c):
        c = c.sort_values("time")
        same = c[np.isclose(c["line"].astype(float), line)]
        if len(same):
            cl = same.iloc[-1]
            cf = float(cl["fair"])
            note = "same line"
        elif str(r["market"]).endswith("_alternate"):
            # an alternate rung with no closing quote at its own line: each rung is its own bet, so
            # there is no close to carry from (the last close row was an arbitrary rung, a median
            # 84 yds away, and carrying across it measured the model against itself). CLV is left
            # blank, as recommended.prop_close does. Fix G7, Dec 16, 2026.
            rec.update(clv_note="no close at this rung")
            return rec
        else:
            cl = c.iloc[-1]
            # the main line moved: carry its fair chance to our line with our own
            # distribution's difference between the two lines
            cf = min(max(float(cl["fair"]) + (float(r["our_p"]) - float(cl["our_p"])), 0.0), 1.0)   # still a probability
            note = f"line moved to {cl['line']}; fair price carried to {line} with the model"
        rec.update(close_line=cl["line"], close_price=cl["price"], close_fair=round(cf, 5),
                   clv_fair=round(cf - float(r["fair"]), 5),
                   clv_ev=round(cf * (dec - 1) - (1 - cf - float(r["our_push"] or 0)), 5), clv_note=note)
    return rec


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def summarize() -> dict:
    log, res = read_log(), read_results()
    if log.empty or res.empty:
        return {}
    x = log[log["snapshot"] == "flag"].merge(res, on="row_id", how="inner")
    x = x[x["result"] != "void"]
    # one pricing per side per prop: the first time it was priced
    x = x.sort_values("time").drop_duplicates(["game_id", "player_id", "market", "line", "side"])
    x["hit"] = (x["result"] == "win").astype(float)
    x["week"] = x["game_id"].map(game_week).fillna(x["week"])     # the game's week (A12)
    bets = x[x["flagged"] == 1].copy()
    bets["profit_stake"] = bets["profit_flat"] * bets["stake"]
    weeks = []
    for (s, w), b in bets.groupby(["season", "week"]):
        weeks.append(_line(b, {"season": int(s), "week": int(w)}))
    WEEKLY.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(weeks).to_csv(WEEKLY, index=False)
    decided = x[x["result"] != "push"]
    p_dec = decided["our_p"] / (1 - decided["our_push"].fillna(0))      # chance of winning, given no push
    cal = {"n": int(len(decided)), "note": "every side priced at its first pricing, flagged or not; pushes left out",
           "brier": round(D.brier(p_dec, decided["hit"]), 5) if len(decided) else None,
           "brier_market": round(D.brier(decided["fair"], decided["hit"]), 5) if len(decided) else None,
           "table": D.calibration_table(p_dec, decided["hit"]) if len(decided) else []}
    out = {"updated": _now(), "all": _line(bets, {}), "weeks": weeks, "calibration_all_priced_sides": cal}
    SUMMARY.write_text(json.dumps(out, indent=1, default=float))
    return out


def _line(b: pd.DataFrame, head: dict) -> dict:
    w, l, p = int((b["result"] == "win").sum()), int((b["result"] == "loss").sum()), int((b["result"] == "push").sum())
    clv = b["clv_ev"].dropna() if "clv_ev" in b else pd.Series(dtype=float)
    return dict(head, bets=int(len(b)), record=f"{w}-{l}-{p}", units_flat=round(float(b["profit_flat"].sum()), 3),
                return_flat=round(float(b["profit_flat"].mean()), 4) if len(b) else None,
                bankroll_change=round(float(b["profit_stake"].sum()), 4) if "profit_stake" in b and len(b) else 0.0,
                avg_edge=round(float(b["edge"].mean()), 4) if len(b) else None,
                clv_bets=int(len(clv)), avg_clv_ev=round(float(clv.mean()), 4) if len(clv) else None,
                beat_close=round(float((clv > 0).mean()), 3) if len(clv) else None)
