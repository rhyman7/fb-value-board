"""Game lines from several books, including a sharp reference, for both boards.

Why. The boards' projections are anchored to one number: the nflverse consensus (NFL) or
ESPN's scoreboard book (college). Neither is a sharp price. Pinnacle is the low-margin book
that most of the market is priced from, so anchoring to its no-vig price and shopping
DraftKings, FanDuel, BetMGM and Kalshi for anything that beats it is the standard way to
find +EV bets without needing the model to beat the market at all. The model then adds on top.

What. One call per league to The Odds API's /sports/{sport}/odds (h2h, spreads, totals; the
five books named below) costs 3 credits (markets x one region: up to ten named books count
as one region), so a snapshot three times a day for both leagues is about 20 credits a day.
Every row that changed since the last snapshot is appended to data/market/<league>_<YYYY-MM>.csv:

    snapshot, league, event_id, commence, home_name, away_name, book, market, side, line, price, updated

`side` is home/away (spreads, h2h) or over/under (totals); `line` is the outcome's point as
the book posts it for that side (home -3.5 means the home side's spread is -3.5), blank for
h2h. `price` is American odds (Kalshi's contract price converted by the API; fees are not
in it, see odds.kalshi_effective_odds).

Derivative markets (nflmodel/derivs.py; from Oct 30, 2026) go in the same files with
`market` team_totals (side home_over, home_under, away_over, away_under), spreads_h1,
totals_h1 and h2h_h1 (sides as the main markets). The Odds API serves them only one event at
a time (/sports/{sport}/events/{id}/odds, (markets returned) x (regions) credits, so up to 4
an event), so `snapshot_derivatives` runs on its own schedule with a credit budget per run
(DERIV_BUDGET) and takes the soonest games first: NFL three runs a week (Thursday, Saturday
and Sunday morning US), college one (Friday), about 1,500 credits a month on top of the
1,400 the main snapshots use. The boards read the latest rows the same way (`latest`: the
tt_* and h1_* keys).

How the boards use it (slate.build, cfbmodel/board.py): the latest row per book for each
upcoming game; Pinnacle's line and two-way prices become the anchor the projection is
blended from when Pinnacle has the game, and every other book's price is scored against the
projection at its own line (line shopping, with the key-number curve carrying a half point
between lines).

The key is the ODDS_API_KEY secret (shared with the player props); every call is logged to
data/props/api_usage.csv by the client. A failed or missing snapshot changes nothing: the
boards fall back to the lines they already use.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

DIR = C.DATA / "market"
SPORTS = {"nfl": "americanfootball_nfl", "cfb": "americanfootball_ncaaf"}
BOOKS = ["pinnacle", "draftkings", "fanduel", "betmgm", "kalshi"]
# Record-only books (Ryan, Nov 30, 2026): asked for in the main snapshot (up to ten named books
# are one region, so no extra credits) and stored, but load() leaves them out unless asked, so
# no board, ledger, alert or grade sees them. Polymarket US: logged to judge whether it is worth
# adding (Project doc claude/polymarket-lookback-*.md). Its price, like Kalshi's, has no fee in it.
# Circa Sports (Ryan, Nov 30, 2026; paid plans only): a second sharp book, logged to judge it as the
# anchor and closing reference beside Pinnacle, whose odds The Odds API takes from Pinnacle's public
# website and may be delayed (Project doc claude/discovery-clv-look-2026-11-30.md). Seven named books.
LOG_ONLY = ["polymarket_us", "circasports"]
SHARP = "pinnacle"                       # the anchor, when it has the game
RETAIL = ["draftkings", "fanduel", "betmgm", "kalshi"]   # where the bets are placed
MARKETS = ["h2h", "spreads", "totals"]
# derivative markets, fetched per event (derivs.API_MARKETS); the college run skips the
# first-half moneyline (a moneyline is only ever a price bet) to cover more games
DERIV_MARKETS = {"nfl": ["team_totals", "spreads_h1", "totals_h1", "h2h_h1"], "cfb": ["team_totals", "spreads_h1", "totals_h1"]}
DERIV_BUDGET = {"nfl": 70, "cfb": 160}     # credits one derivative run may spend (about 16 and 50 games)
DERIV_DAYS = 7                             # only games kicking off within this many days
# Alternate spreads and totals at the two books the bettor uses, for the Parlays page
# (nflmodel/parlays.py): one event at a time, 2 credits a game (or 0 when a book posts none).
# Only the latest ladder per game is kept (data/market/alts/<league>.csv): the page needs today's
# prices, not their history.
ALT_MARKETS = ["alternate_spreads", "alternate_totals"]
ALT_BOOKS = ["draftkings", "fanduel"]
ALT_BUDGET = {"nfl": 40, "cfb": 150}       # credits one run may spend (about 16 and 60 games)
ALT_DAYS = 8
ALT_DIR = DIR / "alts"
COLS = ["snapshot", "league", "event_id", "commence", "home_name", "away_name",
        "book", "market", "side", "line", "price", "updated"]
# Board column for each (book market, side): the same names slate.LINE_COLS uses.
LINE_COL = {("spreads", "home"): "home_spread_odds", ("spreads", "away"): "away_spread_odds",
            ("totals", "over"): "over_odds", ("totals", "under"): "under_odds",
            ("h2h", "home"): "home_moneyline", ("h2h", "away"): "away_moneyline",
            # derivatives (derivs.py): the first-half line keys mirror the full-game ones with h1_
            ("spreads_h1", "home"): "h1_home_spread_odds", ("spreads_h1", "away"): "h1_away_spread_odds",
            ("totals_h1", "over"): "h1_over_odds", ("totals_h1", "under"): "h1_under_odds",
            ("h2h_h1", "home"): "h1_home_moneyline", ("h2h_h1", "away"): "h1_away_moneyline",
            ("team_totals", "home_over"): "tt_home_over_odds", ("team_totals", "home_under"): "tt_home_under_odds",
            ("team_totals", "away_over"): "tt_away_over_odds", ("team_totals", "away_under"): "tt_away_under_odds"}
TOTAL_MARKETS = {"totals", "totals_h1", "totals_q1", "alternate_totals"}

NFL_NAME_TO_ABBR = {v: k for k, v in C.TEAM_NAMES.items()}
# College names The Odds API spells differently from ESPN's display names.
CFB_ALIASES = {
    "hawaii rainbow warriors": "hawai'i rainbow warriors", "ul monroe warhawks": "louisiana-monroe warhawks",
    "louisiana monroe warhawks": "louisiana-monroe warhawks", "app state mountaineers": "appalachian state mountaineers",
    "umass minutemen": "massachusetts minutemen", "miami oh redhawks": "miami (oh) redhawks",
    "miami fl hurricanes": "miami hurricanes", "san jose state spartans": "san josé state spartans",
    "southern miss golden eagles": "southern mississippi golden eagles", "uconn huskies": "connecticut huskies",
    "sam houston bearkats": "sam houston state bearkats", "fiu panthers": "florida international panthers",
    "usf bulls": "south florida bulls", "utsa roadrunners": "ut san antonio roadrunners",
}


def _norm(s) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ()\-]", "", str(s or "").lower())).strip()


# --------------------------------------------------------------------------
# Fetching and storing snapshots
# --------------------------------------------------------------------------

def fetch(client, league: str, books: list[str] | None = None, markets: list[str] | None = None) -> list[dict]:
    """Every upcoming game's lines from the books (one call; markets x 1 region credits)."""
    sport = SPORTS[league]
    params = {"markets": ",".join(markets or MARKETS), "bookmakers": ",".join(books or (BOOKS + LOG_ONLY)),
              "oddsFormat": "american", "dateFormat": "iso"}
    return client.sport_odds(sport, params)


def flatten(events: list[dict], league: str, snapshot: str) -> pd.DataFrame:
    """One row per event x book x market x side from a /sports/{sport}/odds response."""
    rows = []
    for ev in events or []:
        home, away = ev.get("home_team"), ev.get("away_team")
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                for o in mk.get("outcomes", []):
                    if o.get("price") is None:
                        continue
                    name = str(o.get("name", ""))
                    key = mk.get("key")
                    if key in TOTAL_MARKETS:
                        side = name.lower()
                        if side not in ("over", "under"):
                            continue
                    elif key == "team_totals":                # name is Over/Under, description the team
                        team = o.get("description")
                        who = "home" if team == home else "away" if team == away else None
                        if who is None or name.lower() not in ("over", "under"):
                            continue
                        side = f"{who}_{name.lower()}"
                    else:
                        side = "home" if name == home else "away" if name == away else None
                        if side is None:
                            continue
                    rows.append({"snapshot": snapshot, "league": league, "event_id": ev.get("id"),
                                 "commence": ev.get("commence_time"), "home_name": home, "away_name": away,
                                 "book": bk.get("key"), "market": mk.get("key"), "side": side,
                                 "line": o.get("point"), "price": float(o["price"]), "updated": mk.get("last_update")})
    return pd.DataFrame(rows, columns=COLS)


def _commence(ev: dict):
    try:
        t = pd.Timestamp(ev.get("commence_time"))
        return t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")
    except Exception:
        return None


def _month_path(league: str, when: str, root: Path = DIR) -> Path:
    return root / f"{league}_{when[:7]}.csv"


def load(league: str, root: Path = DIR, months: int = 2, all_books: bool = False) -> pd.DataFrame:
    """The stored rows for a league from the last `months` monthly files. The record-only books
    (LOG_ONLY) are left out unless all_books (store's dedupe and research read them)."""
    files = sorted(root.glob(f"{league}_????-??.csv"))[-months:]
    if not files:
        return pd.DataFrame(columns=COLS)
    out = pd.concat([pd.read_csv(f, dtype={"event_id": str}) for f in files], ignore_index=True)
    out["line"] = pd.to_numeric(out["line"], errors="coerce")
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    if not all_books:
        out = out[~out["book"].isin(LOG_ONLY)].reset_index(drop=True)
    return out[COLS]


def store(rows: pd.DataFrame, league: str, root: Path = DIR) -> int:
    """Append the rows whose line or price differs from the last stored row for the same
    event, book, market and side (or that are new). Returns the number appended."""
    if rows.empty:
        return 0
    root.mkdir(parents=True, exist_ok=True)
    old = load(league, root, all_books=True)
    key = ["event_id", "book", "market", "side"]
    if len(old):
        last = old.sort_values("snapshot").groupby(key).tail(1)[key + ["line", "price"]].rename(columns={"line": "l0", "price": "p0"})
        m = rows.merge(last, on=key, how="left")
        same = (np.isclose(m["line"].astype(float), m["l0"].astype(float), equal_nan=True)
                & np.isclose(m["price"].astype(float), m["p0"].astype(float), equal_nan=True))
        rows = m.loc[~same, COLS]
    if rows.empty:
        return 0
    path = _month_path(league, str(rows["snapshot"].iloc[0]), root)
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)
    return int(len(rows))


# ---------------- who was quoting (Dec 3, 2026) ----------------
# store() writes a quote only when it changes, so a book that takes a game off its board leaves
# no trace: its last stored quote looked current for ever. The presence log records it. Each
# main snapshot appends one row per event x book x market whose state changed: `present` 1 when
# the book shows the market (again), 0 when the game is still listed but the book no longer
# shows it. Append-only, like the quotes. A quote whose last state is 0 is not used: by the
# boards and alerts (quotes_for) and as a closing line (_closing, state at kickoff). A key
# with no row yet is taken as present, so nothing changes before the log's first entry and no
# game that kicked off before it is regraded. One snapshot without the book is enough (Ryan's
# choice A; PULL_AFTER is the number of snapshots in a row).
PRES_COLS = ["snapshot", "league", "event_id", "book", "market", "present"]
PRES_KEY = ["event_id", "book", "market"]
PULL_AFTER = 1


def presence_path(league: str, root: Path = DIR) -> Path:
    return root / f"presence_{league}.csv"


def load_presence(league: str, root: Path = DIR) -> pd.DataFrame:
    path = presence_path(league, root)
    if not path.exists():
        return pd.DataFrame(columns=PRES_COLS)
    return pd.read_csv(path, dtype={"event_id": str})[PRES_COLS]


def store_presence(events: list[dict], rows: pd.DataFrame, league: str, stamp: str, root: Path = DIR, known: pd.DataFrame | None = None) -> int:
    """Append the presence changes of one main snapshot. events: the games the API listed (not
    yet kicked off); rows: flatten()'s quotes for them; known: the quotes stored before this
    snapshot (their keys can be marked absent even with no presence row yet). Returns rows appended."""
    listed = {str(e.get("id")) for e in events or [] if e.get("id")}
    if not listed:
        return 0
    old = load_presence(league, root)
    state = {tuple(k): int(v) for k, v in zip(old[PRES_KEY].itertuples(index=False, name=None), old["present"])} if len(old) else {}
    now = set(rows[rows["market"].isin(MARKETS)][PRES_KEY].drop_duplicates().itertuples(index=False, name=None)) if len(rows) else set()
    was = {k for k, v in state.items() if v == 1}
    if known is not None and len(known):
        was |= {k for k in known[known["market"].isin(MARKETS)][PRES_KEY].drop_duplicates().itertuples(index=False, name=None) if k not in state}
    new = [(k, 1) for k in sorted(now) if state.get(k) != 1]
    new += [(k, 0) for k in sorted(was - now) if k[0] in listed]
    if not new:
        return 0
    out = pd.DataFrame([{"snapshot": stamp, "league": league, "event_id": k[0], "book": k[1], "market": k[2], "present": v} for k, v in new], columns=PRES_COLS)
    path = presence_path(league, root)
    root.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, mode="a", header=not path.exists(), index=False)
    return int(len(out))


def pulled(league: str, root: Path = DIR, at: dict | pd.Timestamp | None = None) -> set:
    """The (event_id, book, market) keys whose last presence row is 0: as of now, as of one time,
    or per event as of the time given for it (at: {event_id: UTC Timestamp}, for closing lines;
    events not in the dict are read as of now)."""
    pres = load_presence(league, root)
    if pres.empty:
        return set()
    pres = pres.assign(ts=pd.to_datetime(pres["snapshot"], utc=True))
    if isinstance(at, dict):
        cut = pres["event_id"].map(lambda e: at.get(e))
        pres = pres[[c is None or pd.isna(c) or t < pd.Timestamp(c) for c, t in zip(cut, pres["ts"])]]
    elif at is not None:
        pres = pres[pres["ts"] < pd.Timestamp(at)]
    last = pres.sort_values("ts", kind="stable").groupby(PRES_KEY)["present"].last()
    return set(last[last == 0].index)


def drop_pulled(rows: pd.DataFrame, league: str, root: Path = DIR, at: dict | pd.Timestamp | None = None) -> pd.DataFrame:
    """rows without the main-market quotes of books that are no longer showing them (pulled)."""
    gone = pulled(league, root, at)
    if not gone or rows.empty:
        return rows
    keep = [k not in gone for k in zip(rows["event_id"].astype(str), rows["book"], rows["market"])]
    return rows[keep].reset_index(drop=True)


def snapshot(client, league: str, now: dt.datetime | None = None, root: Path = DIR) -> int:
    """Fetch and store one snapshot. Returns rows appended; -1 if the fetch failed."""
    now = now or dt.datetime.now(dt.timezone.utc)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    try:
        events = fetch(client, league)
    except Exception as exc:                      # budget, network, key
        print(f"  market snapshot {league}: skipped ({exc})")
        return -1
    # only games not yet kicked off: a book's in-game line is not a pre-game quote
    events = [e for e in (events or []) if _commence(e) is None or _commence(e) > now]
    rows = flatten(events, league, stamp)
    try:                                          # who is quoting what, before the new rows join the stored ones
        seen = store_presence(events, rows, league, stamp, root, known=load(league, root, all_books=True))
    except Exception as exc:
        seen = 0
        print(f"  market presence {league}: skipped ({exc})")
    n = store(rows, league, root)
    print(f"  market snapshot {league}: {len(events or [])} games, {len(rows)} quotes, {n} new rows, {seen} presence changes")
    return n


def snapshot_derivatives(client, league: str, now: dt.datetime | None = None, root: Path = DIR,
                         budget: int | None = None, markets: list[str] | None = None, days: int = DERIV_DAYS) -> int:
    """Fetch and store the derivative markets (DERIV_MARKETS) for the soonest upcoming games,
    one event at a time, until the run's credit budget would be exceeded. Games the main
    snapshot has a sharp quote for come first (the rest only if credits are left). Returns
    rows appended; -1 if nothing could be fetched."""
    now = now or dt.datetime.now(dt.timezone.utc)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    budget = DERIV_BUDGET[league] if budget is None else budget
    markets = markets or DERIV_MARKETS[league]
    try:
        events = client.events(SPORTS[league])
    except Exception as exc:
        print(f"  derivatives {league}: skipped ({exc})")
        return -1
    horizon = now + dt.timedelta(days=days)
    events = [e for e in (events or []) if _commence(e) is not None and now < _commence(e) <= horizon]
    stored = load(league, root)
    sharp_ids = set(stored.loc[stored["book"] == SHARP, "event_id"]) if len(stored) else set()
    events.sort(key=lambda e: (e.get("id") not in sharp_ids, _commence(e)))
    rows, used, fetched, bad = [], 0, 0, 0
    for ev in events:
        if used + len(markets) > budget:
            break
        try:
            body = client.event_odds(ev["id"], markets, BOOKS, sport=SPORTS[league])
        except Exception as exc:                  # budget, network, key
            print(f"  derivatives {league}: stopped at {ev.get('away_team')} at {ev.get('home_team')} ({exc})")
            bad += 1
            break
        used += int(getattr(client, "last_cost", 0) or 0)
        fetched += 1
        if body:
            rows.append(flatten([body], league, stamp))
    if not fetched:
        return -1 if bad else 0
    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=COLS)
    df = df[df["market"].isin(markets)]
    n = store(df, league, root)
    print(f"  derivatives {league}: {fetched} of {len(events)} games, {len(df)} quotes, {n} new rows, {used} credits")
    return n


# Closing team totals, college, record only (audit item U17; Ryan, Dec 15 and Dec 17, 2026). One
# team-totals fetch per college board game about 20 minutes before its kickoff window, at Ryan's
# books plus Pinnacle: 1 credit a game (about 820 a season). Written to its own append-only file,
# which no board reads: it is the sample for a pre-set test of the underdog team-total skew (plan
# written before 2027 week 1). Rows for games before TT_CLOSE_FROM are the bowl shakedown and are
# marked `shakedown`, never part of that test.
TT_CLOSE_DIR = DIR / "tt_close"
TT_CLOSE_BOOKS = ["pinnacle", "draftkings", "fanduel", "kalshi"]
TT_CLOSE_MINUTES = 45                       # games kicking off within this many minutes of the run
TT_CLOSE_FROM = "2027-08-01"                # first kickoff of the test sample (2027 season)
TT_CLOSE_COLS = COLS + ["minutes_before", "shakedown"]


def tt_close_path(league: str, when: str, root: Path = TT_CLOSE_DIR) -> Path:
    """One file per season (August to February): a January game is the previous season's."""
    t = pd.Timestamp(when)
    return root / f"{league}_{t.year - (1 if t.month < 8 else 0)}.csv"


def snapshot_tt_close(client, league: str = "cfb", now: dt.datetime | None = None, root: Path = TT_CLOSE_DIR,
                      minutes: float = TT_CLOSE_MINUTES, market_root: Path = DIR) -> int:
    """Fetch the team-totals market once for every board game (one the main snapshot has
    quotes for) kicking off within `minutes`, not already in this season's file, and append
    the rows. Returns rows appended; -1 if the events list could not be read."""
    now = now or dt.datetime.now(dt.timezone.utc)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    try:
        events = client.events(SPORTS[league])
    except Exception as exc:
        print(f"  team-total closes {league}: skipped ({exc})")
        return -1
    board = set(load(league, market_root, all_books=True)["event_id"].astype(str))
    soon = [e for e in (events or []) if _commence(e) is not None
            and now < _commence(e) <= now + dt.timedelta(minutes=minutes) and str(e.get("id")) in board]
    done = set()
    for f in {tt_close_path(league, str(_commence(e))).name for e in soon}:
        if (root / f).exists():
            done |= set(pd.read_csv(root / f, usecols=["event_id"])["event_id"].astype(str))
    soon = [e for e in soon if str(e.get("id")) not in done]
    rows, used = [], 0
    for ev in sorted(soon, key=_commence):
        try:
            body = client.event_odds(ev["id"], ["team_totals"], TT_CLOSE_BOOKS, sport=SPORTS[league])
        except Exception as exc:
            print(f"  team-total closes {league}: stopped at {ev.get('away_team')} at {ev.get('home_team')} ({exc})")
            break
        used += int(getattr(client, "last_cost", 0) or 0)
        df = flatten([body] if body else [], league, stamp)
        df = df[df["market"] == "team_totals"]
        if df.empty:                       # nothing posted yet; the game is tried again at a later run in its window
            print(f"  team-total closes {league}: no quotes for {ev.get('away_team')} at {ev.get('home_team')}")
            continue
        ko = _commence(ev)
        df["minutes_before"] = round((ko - pd.Timestamp(now).tz_convert("UTC")).total_seconds() / 60, 1)
        df["shakedown"] = int(ko < pd.Timestamp(TT_CLOSE_FROM, tz="UTC"))
        rows.append(df[TT_CLOSE_COLS])
    n = 0
    if rows:
        out = pd.concat(rows, ignore_index=True)
        root.mkdir(parents=True, exist_ok=True)
        for path, part in out.groupby(out["commence"].map(lambda c: tt_close_path(league, c, root))):
            part.to_csv(path, mode="a", header=not path.exists(), index=False)
            n += len(part)
    print(f"  team-total closes {league}: {len(rows)} of {len(soon)} games due, {n} rows, {used} credits")
    return n


def snapshot_alternates(client, league: str, now: dt.datetime | None = None, root: Path = ALT_DIR,
                        budget: int | None = None, days: int = ALT_DAYS) -> int:
    """Fetch DraftKings' and FanDuel's alternate spread and total ladders for the soonest
    upcoming games, one event at a time within the run's credit budget, and keep the latest
    ladder per game. Returns rows kept; -1 if nothing could be fetched."""
    now = now or dt.datetime.now(dt.timezone.utc)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    budget = ALT_BUDGET[league] if budget is None else budget
    try:
        events = client.events(SPORTS[league])
    except Exception as exc:
        print(f"  alternates {league}: skipped ({exc})")
        return -1
    horizon = now + dt.timedelta(days=days)
    events = sorted([e for e in (events or []) if _commence(e) is not None and now < _commence(e) <= horizon], key=_commence)
    rows, used, fetched, bad = [], 0, 0, 0
    for ev in events:
        if used + len(ALT_MARKETS) > budget:
            break
        try:
            body = client.event_odds(ev["id"], ALT_MARKETS, ALT_BOOKS, sport=SPORTS[league])
        except Exception as exc:                  # budget, network, key
            print(f"  alternates {league}: stopped at {ev.get('away_team')} at {ev.get('home_team')} ({exc})")
            bad += 1
            break
        used += int(getattr(client, "last_cost", 0) or 0)
        fetched += 1
        if body:
            rows.append(flatten([body], league, stamp))
    if not fetched:
        return -1 if bad else 0
    new = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=COLS)
    new = new[new["market"].isin(ALT_MARKETS)]
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{league}.csv"
    old = pd.read_csv(path, dtype={"event_id": str}) if path.exists() else pd.DataFrame(columns=COLS)
    if len(old):                                  # keep other games' ladders while they are still to come
        start = pd.to_datetime(old["commence"], utc=True, errors="coerce")
        old = old[(start > pd.Timestamp(now)) & ~old["event_id"].isin([e["id"] for e in events[:fetched]])]
    out = pd.concat([old, new], ignore_index=True)[COLS]
    out.to_csv(path, index=False)
    print(f"  alternates {league}: {fetched} of {len(events)} games, {len(new)} prices, {used} credits; {len(out)} kept")
    return int(len(new))


def alt_quotes(games: pd.DataFrame, league: str, names: dict | None = None, root: Path = ALT_DIR) -> dict:
    """{game_id: {dk|fd: {"spread": {line: {"home"|"away": price}}, "total": {line: {"over"|"under": price}},
    "at": snapshot}}}, spread lines in the boards' convention (positive = home favoured)."""
    path = root / f"{league}.csv"
    if not path.exists() or games.empty:
        return {}
    rows = pd.read_csv(path, dtype={"event_id": str})
    rows = match_games(rows, games, league, names)
    short = {"draftkings": "dk", "fanduel": "fd"}
    out: dict = {}
    for x in rows[rows["game_id"].notna()].itertuples(index=False):
        b = short.get(x.book)
        if b is None or pd.isna(x.line):
            continue
        q = out.setdefault(x.game_id, {}).setdefault(b, {"spread": {}, "total": {}, "at": x.snapshot})
        if x.market == "alternate_spreads" and x.side in ("home", "away"):
            line = -float(x.line) if x.side == "home" else float(x.line)
            q["spread"].setdefault(line, {})[x.side] = float(x.price)
        elif x.market == "alternate_totals" and x.side in ("over", "under"):
            q["total"].setdefault(float(x.line), {})[x.side] = float(x.price)
    return out


# --------------------------------------------------------------------------
# Matching to the boards' games and reading the latest quotes
# --------------------------------------------------------------------------

def match_games(rows: pd.DataFrame, games: pd.DataFrame, league: str, names: dict | None = None) -> pd.DataFrame:
    """Add game_id to each row: the board game with the same two teams whose kickoff is
    within two days of the event's commence time. `games` has game_id, home_team, away_team
    and kickoff (UTC) or gameday. NFL rows match on C.TEAM_NAMES; college rows need `names`,
    the board's team display name -> data team name (cfbmodel teams: name -> school)."""
    if rows.empty or games.empty:
        return rows.assign(game_id=pd.Series(dtype=object))
    r = rows.copy()
    if league == "nfl":
        r["h"], r["a"] = r["home_name"].map(NFL_NAME_TO_ABBR), r["away_name"].map(NFL_NAME_TO_ABBR)
    else:
        look = {_norm(k): v for k, v in (names or {}).items()}
        # aliases work either way round: whichever spelling the board uses, the other matches it
        for k, v in CFB_ALIASES.items():
            nk, nv = _norm(k), _norm(v)
            if nv in look and nk not in look:
                look[nk] = look[nv]
            elif nk in look and nv not in look:
                look[nv] = look[nk]
        r["h"], r["a"] = r["home_name"].map(lambda s: look.get(_norm(s))), r["away_name"].map(lambda s: look.get(_norm(s)))
    g = games.copy()
    when = g["kickoff"] if "kickoff" in g else pd.to_datetime(g["gameday"], utc=True)
    g = g.assign(when=pd.to_datetime(when, utc=True))[["game_id", "home_team", "away_team", "when"]]
    r["commence_ts"] = pd.to_datetime(r["commence"], utc=True, errors="coerce")
    r = r.reset_index(drop=True)
    r["_i"] = r.index
    # candidates: the teams as listed, and the other way round (a neutral-site game the book
    # lists the other way). The same two teams can meet twice in a season, so the candidate
    # nearest the event's kickoff wins, within two days.
    straight = r.merge(g, left_on=["h", "a"], right_on=["home_team", "away_team"]).assign(flip=False)
    swapped = r.merge(g, left_on=["a", "h"], right_on=["home_team", "away_team"]).assign(flip=True)
    cand = pd.concat([straight, swapped], ignore_index=True)
    cand["gap"] = (cand["commence_ts"] - cand["when"]).abs()
    cand = cand[cand["gap"] <= pd.Timedelta(days=2)].sort_values(["_i", "flip", "gap"]).groupby("_i").head(1)
    out = r[COLS].copy()
    out["game_id"] = out.index.map(dict(zip(cand["_i"], cand["game_id"])))
    flip = out.index.map(dict(zip(cand["_i"], cand["flip"]))).fillna(False).astype(bool)
    if flip.any():                                            # the book's home is the board's away
        swap = lambda s: s.replace("home", "AWAY").replace("away", "home").replace("AWAY", "away") if isinstance(s, str) else s
        out.loc[flip, "side"] = out.loc[flip, "side"].map(swap)
    out["game_id"] = out["game_id"].where(out["game_id"].notna(), None)
    return out


def unmatched(rows: pd.DataFrame) -> list[str]:
    """Team names the books use that the board could not place (for the run log)."""
    if rows.empty or "game_id" not in rows:
        return []
    miss = rows[rows["game_id"].isna()]
    return sorted(set(miss["home_name"]) | set(miss["away_name"]))


def latest(rows: pd.DataFrame) -> dict:
    """{game_id: {book: {spread_line, home_spread_odds, ..., 'updated'}}} from the latest row
    per side. spread_line follows the boards' convention (positive = home favoured)."""
    out: dict = {}
    if rows.empty or "game_id" not in rows:
        return out
    r = rows[rows["game_id"].notna()].sort_values("snapshot")
    r = r.groupby(["game_id", "book", "market", "side"]).tail(1)
    for (gid, book), q in r.groupby(["game_id", "book"]):
        d: dict = {"updated": str(q["snapshot"].max())}
        for x in q.itertuples(index=False):
            col = LINE_COL.get((x.market, x.side))
            if col is None:
                continue
            d[col] = float(x.price)
            pre = "h1_" if x.market.endswith("_h1") else ""
            if x.market in ("spreads", "spreads_h1") and x.side == "home" and pd.notna(x.line):
                d[pre + "spread_line"] = -float(x.line)
            if x.market in ("spreads", "spreads_h1") and x.side == "away" and pd.notna(x.line):
                d.setdefault(pre + "spread_line", float(x.line))
                if not pre:
                    d["away_spread_point"] = float(x.line)
            if x.market in TOTAL_MARKETS and pd.notna(x.line):
                d[pre + "total_line"] = float(x.line)
            if x.market == "team_totals" and pd.notna(x.line):
                d[f"tt_{x.side.split('_')[0]}_line"] = float(x.line)
        out.setdefault(gid, {})[book] = d
    return out


def quotes_for(games: pd.DataFrame, league: str, names: dict | None = None, root: Path = DIR,
               before: pd.Timestamp | None = None) -> dict:
    """The stored quotes for the games given: {"latest": latest(rows), "first": first_seen(rows)},
    both empty when nothing is stored or matching fails. `before` keeps only snapshots taken
    before that time (for closing lines)."""
    empty = {"latest": {}, "first": {}, "path": {}}
    try:
        rows = load(league, root)
        if before is not None and len(rows):
            rows = rows[pd.to_datetime(rows["snapshot"], utc=True) < before]
        if len(rows):                              # a game that has kicked off has no pre-game quote any more
            now = pd.Timestamp.now(tz="UTC") if before is None else before
            rows = rows[pd.to_datetime(rows["commence"], utc=True, errors="coerce") > now]
        rows = drop_pulled(rows, league, root, before)   # a book no longer showing a game is not a quote
        rows = match_games(rows, games, league, names)
    except Exception as exc:
        print(f"  market quotes {league}: skipped ({exc})")
        return empty
    miss = unmatched(rows)
    if miss:
        print(f"  market quotes {league}: {len(miss)} unmatched names: {', '.join(miss[:8])}{' ...' if len(miss) > 8 else ''}")
    return {"latest": latest(rows), "first": first_seen(rows), "path": path(rows)}


def as_of(latest_quotes: dict) -> str | None:
    """The newest snapshot among the quotes (latest()), for the boards' "data as of" line."""
    stamps = [q.get("updated") for g in (latest_quotes or {}).values() for q in g.values() if q.get("updated")]
    return max(stamps) if stamps else None


def path(rows: pd.DataFrame, book: str = SHARP, max_points: int = 12) -> dict:
    """{game_id: [{"at": snapshot, "spread": ..., "total": ...}, ...]}: how `book`'s spread
    and total moved, one point per snapshot where either changed (home-positive spread),
    thinned to the first, the last and at most max_points in between."""
    out = {}
    if rows.empty or "game_id" not in rows:
        return out
    r = rows[rows["game_id"].notna() & (rows["book"] == book) & rows["line"].notna()]
    r = r[((r["market"] == "spreads") & (r["side"] == "home")) | ((r["market"] == "totals") & (r["side"] == "over"))]
    for gid, q in r.groupby("game_id"):
        pts, cur = [], {"spread": None, "total": None}
        for snap, s in q.sort_values("snapshot").groupby("snapshot", sort=True):
            for x in s.itertuples(index=False):
                if x.market == "spreads":
                    cur["spread"] = -float(x.line)
                else:
                    cur["total"] = float(x.line)
            if not pts or pts[-1]["spread"] != cur["spread"] or pts[-1]["total"] != cur["total"]:
                pts.append({"at": str(snap), **cur})
        if len(pts) > max_points + 2:
            step = (len(pts) - 2) / max_points
            mid = [pts[1 + int(i * step)] for i in range(max_points)]
            pts = [pts[0], *mid, pts[-1]]
        out[gid] = pts
    return out


def first_seen(rows: pd.DataFrame, book: str = SHARP) -> dict:
    """{game_id: {'spread': ..., 'total': ..., 'seen': 'YYYY-MM-DD HH:MM'}}: the first stored
    quote from `book` for each game (the opener as this log saw it)."""
    out = {}
    if rows.empty or "game_id" not in rows:
        return out
    r = rows[rows["game_id"].notna() & (rows["book"] == book)].sort_values("snapshot")
    for gid, q in r.groupby("game_id"):
        sp = q[(q["market"] == "spreads") & (q["side"] == "home") & q["line"].notna()]
        to = q[(q["market"] == "totals") & (q["side"] == "over") & q["line"].notna()]
        out[gid] = {"seen": str(min(q["snapshot"])),
                    "spread": -float(sp["line"].iloc[0]) if len(sp) else None,
                    "total": float(to["line"].iloc[0]) if len(to) else None}
    return out


def anchor(df: pd.DataFrame, quotes: dict, book: str = SHARP) -> tuple[pd.DataFrame, pd.Series]:
    """Replace the anchor line and prices with `book`'s where it quotes the game. Returns the
    frame and a Series of the anchor source per row ('pinnacle' or 'consensus')."""
    df = df.copy()
    src = pd.Series("consensus", index=df.index)
    for i, gid in zip(df.index, df["game_id"]):
        q = (quotes.get(gid) or {}).get(book)
        if not q:
            continue
        have_spread = "spread_line" in q and "home_spread_odds" in q and "away_spread_odds" in q
        have_total = "total_line" in q and "over_odds" in q and "under_odds" in q
        if not (have_spread and have_total):
            continue
        for c in ("spread_line", "home_spread_odds", "away_spread_odds", "total_line", "over_odds", "under_odds"):
            df.at[i, c] = q[c]
        for c in ("home_moneyline", "away_moneyline"):
            if c in q:
                df.at[i, c] = q[c]
        src[i] = book
    return df, src


CLOSE_FALLBACK = ("draftkings", "fanduel")   # when Pinnacle has no quote for the game (most college games)


def snapshot_times(league: str, root: Path = DIR) -> list:
    """Every snapshot time on file for a league, from all its monthly files (second review F24): the
    times a close can have been last seen, since a price is stored only when it changes."""
    out: set = set()
    for f in sorted(root.glob(f"{league}_????-??.csv")):
        out |= set(pd.read_csv(f, usecols=["snapshot"], dtype=str)["snapshot"].dropna())
    return sorted(out)


def closing_quotes(games: pd.DataFrame, league: str, kickoffs: dict, names: dict | None = None,
                   book: str = SHARP, root: Path = DIR, fallback=CLOSE_FALLBACK) -> dict:
    """{game_id: quote} from `book`'s last stored snapshot before each game's kickoff
    (kickoffs: game_id -> UTC Timestamp), or, when that book never quoted the game, from the
    first of `fallback` that did (the quote's `close_book` says which). The closing line value
    of every bet is measured against this. Pinnacle quotes only a handful of college games, so
    before Nov 1, 2026 most college bets had no closing line value at all."""
    out = _closing(games, league, kickoffs, names, book, root)
    for fb in fallback or ():
        missing = [g for g in kickoffs if g not in out]
        if not missing:
            break
        extra = _closing(games, league, {g: kickoffs[g] for g in missing}, names, fb, root)
        out.update({k: {**v, "close_book": fb} for k, v in extra.items()})
    return {k: ({**v, "close_book": v.get("close_book", book)}) for k, v in out.items()}


def _gid(x) -> str:
    """A game id as text, whole-number ids without ".0" (the college ESPN ids)."""
    try:
        return str(int(float(x)))
    except (TypeError, ValueError):
        return str(x)


def quotes_at(games: pd.DataFrame, league: str, when: dict, names: dict | None = None,
              book: str = SHARP, root: Path = DIR) -> dict | None:
    """{key: quote}: `book`'s last stored snapshot at or before each time. when: key ->
    (game id, UTC Timestamp); the ledger uses it for Pinnacle's price at the moment each bet was
    flagged (ledger.fill_discovery). Keys with no quote by then are left out. None when the
    stored rows could not be read, so the caller logs nothing rather than "no quote"."""
    if not when:
        return {}
    try:
        rows = match_games(load(league, root, months=3), games, league, names)
    except Exception as exc:
        print(f"  quotes at flag time {league}: skipped ({exc})")
        return None
    if rows.empty:
        return {}
    rows = rows[rows["game_id"].notna() & (rows["book"] == book)].copy()
    rows["gid"] = rows["game_id"].map(_gid)
    rows["ts"] = pd.to_datetime(rows["snapshot"], utc=True)
    by = {g: q for g, q in rows.groupby("gid")}
    out = {}
    for key, (gid, t) in when.items():
        q = by.get(_gid(gid))
        if q is None:
            continue
        before = q[q["ts"] <= pd.Timestamp(t)]
        if before.empty:
            continue
        v = latest(before.assign(game_id=_gid(gid))).get(_gid(gid), {}).get(book)
        if v:
            out[key] = v
    return out


def _closing(games: pd.DataFrame, league: str, kickoffs: dict, names: dict | None, book: str, root: Path) -> dict:
    out: dict = {}
    try:
        rows = match_games(load(league, root, months=3), games, league, names)
    except Exception as exc:
        print(f"  closing quotes {league}: skipped ({exc})")
        return out
    if rows.empty:
        return out
    rows = rows[rows["game_id"].notna() & (rows["book"] == book)].copy()
    rows["ts"] = pd.to_datetime(rows["snapshot"], utc=True)
    try:                                          # a line the book had pulled by kickoff is not its close
        at = {str(e): pd.Timestamp(kickoffs[g]) for e, g in zip(rows["event_id"], rows["game_id"]) if kickoffs.get(g) is not None}
        rows = drop_pulled(rows, league, root, at)
    except Exception as exc:
        print(f"  closing quotes {league}: presence not read ({exc})")
    for gid, q in rows.groupby("game_id"):
        ko = kickoffs.get(gid)
        if ko is None:
            continue
        before = q[q["ts"] < pd.Timestamp(ko)]
        if before.empty:
            continue
        out[gid] = latest(before.assign(game_id=gid)).get(gid, {}).get(book)
    return {k: v for k, v in out.items() if v}
