"""Player props, NFL: price the books' lines, log everything, grade it later.

    python run_props.py flag      # open and pricing snapshots (bets are decided at pricing,
                                  # kickoff PROPS_OPEN_DAYS away or less), every side logged;
                                  # every game not yet started is priced again on each day's run
    python run_props.py close     # closing prices, every game starting within PROPS_CLOSE_MINUTES
                                  # (240; the first run inside the window takes the snapshot)
    python run_props.py grade     # grade finished games, closing line value, weekly summary
    python run_props.py all       # grade, then flag, then close (the daily Actions run)
    python run_props.py backfill --season 2025 --max-credits 17500 --markets player_pass_yds,...
                                  # past prices from the historical endpoint (propbackfill.py)

Needs ODDS_API_KEY in the environment for everything but grade. Reads the week's player
projections from docs/data.json and the fitted distributions from data/prop_params.json
(written by experiments/props_calibration.py). See PROPS.md.

--fixture DIR   use saved event-odds JSON files (event_<id>.json) and events.json from DIR
                instead of the API (for tests and dry runs; logs nothing unless --log).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

from nflmodel import config as C, oddsapi, propboard, propmarket as PM, proplog as PLOG
from nflmodel.props import PropModel

OPEN_DAYS = float(os.environ.get("PROPS_OPEN_DAYS", "3"))         # price a game this many days out, or nearer
CLOSE_MIN = float(os.environ.get("PROPS_CLOSE_MINUTES", "240"))   # closing snapshot within this many minutes of kickoff (4 h since Dec 2, 2026: GitHub skips most of the every-10-minute runs; props.yml sets 30 when the Watchdog's closing clock is on, fix C1)
EMPTY_RETRY_WAIT = float(os.environ.get("PROPS_EMPTY_RETRY_WAIT", "60"))   # seconds before asking again after an empty answer (fix C2)
ALERTS_CSV = PLOG.DIR / "alerts.csv"      # every alert, appended (fix C2, Dec 4, 2026)
ALERT_FILE = os.environ.get("PROPS_ALERT_FILE")   # props.yml: this run's alerts, read by its last step to fail the run

# Fix C2 (Dec 4, 2026): an empty or failed odds answer used to print one line and log nothing,
# so a missed snapshot only showed up days later. Now a game that should have props (a 'flag',
# 'refresh' or 'close' snapshot, or an 'open' for a game whose props were posted before) that
# comes back empty is asked again once, EMPTY_RETRY_WAIT seconds later (an empty answer costs
# nothing). If it is still empty, or the API fails, or the answer has prices that match none of
# the board's players, the run raises an alert: a GitHub warning line, a row in
# data/props/alerts.csv, and (in props.yml) a failed run, which GitHub emails about and the
# Watchdog retries for a closing snapshot.
ALERTS: list[dict] = []
_why_empty = {"text": ""}


def alert(problem: str, ev: dict | None = None, kind: str = "", command: str = "") -> None:
    game = f"{ev['away_team']} at {ev['home_team']}" if ev else ""
    row = {"time": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "command": command,
           "event_id": (ev or {}).get("id", ""), "game": game, "kind": kind, "problem": problem}
    ALERTS.append(row)
    print(f"::warning title=Player props alert::{(game + ' (' + kind + '): ') if game else ''}{problem}")


def _write_alerts(log_it: bool) -> None:
    if not ALERTS:
        return
    if log_it:
        new = not ALERTS_CSV.exists()
        pd.DataFrame(ALERTS).to_csv(ALERTS_CSV, mode="a", header=new, index=False)
    if ALERT_FILE:
        with open(ALERT_FILE, "a") as f:
            for a in ALERTS:
                f.write(f"{a['game'] + ' (' + a['kind'] + '): ' if a['game'] else ''}{a['problem']}\n")


class Fixture:
    """Stands in for oddsapi.Client, reading saved responses."""

    def __init__(self, d: Path):
        self.d, self.ready, self.used_this_run, self.remaining, self.last_cost = d, True, 0, None, 0

    def events(self):
        return json.loads((self.d / "events.json").read_text())

    def event_odds(self, event_id, markets, books=None):
        p = self.d / f"event_{event_id}.json"
        return json.loads(p.read_text()) if p.exists() else {}


def _when(s):
    return pd.Timestamp(s).tz_convert("UTC") if pd.Timestamp(s).tzinfo else pd.Timestamp(s, tz="UTC")


def load_board():
    payload = json.loads((C.DOCS / "data.json").read_text())
    players = PM.board_players(payload)
    games = payload.get("slate", {}).get("games", [])
    meta = payload.get("meta", {})
    return payload, players, games, int(meta.get("season", 0)), int(meta.get("week", 0))


def markets() -> list[str]:
    m = os.environ.get("PROPS_MARKETS")
    return [x.strip() for x in m.split(",")] if m else PM.DEFAULT_MARKETS


def price_event(client, ev, mk, players, games, model, margin):
    body = client.event_odds(ev["id"], mk)
    rows = pd.DataFrame(oddsapi.flatten(body)) if body else pd.DataFrame()
    if rows.empty:
        return None, 0
    o = PM.match(rows, players, games)
    cons = PM.consensus(o, margin)
    priced = PM.price(cons, players, model)
    alt = PM.with_new(players)
    if alt is not None and not priced.empty:          # the same props at the new projections
        pn = PM.price(cons, alt, model)
        if not pn.empty:
            k = ["game_id", "player_id", "market", "line", "side"]
            stat_new = {c[: -len("_proj_new")] for c in alt.columns if c.endswith("_proj_new")}
            pn = pn[pn["stat"].isin(stat_new)]                # only the stats the new projections cover
            pn = pn[k + ["proj", "our_p", "our_push", "edge", "ev"]].rename(columns={"proj": "proj_new", "our_p": "our_p_new", "our_push": "our_push_new", "edge": "edge_new", "ev": "ev_new"})
            priced = priced.merge(pn.drop_duplicates(k), on=k, how="left")
    return priced, len(rows)


def _snap(client, ev, kind, mk, players, games, model, margin, season, week, log_it):
    """Price one event and log it as snapshot `kind`. Returns rows priced (0: nothing posted)."""
    priced, n = price_event(client, ev, mk, players, games, model, margin)
    if priced is None:
        _why_empty["text"] = "the API answered with no props (empty response)"
        print(f"  {ev['away_team']} at {ev['home_team']} ({kind}): no props posted")
        return 0
    if priced.empty:
        _why_empty["text"] = f"{n} prices came back but none matched the board's players (is the board on this game's week?)"
        print(f"  {ev['away_team']} at {ev['home_team']} ({kind}): {n} prices, none matched the board's players")
        return 0
    flagged = priced[priced["flagged"]] if kind == "flag" else priced.iloc[0:0]
    print(f"  {ev['away_team']} at {ev['home_team']} ({kind}): {n} prices, {len(priced)} sides priced"
          + (f", {len(flagged)} flagged" if kind == "flag" else ""))
    for r in flagged.sort_values("edge", ascending=False).itertuples():
        print(f"    {r.player} {r.side} {r.line} {r.stat}: {r.price:+d} at {r.book}, ours {r.our_p:.3f}, "
              f"market {r.fair:.3f}, edge {r.edge:+.3f}, EV {r.ev:+.3f}, stake {r.stake:.2%}")
    if log_it:
        if kind != "flag":                       # bets are decided at the pricing snapshot only
            priced = priced.assign(flagged=False, stake=0.0)
        PLOG.append_priced(priced, kind, season, week)
        PLOG.record_snapshot(ev["id"], kind, mk, len(priced))
    return len(priced)


def _take(client, ev, kind, expect, command, *args, wait=None):
    """_snap with fix C2's retry and alert. `expect`: this game should have props now. Empty with
    `expect`: ask once more after EMPTY_RETRY_WAIT seconds, then alert. Prices that match no board
    player always alert (the retry would get the same answer)."""
    _why_empty["text"] = ""
    n = _snap(client, ev, kind, *args)
    if n or not _why_empty["text"]:
        return n
    if "none matched" in _why_empty["text"]:
        alert(_why_empty["text"], ev, kind, command)
        return 0
    if not expect:
        return 0
    w = EMPTY_RETRY_WAIT if wait is None else wait
    print(f"    empty where props were expected: asking again in {w:.0f}s")
    if w > 0:
        time.sleep(w)
    _why_empty["text"] = ""
    n = _snap(client, ev, kind, *args)
    if not n:
        alert((_why_empty["text"] or "no props") + ", again on the retry: nothing logged", ev, kind, command)
    return n


def _setup():
    _, players, games, season, week = load_board()
    model = PropModel.load()
    if model is None:
        print("No data/prop_params.json: run experiments/props_calibration.py first.")
    return players, games, season, week, model


def _events(client, command: str = "") -> list[dict]:
    """The upcoming events, or an empty list (with the reason printed and an alert, fix C2) when
    the API can't be reached even after the client's retries: the run then prices nothing, the
    next one tries again, and the alert fails the run so it is seen."""
    try:
        return client.events()
    except oddsapi.ApiError as e:
        print(f"  The Odds API is not answering ({e}): nothing priced this run")
        alert(f"the events list failed: {e}", command=command)
        return []


# Books post a game's props over several days, often the anytime-TD market first. An opening
# snapshot counts as done only once it has the main yardage markets; until then each daily run
# takes it again (an empty or thin response costs only the markets it returns).
OPEN_NEEDS = ("player_reception_yds", "player_rush_yds", "player_pass_yds")


def complete_opens(log: pd.DataFrame, day: str | None = None) -> set:
    """Events with a complete opening snapshot (on UTC date `day` only, when given)."""
    if log.empty:
        return set()
    o = log[log["snapshot"] == "open"]
    if day is not None:
        o = o[o["time"].astype(str).str[:10] == day]
    got = o.groupby("event_id")["market"].agg(set)
    return {e for e, m in got.items() if all(x in m for x in OPEN_NEEDS)}


def priced_on(log: pd.DataFrame, kinds: tuple, day: str) -> set:
    """Events with a snapshot of one of `kinds` logged on UTC date `day`."""
    if log.empty:
        return set()
    x = log[log["snapshot"].isin(kinds) & (log["time"].astype(str).str[:10] == day)]
    return set(x["event_id"])


def _board_has_games(games: list, now) -> bool:
    """The board lists a game that hasn't kicked off (its 'kickoff' or 'commence' time, if any)."""
    for g in games or []:
        t = g.get("kickoff") or g.get("commence") or g.get("commence_time") or g.get("gameday")
        try:
            if t and _when(t) > now:
                return True
        except (ValueError, TypeError):
            continue
    return False


def cmd_flag(client, log_it=True, now=None):
    """The daily run. Every game not yet started is priced once a day from the board's latest
    projections (Ryan, Dec 3, 2026: the prices had lagged the board by days):
      kickoff more than PROPS_OPEN_DAYS away: an 'open' snapshot each day (the Props section
        shows the latest one, marked early);
      the first run with kickoff PROPS_OPEN_DAYS away or less: the one 'flag' snapshot, where bets
        are decided, graded and shown;
      every later day before kickoff: a 'refresh' snapshot. It is never flagged or graded, so the
        record stays on the pricing snapshot; the Props section's rows show the latest one (Dec 9,
        2026, propboard.records(view="latest"))."""
    players, games, season, week, model = _setup()
    if model is None:
        return
    now = now or pd.Timestamp.now(tz="UTC")
    snaps = PLOG.snapshots()
    log = PLOG.read_log()
    today = now.strftime("%Y-%m-%d")
    flagged = set(snaps[(snaps["kind"] == "flag") & (snaps["rows"].astype(int) > 0)]["event_id"])
    open_today = complete_opens(log, today)
    priced_today = priced_on(log, ("flag", "refresh"), today)
    margin = PM.fit_one_sided_margin(log)
    posted_before = set(snaps[snaps["rows"].astype(int) > 0]["event_id"]) if not snaps.empty else set()
    mk = markets()
    evs = _events(client, "flag")
    upcoming = [e for e in evs if 0 < (_when(e["commence_time"]) - now).total_seconds() / 86400 <= 8]
    if evs and not upcoming and _board_has_games(games, now):
        alert("the events list has no NFL game in the next 8 days, but the board has games to come", command="flag")
    for ev in upcoming:
        days = (_when(ev["commence_time"]) - now).total_seconds() / 86400
        if days > OPEN_DAYS:
            kind = "open"
            if ev["id"] in open_today:
                continue
        elif ev["id"] not in flagged:
            kind = "flag"
        else:
            kind = "refresh"
            if ev["id"] in priced_today:
                continue
        # an empty opening answer is normal (props not posted yet) unless they were posted before
        expect = kind != "open" or ev["id"] in posted_before
        try:
            _take(client, ev, kind, expect, "flag", mk, players, games, model, margin, season, week, log_it)
        except oddsapi.BudgetError as e:
            print(f"  {e}")
            alert(f"out of credits: {e}", ev, kind, "flag")
            break
        except oddsapi.ApiError as e:
            print(f"  {e}: stopping this run, the next one tries again")
            alert(f"the API failed: {e}", ev, kind, "flag")
            break
    print(f"  credits used this run: {client.used_this_run}, left: {client.remaining}")


def cmd_close(client, log_it=True, now=None):
    """Closing prices for every game kicking off within PROPS_CLOSE_MINUTES, all markets."""
    players, games, season, week, model = _setup()
    if model is None:
        return
    now = now or pd.Timestamp.now(tz="UTC")
    snaps = PLOG.snapshots()
    done = set(snaps[snaps["kind"] == "close"]["event_id"])
    margin = PM.fit_one_sided_margin(PLOG.read_log())
    mk = markets()
    for ev in _events(client, "close"):
        mins = (_when(ev["commence_time"]) - now).total_seconds() / 60
        if ev["id"] in done or not (0 < mins <= CLOSE_MIN):
            continue
        print(f"  close for {ev['away_team']} at {ev['home_team']}: {mins:.0f} minutes before kickoff")
        # a retry must still land before kickoff: wait at most a third of the time left
        wait = min(EMPTY_RETRY_WAIT, max(0.0, mins * 60 / 3))
        try:
            _take(client, ev, "close", True, "close", mk, players, games, model, margin, season, week, log_it, wait=wait)
        except oddsapi.BudgetError as e:
            print(f"  {e}")
            alert(f"out of credits: {e}", ev, "close", "close")
            break
        except oddsapi.ApiError as e:
            print(f"  {e}: stopping this run, the next one tries again")
            alert(f"the API failed: {e}", ev, "close", "close")
            break
    print(f"  credits used this run: {client.used_this_run}, left: {client.remaining}")


def cmd_backfill(client, season: int, max_credits: int, mk: list[str]):
    from nflmodel import propbackfill
    res = propbackfill.run(client, season, mk, max_credits)
    print(f"  backfill {season}: {res}")


def cmd_grade():
    _regrade_no_snap_once()
    _regrade_wrong_week_once()
    n = PLOG.grade()
    s = PLOG.summarize()
    print(f"  graded {n} rows")
    if s:
        a = s["all"]
        print(f"  flagged bets so far: {a['bets']}, {a['record']}, {a['units_flat']:+.2f} units flat, "
              f"average closing line value (EV at the closing price) {a['avg_clv_ev']}")


def _regrade_no_snap_once():
    """Fix B1 (Dec 4, 2026): void the props already graded as zeros for players who never took a snap,
    once, on the first grading run after the merge (scripts/regrade_no_snap.py; done marker in
    data/props/regrade_no_snap.json). Run here rather than in the pull request so the rewrite of
    prop_results.csv can't clash with the runs that append to it. A failure never stops grading."""
    mark = PLOG.DIR / "regrade_no_snap.json"
    if mark.exists():
        return
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
        import regrade_no_snap
        n = regrade_no_snap.main(write=True)
        mark.write_text(json.dumps({"done": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "rows_voided": n}) + "\n")
    except Exception as exc:   # noqa: BLE001
        print(f"  no-snap regrade skipped: {exc}")


def _regrade_wrong_week_once():
    """Open item A12 (Dec 15, 2026): regrade the props voided because the log carried the board's week
    instead of the game's, once, on the first grading run after the merge (scripts/regrade_wrong_week.py;
    done marker data/props/regrade_wrong_week.json). Same reasons as _regrade_no_snap_once."""
    mark = PLOG.DIR / "regrade_wrong_week.json"
    if mark.exists():
        return
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
        import regrade_wrong_week
        n = regrade_wrong_week.main(write=True)
        mark.write_text(json.dumps({"done": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "rows_regraded": n}) + "\n")
    except Exception as exc:   # noqa: BLE001
        print(f"  wrong-week regrade skipped: {exc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["flag", "close", "grade", "all", "backfill"])
    ap.add_argument("--season", type=int)
    ap.add_argument("--max-credits", type=int, default=0)
    ap.add_argument("--markets")
    ap.add_argument("--fixture", type=Path)
    ap.add_argument("--log", action="store_true", help="with --fixture, write the log anyway")
    ap.add_argument("--now", help="pretend it is this UTC time (ISO), for dry runs")
    args = ap.parse_args()
    now = pd.Timestamp(args.now, tz="UTC") if args.now else None
    if args.fixture:
        client, log_it = Fixture(args.fixture), args.log
    else:
        client, log_it = oddsapi.Client(), True
        if args.cmd in ("flag", "close", "all", "backfill") and not client.ready:
            print("ODDS_API_KEY is not set: skipping the price snapshots.")
            if args.cmd != "all":
                return 0
            client = None
    if args.cmd == "backfill":
        if client is None or not args.season or args.max_credits <= 0:
            print("backfill needs ODDS_API_KEY, --season and --max-credits")
            return 1
        mk = [m.strip() for m in args.markets.split(",")] if args.markets else __import__("nflmodel.propbackfill", fromlist=["x"]).YARDAGE
        cmd_backfill(client, args.season, args.max_credits, mk)
        return 0
    if args.cmd in ("grade", "all"):
        cmd_grade()
    if args.cmd in ("flag", "all") and client:
        cmd_flag(client, log_it, now)
    if args.cmd in ("close", "all") and client:
        cmd_close(client, log_it, now)
    _write_alerts(log_it)
    if log_it:
        ix = propboard.build()          # the board's Props section (docs/props/)
        print(f"  board props: {len(ix['weeks'])} weeks on file")
        try:                            # the matchup dashboards' feed carries the new prop lines
            from nflmodel import dashfeed
            print(f"  dashboard feed: {dashfeed.write('nfl')}")
        except Exception as exc:
            print(f"  dashboard feed skipped ({exc})")
        try:                            # the Recommended list's prop unders (nflmodel/recommended.py), from the Props section just built
            from nflmodel import recommended
            # the index's "season" is a summary dict; the season number is on each week (int() of the
            # dict raised on every run until Dec 3, 2026, and this step was silently skipped)
            print(f"  recommended: {recommended.update_props(max(int(w['season']) for w in ix['weeks']))}")
        except Exception as exc:
            print(f"  recommended list skipped ({exc})")
        try:                            # the TD tracker carries the new anytime-TD prices
            from nflmodel import tdtracker
            print(f"  TD tracker: {tdtracker.write()}")
        except Exception as exc:
            print(f"  TD tracker skipped ({exc})")
    if args.cmd != "backfill" and (log_it or not args.fixture):
        try:                            # each player's whole range (docs/props/outlook.json), no API
            from nflmodel import propoutlook
            print(f"  outlook: {propoutlook.write()} player-stats")
        except Exception as exc:
            print(f"  outlook skipped ({exc})")
        try:                            # the Parlays page's NFL legs carry the new prop prices
            from nflmodel import parlays
            parlays.write("nfl")
        except Exception as exc:
            print(f"  parlays skipped ({exc})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
