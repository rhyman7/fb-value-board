"""Watchdog: start a scheduled Action when GitHub's own schedule skipped it.

GitHub often drops scheduled runs. Three of this repo's Actions matter too much to miss:

  Market lines (market.yml)                 the three daily snapshots, 02:05, 14:05 and 20:05 UTC.
                                            A skipped one leaves the boards pricing bets off lines
                                            10+ hours old.
  College availability (cfb-availability.yml)  the conferences' Game Day injury reports, posted a
                                            few hours before kickoff on Saturdays and weeknights,
                                            and from fix G4 (Dec 16, 2026) 85 and 55 minutes before
                                            every college kickoff, any day (bowls, the Playoff).
  Player props, daily (props.yml, command all)  the 12:47 UTC run that takes each NFL game's opening
                                            and pricing snapshots and grades (fix C3, Dec 4, 2026).
  NFL closing props (props.yml, command close)  each game's closing prop snapshot, 5 to 30 minutes
                                            before kickoff (fix C1, Dec 4, 2026). Through Dec 3,
                                            43 of 72 games had none: GitHub started 2 to 4 of the
                                            ~80 scheduled runs on a Sunday.
  Kickoff refresh (kickoff.yml)             the line snapshot and board rebuild 35 and 20 minutes before
                                            each kickoff window, both leagues (fix A4, Dec 15, 2026:
                                            GitHub started 1-3 of its 48 runs a day, and 6 of 12 NFL
                                            windows Dec 1-15 had no run alive before them).
  College props (cfb-props.yml)             the daily 12:13 UTC run and the Saturday 16:13, 20:13 and
                                            23:13 UTC runs (fix A4: none on Dec 7 or Dec 9, 1-2 of 4 on
                                            Saturdays).
  QB starter check (qb-check.yml)           nfelo's starting quarterbacks against the board's, noon ET
                                            Monday to Saturday (Dec 15, 2026: GitHub started it about
                                            once a day but mostly 1-8 AM ET, and not at all Dec 6 or 14).
  Board builds (update.yml, update-cfb.yml)  the NFL board's daily 11:17 UTC build and the college
                                            board's 12:43 UTC (plus Saturday 16:43 and 20:43) builds
                                            (review item I8, Dec 19, 2026). From 40 minutes to 3 hours
                                            after each: if no run since 20 minutes before is queued,
                                            running or succeeded, start one; two failures and it is left
                                            alone. On the full-backtest slot (NFL Tuesday, college
                                            Monday 12:43) only a scheduled run or one named
                                            "(backtest)" counts, and a started run asks for the backtest.
  Shadow columns (shadow-columns.yml)       the January rechecks' shadow builds: the daily 13:31 UTC run,
                                            and one 65 minutes before each NFL kickoff and each College
                                            Football Playoff kickoff (second review F6, Dec 23, 2026:
                                            GitHub started the daily run 4 to 8 hours late, and only 7 of
                                            44 NFL games had a build within 6 hours of kickoff).
  Polymarket US log (polymarket-us-log.yml)  record-only Polymarket US prices and Kalshi/Polymarket
                                            order-book depth for the Dec 28, 2026 comparison (Dec 10,
                                            2026: GitHub started 1 of ~4 runs a day Dec 2-4 and 3 of
                                            ~14 on Saturday Dec 5).

Until Nov 25, 2026 three Claude scheduled tasks did this ("Market lines backup", "College
availability backup (Saturdays)" and "(weeknights)"). It needs no judgement, so it is plain code
now, run by the Watchdog Action (.github/workflows/watchdog.yml), which keeps itself going by
starting its own next run instead of relying on the schedule.

Rules (market and availability: the same ones the tasks followed):
  Market lines   From 40 minutes to 3 hours after a daily slot: if no run created since 20 minutes
                 before the slot is queued, running or succeeded, start one plain snapshot (no
                 inputs: no derivatives, no alternates; about 6 Odds API credits). At most two
                 failed runs per slot are retried, so a broken workflow can't burn credits.
  Availability   Saturdays 9:20 am to 10 pm ET and Tuesday to Friday 3:20 to 8 pm ET, August to
                 January: if no run is queued or running and none succeeded in the last 40 minutes,
                 start one. At most two failures in that 40 minutes are retried.
  Closing props  Only while the repository variable PROPS_CLOSE_CLOCK is "on" (props.yml then takes
                 closes within 30 minutes of kickoff instead of 4 hours). For each NFL kickoff time
                 on the published board (docs/data.json): the chain wakes 25 minutes before it; from
                 30 to 8 minutes before, if no Player props run created since 30 minutes before is
                 queued, running or succeeded, start one with command "close" (13 credits a game).
                 A run cancelled in the shared board-commits queue costs nothing and is started
                 again; two real failures and it is left alone. After starting one, look again in
                 5 minutes.

  Daily props    From 40 minutes to 3 hours after 12:47 UTC (September to February): if no Player
                 props run named "(all)" created since 20 minutes before is queued, running or
                 succeeded, start one with command "all". Two failures and it is left alone. It
                 costs only what the skipped run would have (opening and pricing snapshots).
  Polymarket US  (Dec 10, 2026.) Slots: 02:12, 14:12, 20:12 and 23:12 UTC daily, plus :52 past each
                 hour 14-23 UTC Saturdays and 14-20 UTC Sundays (the workflow's own cron). From 40
                 minutes to 3 hours after the latest slot: if no run created since 20 minutes before
                 it is queued, running or succeeded, start one (no inputs: all four leagues). No Odds
                 API credits: it reads Polymarket US's and Kalshi's public APIs. Two failures per slot
                 (e.g. Polymarket's gateway answering 403, as on Dec 4) and it is left alone.
  Kickoff        (fix A4, Dec 15, 2026.) If a kickoff on either published board (docs/data.json,
                 docs/cfb/data.json) is 40 minutes to 5 hours away (August to February) and no
                 Kickoff refresh run is queued or running, or started in the last 10 minutes, start
                 one (no inputs). It then plans and sleeps to that window's 35- and 20-minute
                 refreshes itself (3 credits a league per refresh, as designed). The chain wakes 75
                 and 45 minutes before each kickoff of either league.
  College props  (fix A4.) From 40 minutes to 3 hours after 12:13 UTC daily (mode "day") and after
                 16:13, 20:13 and 23:13 UTC on Saturdays (mode "kick"), August to January: if no
                 College props run created since 20 minutes before the slot is queued, running or
                 succeeded, start one with that mode. Two failures and it is left alone. It costs
                 only what the skipped run would have (up to 8 credits a game per snapshot).
  QB check       (Dec 15, 2026.) From 40 minutes to 3 hours after 17:00 UTC (noon EST; 1 pm in EDT),
                 Monday to Saturday, September to February: if no QB starter check run created since
                 16:40 UTC is queued, running or succeeded, start one (workflow_dispatch skips its
                 18-hour gate, and the gate then stops the day's late scheduled run from repeating
                 it). Free: nfelo's public file, no Odds API. Two failures and it is left alone.
  Shadow columns (Dec 23, 2026, second review F6.) No Odds API credits. Daily: from 40 minutes to 3 hours
                 after 13:31 UTC (September to February), if no run of both boards created since 20
                 minutes before is queued, running or succeeded, start one (the late scheduled run then
                 cancels itself). Kickoffs: from 66 to 45 minutes before each NFL kickoff, or
                 college Playoff kickoff, if no run of that board created in the 90 minutes before it is
                 queued, running or succeeded, start one for that board only. The inactives are in by
                 then (they are due 90 minutes before and merged about 75 to 55 before), and the run has
                 time to finish: a game that kicks off before it ends is left out of that run
                 (shadow_columns.merge). Never for bowls, which no test counts. Two failures and it is
                 left alone; a run cancelled in the queue is started again.
  Prop coverage  Reads docs/props/coverage.json (scripts/props_coverage.py) and raises each problem
                 once, at the first check after it appears (since the previous Watchdog run): an
                 NFL game that kicked off with no closing snapshot (only while the closing clock
                 is on), a game left unpriced 3 hours after its daily run (NFL and college), or the
                 Props section's week not matching the board's 3 hours after a build (NFL Props one
                 week ahead, normal around a Monday night game: only from 24 hours after the last
                 kickoff of the board's week, Dec 21, 2026). Each is
                 written to ALERT_FILE; the Action then fails its last step, so GitHub emails, and
                 the chain carries on. It starts nothing for these.
  Injury files   (fix C7, Dec 4, 2026; the college injury tags once went 55 hours, Nov 29 - Dec 1.)
                 In a game week (a game on that league's board kicks off within 7 days either way),
                 raise an alert when a dashboard's injury file has not been refreshed for longer than
                 its limit (INJURY_FILES), and once more for each further 24 hours. "Refreshed" is the
                 newer of the file's own time and the last successful run of the Action that writes
                 it, since those Actions commit only when something changed. The conference
                 availability file counts only from Wednesday 00:00 to Sunday 06:00 ET, when reports
                 are posted (none run Saturday night to Monday evening). The college injury tags count
                 only while the CFB dashboard's week has a game still to play in the next 7 days
                 (Dec 21, 2026: the daily update has no team to read after the week's last game, which
                 raised false alerts on Dec 7 and 14). Same rules as the status
                 page (rhyman7.github.io/status/): change both together. Alerts only; starts nothing.
  Dashboards     (Dec 7, 2026; the CFB dashboard went Dec 3 - Dec 6 without a data refresh over
                 championship weekend.) In a game week, raise an alert when a dashboard's data file
                 (data/data.json, written by its Claude daily update task) is older than 54 hours, the
                 status page's red line, and once more for each further 24 hours. Same machinery as
                 the injury files (DASHBOARD_FILES). A scheduled task can't be restarted from here:
                 alerts only.
  Results        (Dec 7, 2026; college week 14 was still ungraded on Dec 7.) Raise an alert when a game
                 on a value board kicked off more than 48 hours ago and the board is still graded only
                 through an earlier date (meta.games_through), and once more for each further 24 hours.
                 Usually the results source (nflverse, cfbfastR) hasn't published yet; the alert says
                 so rather than starting a build. Same rule as the status page's "Results graded" rows.

  Keeps failing  (Dec 22, 2026.) Raise an alert when the last two finished runs of a workflow in STREAKS
                 both failed and nothing has worked since, and once more for each further 24 hours,
                 whether or not a slot is due (the Dec 16-17 college builds failed between slots, and
                 giving up on a slot was only logged). August to December, also when Prop Ladder's
                 prices have not been read for over 3 hours or its last two refreshes failed
                 (bb-value-board's Watchdog has January to June). Rules: scripts/fail_streaks.py, the same file in both repos. Starts nothing.

  Stopped or     (Second review F17 and F31, Dec 23, 2026.) Raise an alert when basketball's Watchdog has had no run for
  unpublished    1.5 hours, a board's live page has missed a build for over an hour, or the shadow log has had nothing
                 new for 36 hours while games are ahead. Starts nothing; scripts/watchdog_alive.py restarts this one.

    python scripts/watchdog.py            # check, start what is due, print what happened
    python scripts/watchdog.py --dry-run  # check and print only

Needs GH_TOKEN (the Action's own token, with actions: write) and GITHUB_REPOSITORY. Prints
"sleep=<seconds>" on its last line: how long until the next check is worth making.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fail_streaks as FS  # noqa: E402

ET = ZoneInfo("America/New_York")
UTC = timezone.utc
MARKET_SLOTS = ((2, 5), (14, 5), (20, 5))       # UTC, the "three a day" cron in market.yml
MARKET_MONTHS = {8, 9, 10, 11, 12, 1, 2}
AVAIL_MONTHS = {8, 9, 10, 11, 12, 1}
AVAIL_KICK = (85, 55)                           # fix G4: minutes before each college kickoff, any day, to check the reports
AVAIL_KICK_LATE = timedelta(minutes=25)         # a kickoff check still counts this long after its time
ACTIVE = {"queued", "in_progress", "waiting", "pending", "requested"}
MIN_SLEEP, MAX_SLEEP = 300, 3600                # at least hourly, so a streak of failures is raised soon (was 5 h until Dec 22, 2026)
PM_DAILY = ((2, 12), (14, 12), (20, 12), (23, 12))   # UTC, polymarket-us-log.yml's "four a day" cron
PM_HOURLY = {5: range(14, 24), 6: range(14, 21)}     # weekday (Sat=5, Sun=6) -> UTC hours with a :52 run
PROPS_MONTHS = {9, 10, 11, 12, 1, 2}            # props.yml's season
PROPS_LEAD = 25                                 # wake this many minutes before each NFL kickoff
PROPS_FROM, PROPS_UNTIL = 30, 8                 # start a close run from 30 to 8 minutes before kickoff
PROPS_DAILY = (12, 47)                          # UTC, the daily "all" run in props.yml
KICKOFF_MONTHS = {8, 9, 10, 11, 12, 1, 2}       # fix A4: Kickoff refresh's season (kickoff.yml cron)
KICK_FROM, KICK_UNTIL = timedelta(minutes=40), timedelta(hours=5)   # start Kickoff refresh for a kickoff this far ahead
KICK_WAKE = (75, 45)                            # wake this many minutes before each kickoff of either league (45: in case an
                                                # older Kickoff refresh run was still finishing at 75 and has since ended)
KICK_RECENT = 10                                # a Kickoff refresh run started this many minutes ago still covers
CFB_PROPS_MONTHS = {8, 9, 10, 11, 12, 1}        # cfb-props.yml's season
CFB_PROPS_DAILY = (12, 13)                      # UTC, mode "day"
CFB_PROPS_SAT = ((16, 13), (20, 13), (23, 13))  # UTC Saturdays, mode "kick"
QB_SLOT = (17, 0)                               # UTC, qb-check.yml's later cron (noon EST)
QB_MONTHS = {9, 10, 11, 12, 1, 2}
QB_DAYS = {0, 1, 2, 3, 4, 5}                    # Monday to Saturday
# Review item I8 (Dec 19, 2026): the two board builds. name, workflow, months, daily slot, extra slots by
# weekday (Sat=5), and the (weekday, slot) whose scheduled run does the full backtest (update.yml: Tuesday's
# run; update-cfb.yml: Monday's 12:xx UTC run).
BOARD_BUILDS = (
    ("Update board", "update.yml", {9, 10, 11, 12, 1, 2}, (11, 17), {}, (1, (11, 17))),
    ("Update college board", "update-cfb.yml", {8, 9, 10, 11, 12, 1}, (12, 43), {5: ((16, 43), (20, 43))}, (0, (12, 43))),
)
SHADOW_MONTHS = {9, 10, 11, 12, 1, 2}           # second review F6: shadow-columns.yml's season
SHADOW_DAILY = (13, 31)                         # UTC, its daily cron
SHADOW_LEAD = 65                                # wake this many minutes before each NFL and college Playoff kickoff
SHADOW_FROM, SHADOW_UNTIL = 66, 45              # start a run from 66 to 45 minutes before
SHADOW_COVERS = 90                              # a run created this many minutes before the kickoff, or later, covers it
PROPS_AFTER = 10                                # with the clock on, wake this many minutes after each kickoff (coverage alert)
COVERAGE = Path(__file__).resolve().parent.parent / "docs" / "props" / "coverage.json"
NFL_BOARD = Path(__file__).resolve().parent.parent / "docs" / "data.json"
CFB_BOARD = Path(__file__).resolve().parent.parent / "docs" / "cfb" / "data.json"
POSTSEASON = Path(__file__).resolve().parent.parent / "data" / "cfb" / "postseason.csv"

# Fix C7: the dashboards' injury files. (name, league, published file, its time field, repo and
# workflow that writes it or None, limit in hours, only in the availability report days?)
# College injury tags: written once a day by the CFB daily update (lands 9:40-9:55 am ET), so 24 h
# plus 2 h for its run time; the other two are written by Actions that run several times a day.
INJURY_FILES = (
    ("NFL injury tags", "nfl", "https://rhyman7.github.io/nfl/data/injuries.json", "generatedAt", ("nfl", "fetch-injuries.yml"), 24, False),
    ("College injury tags", "cfb", "https://rhyman7.github.io/cfb/data/injuries.json", "generatedAt", None, 26, False),
    ("College conference availability reports", "cfb", "https://rhyman7.github.io/cfb/data/availability.json", "fetched", ("cfb", "fetch-availability.yml"), 24, True),
)
GAME_WEEK_DAYS = 7
# Files the daily update refreshes only for teams with a game still to play on the dashboard's week: name ->
# the dashboard's data file (its weekGames). If that can't be read, the ordinary game-week rule applies.
TO_PLAY = {"College injury tags": "https://rhyman7.github.io/cfb/data/data.json"}
# Dec 7, 2026: the dashboards' data files, written once a day by the dashboard daily update tasks
# (Claude scheduled tasks, so there is no Action run to read). 54 h is the status page's red line.
DASHBOARD_FILES = (
    ("NFL dashboard data", "nfl", "https://rhyman7.github.io/nfl/data/data.json", "generatedAt", None, 54, False),
    ("CFB dashboard data", "cfb", "https://rhyman7.github.io/cfb/data/data.json", "generatedAt", None, 54, False),
)
# Dec 22, 2026: workflows raised when their last two finished runs failed (fail_streaks.py)
STREAKS = (("Update board", "update.yml"), ("Update college board", "update-cfb.yml"), ("Market lines", "market.yml"),
           ("Player props", "props.yml"), ("College props", "cfb-props.yml"), ("Kickoff refresh", "kickoff.yml"),
           ("QB starter check", "qb-check.yml"), ("College availability", "cfb-availability.yml"),
           ("Shadow columns", "shadow-columns.yml"))      # second review F31
BOTH_MONTHS = {10, 11, 12, 1, 2}                # both Watchdogs in season: each looks at the other (F17)
LIVE_FEEDS = (("NFL board", "docs/feed/nfl.json"), ("College board", "docs/feed/cfb.json"))   # F31
LIVE_SITE = "https://rhyman7.github.io/fb-value-board/"
PFF_BUILDS = (("NFL board", "update.yml"), ("College board", "update-cfb.yml"))    # second review F49
PFF_STEP = "PFF data missing"      # the step both builds run only when the private PFF data could not be read
PFF_LOOK = 40                      # builds looked back through while it lasts, about 4 days in season
OTHER_WATCHDOG = "https://api.github.com/repos/rhyman7/bb-value-board/actions/workflows/watchdog.yml/runs?per_page=20"
SHADOW_LOG_H = 36        # the shadow log is written daily; its longest gap Dec 4-23, 2026 was 30 hours
LADDER_MONTHS = {8, 9, 10, 11, 12}              # Prop Ladder's prices; bb-value-board's Watchdog has January to June
RESULTS_LIMIT_H = 48     # a finished game still ungraded this long after kickoff is raised


def clock_on() -> bool:
    """The closing-props clock runs only when the repository variable PROPS_CLOSE_CLOCK is "on"."""
    return os.environ.get("PROPS_CLOSE_CLOCK", "").strip().lower() == "on"


def nfl_kickoffs(path: Path = NFL_BOARD) -> list[datetime]:
    """The distinct kickoff times (UTC) on the published NFL board; empty if it can't be read.
    The college board (docs/cfb/data.json) has the same slate shape, so this reads it too."""
    try:
        games = (json.loads(Path(path).read_text()).get("slate") or {}).get("games") or []
    except (OSError, ValueError):
        return []
    out = set()
    for g in games:
        ko = str(g.get("kickoff") or "").replace("Z", "")
        try:
            out.add(datetime.strptime(ko, "%Y-%m-%dT%H:%M").replace(tzinfo=UTC))
        except ValueError:
            continue
    return sorted(out)


def board_kickoffs(paths=(NFL_BOARD, CFB_BOARD)) -> list[datetime]:
    """The distinct kickoff times (UTC) on both published boards (fix A4)."""
    return sorted({k for p in paths for k in nfl_kickoffs(p)})


def playoff_kickoffs(board: Path = CFB_BOARD, listing: Path = POSTSEASON) -> list[datetime]:
    """The kickoff times (UTC) of the College Football Playoff games on the college board, by ESPN id from
    data/cfb/postseason.csv (nflmodel/bowls.py writes it). Bowls and regular-season games are not included."""
    try:
        with open(listing, newline="") as f:
            cfp = {r["game_id"] for r in csv.DictReader(f) if r.get("kind") == "cfp"}
        games = (json.loads(Path(board).read_text()).get("slate") or {}).get("games") or []
    except (OSError, ValueError, KeyError):
        return []
    out = set()
    for g in games:
        if str(g.get("game_id")) in cfp and g.get("kickoff"):
            try:
                out.add(datetime.strptime(str(g["kickoff"]).replace("Z", ""), "%Y-%m-%dT%H:%M").replace(tzinfo=UTC))
            except ValueError:
                continue
    return sorted(out)


def shadow_daily_slot(now: datetime) -> datetime | None:
    """The daily Shadow columns run this check is for: today's 13:31 UTC if it was 40 minutes to 3 hours ago (F6)."""
    if now.month not in SHADOW_MONTHS:
        return None
    slot = datetime(now.year, now.month, now.day, *SHADOW_DAILY, tzinfo=UTC)
    return slot if timedelta(minutes=40) <= now - slot < timedelta(hours=3) else None


def shadow_kick_due(now: datetime, kickoffs: list[datetime]) -> datetime | None:
    """The earliest kickoff 66 to 45 minutes away, when a last shadow run should start (F6)."""
    if now.month not in SHADOW_MONTHS:
        return None
    for k in kickoffs:
        if timedelta(minutes=SHADOW_UNTIL) <= k - now <= timedelta(minutes=SHADOW_FROM):
            return k
    return None


def shadow_run_covers(board: str):
    """Which Shadow columns runs count for `board` ("nfl", "cfb" or "both"): shadow-columns.yml's run-name ends
    "(nfl)", "(cfb)" or "(both)"; runs before Dec 23, 2026 have no suffix and did both."""
    others = {"nfl": ("(cfb)",), "cfb": ("(nfl)",), "both": ("(nfl)", "(cfb)")}[board]
    return lambda r: not any(o in (r.get("display_title") or "") for o in others)


def kickoff_due(now: datetime, kickoffs: list[datetime]) -> datetime | None:
    """The earliest kickoff 40 minutes to 5 hours away, when Kickoff refresh should be alive (fix A4)."""
    if now.month not in KICKOFF_MONTHS:
        return None
    for k in kickoffs:
        if KICK_FROM <= k - now <= KICK_UNTIL:
            return k
    return None


def avail_kick_slot(now: datetime, kickoffs: list[datetime]) -> tuple[datetime, datetime] | None:
    """Fix G4 (Dec 16, 2026): the College availability check due now before a college kickoff, any day:
    (slot, kickoff) for the latest slot 85 or 55 minutes before a board kickoff that began at most 25
    minutes ago (and before that kickoff). The CFP's final report is due 90 minutes before kickoff; the
    MAC posted Buffalo's bowl Game Day report about 60 minutes before (Dec 15, 2026)."""
    if now.month not in AVAIL_MONTHS:
        return None
    due = [(k - timedelta(minutes=m), k) for k in kickoffs for m in AVAIL_KICK
           if k - timedelta(minutes=m) <= now < min(k - timedelta(minutes=m) + AVAIL_KICK_LATE, k)]
    return max(due) if due else None


def cfb_props_slots(day) -> list[tuple[datetime, str]]:
    """College props' scheduled runs on one UTC date: (time, mode), in order."""
    out = [(datetime(day.year, day.month, day.day, *CFB_PROPS_DAILY, tzinfo=UTC), "day")]
    if day.weekday() == 5:
        out += [(datetime(day.year, day.month, day.day, h, m, tzinfo=UTC), "kick") for h, m in CFB_PROPS_SAT]
    return out


def cfb_props_slot(now: datetime) -> tuple[datetime, str] | None:
    """The College props run this check is for: the latest slot 40 minutes to 3 hours ago, with its mode (fix A4)."""
    if now.month not in CFB_PROPS_MONTHS:
        return None
    past = [x for back in (1, 0) for x in cfb_props_slots((now - timedelta(days=back)).date())
            if now - x[0] >= timedelta(minutes=40)]
    if past and now - past[-1][0] < timedelta(hours=3):
        return past[-1]
    return None


def props_close_due(now: datetime, kickoffs: list[datetime]) -> datetime | None:
    """The earliest kickoff whose closing snapshot is due now (30 to 8 minutes before it), else None."""
    if now.month not in PROPS_MONTHS:
        return None
    for k in kickoffs:
        if timedelta(minutes=PROPS_UNTIL) <= k - now <= timedelta(minutes=PROPS_FROM):
            return k
    return None


def _t(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def market_slot(now: datetime) -> datetime | None:
    """The daily slot this check is for: the latest one 40 minutes to 3 hours ago, else None."""
    if now.month not in MARKET_MONTHS:
        return None
    for back in (0, 1):
        day = (now - timedelta(days=back)).date()
        for h, m in reversed(MARKET_SLOTS):
            slot = datetime(day.year, day.month, day.day, h, m, tzinfo=UTC)
            if timedelta(minutes=40) <= now - slot < timedelta(hours=3):
                return slot
    return None


def pm_slots(day) -> list[datetime]:
    """The Polymarket US log's scheduled times on one UTC date, in order."""
    out = [datetime(day.year, day.month, day.day, h, m, tzinfo=UTC) for h, m in PM_DAILY]
    out += [datetime(day.year, day.month, day.day, h, 52, tzinfo=UTC) for h in PM_HOURLY.get(day.weekday(), ())]
    return sorted(out)


def pm_slot(now: datetime) -> datetime | None:
    """The Polymarket US log slot this check is for: the latest one at least 40 minutes ago, if under 3 hours ago."""
    past = [t for back in (1, 0) for t in pm_slots((now - timedelta(days=back)).date())
            if now - t >= timedelta(minutes=40)]
    if past and now - past[-1] < timedelta(hours=3):
        return past[-1]
    return None


def build_slots(day, cfg) -> list[datetime]:
    """A board build's scheduled times on one UTC date, in order (I8)."""
    _, _, months, daily, extra, _ = cfg
    if day.month not in months:
        return []
    out = [datetime(day.year, day.month, day.day, *daily, tzinfo=UTC)]
    out += [datetime(day.year, day.month, day.day, h, m, tzinfo=UTC) for h, m in extra.get(day.weekday(), ())]
    return sorted(out)


def build_slot(now: datetime, cfg) -> tuple[datetime, bool] | None:
    """The board-build slot this check is for (the latest at least 40 minutes ago, if under 3 hours ago)
    and whether its scheduled run does the full backtest (I8)."""
    past = [t for back in (1, 0) for t in build_slots((now - timedelta(days=back)).date(), cfg)
            if now - t >= timedelta(minutes=40)]
    if not past or now - past[-1] >= timedelta(hours=3):
        return None
    t = past[-1]
    wd, hm = cfg[5]
    return t, (t.weekday() == wd and (t.hour, t.minute) == hm)


def full_backtest_run(r: dict) -> bool:
    """A board build that did the full backtest: a scheduled run (on a backtest slot) or one started with
    backtest on, which the workflows' run-name marks "(backtest)" (I8)."""
    return r.get("event") == "schedule" or "(backtest)" in (r.get("display_title") or "")


def props_daily_slot(now: datetime) -> datetime | None:
    """The daily Player props run this check is for: today's 12:47 UTC if it was 40 minutes to 3 hours ago."""
    if now.month not in PROPS_MONTHS:
        return None
    slot = datetime(now.year, now.month, now.day, *PROPS_DAILY, tzinfo=UTC)
    return slot if timedelta(minutes=40) <= now - slot < timedelta(hours=3) else None


def qb_slot(now: datetime) -> datetime | None:
    """The QB starter check this check is for: today's 17:00 UTC if it was 40 minutes to 3 hours ago, Monday to Saturday."""
    if now.month not in QB_MONTHS or now.weekday() not in QB_DAYS:
        return None
    slot = datetime(now.year, now.month, now.day, *QB_SLOT, tzinfo=UTC)
    return slot if timedelta(minutes=40) <= now - slot < timedelta(hours=3) else None


def _coverage_rules():
    import importlib.util
    spec = importlib.util.spec_from_file_location("props_coverage", Path(__file__).resolve().parent / "props_coverage.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def coverage_alerts(cov: dict, since: datetime, now: datetime, clock: bool) -> list[str]:
    """Each prop-coverage problem that appeared in (since, now], once. `cov` is docs/props/coverage.json."""
    if not cov:
        return []
    R = _coverage_rules()
    out = []
    names = {"nfl": "NFL", "cfb": "College"}
    for lg in ("nfl", "cfb"):
        b = cov.get(lg) or {}
        slot = R.last_daily(now, R.RULES[lg]["daily_utc"])
        slot_due = slot + timedelta(hours=R.RULES["grace_hours"])
        for g in b.get("games") or []:
            st = R.judge(lg, g, now)
            ko = R._t(g.get("kickoff"))
            if lg == "nfl" and clock and st["close"] == "missed" and ko and since < ko <= now:
                out.append(f"NFL props: {g['label']} kicked off {ko:%a %H:%M} UTC with no closing snapshot")
            if st["pricing"] == "missing" and since < slot_due <= now:
                out.append(f"{names[lg]} props: {g['label']} ({ko:%a %H:%M} UTC) has no pricing snapshot after the {slot:%a %H:%M} UTC run")
        off = R.week_off_due(lg, b)
        if off and since < off <= now:
            out.append(f"{names[lg]} props: the Props section is on Week {b.get('props_week')}, the board on Week {b.get('board_week')}")
    return out


def game_week(t: datetime, kickoffs: list[datetime]) -> bool:
    """A league is in a game week when a game on its board kicks off within 7 days of `t`, either way."""
    return any(abs(k - t) <= timedelta(days=GAME_WEEK_DAYS) for k in kickoffs)


def games_to_play(t: datetime, kickoffs: list[datetime]) -> bool:
    """A game kicks off after `t` and within the next 7 days."""
    return any(timedelta(0) < k - t <= timedelta(days=GAME_WEEK_DAYS) for k in kickoffs)


def report_days(t: datetime) -> bool:
    """Wednesday 00:00 to Sunday 06:00 ET: when the conference availability reports are posted."""
    et = t.astimezone(ET)
    return et.weekday() in (2, 3, 4, 5) or (et.weekday() == 6 and et.hour < 6)


def injury_overdue(t: datetime, last: datetime | None, limit_h: float, report_only: bool,
                   kickoffs: list[datetime], to_play: bool = False) -> int | None:
    """At time `t`: None if the file is within its limit (or the rule doesn't apply then); otherwise
    how many whole days past the limit it is (0 in the first 24 hours)."""
    in_scope = games_to_play(t, kickoffs) if to_play else game_week(t, kickoffs)
    if not in_scope or (report_only and not report_days(t)):
        return None
    if last is None:
        return 0
    over = t - last - timedelta(hours=limit_h)
    return int(over / timedelta(hours=24)) if over > timedelta(0) else None


def injury_alerts(items: list[dict], since: datetime, now: datetime) -> list[str]:
    """Each injury file newly overdue in (since, now], plus once more for each further 24 hours.
    `items`: dicts with name, last (datetime or None), limit_h, report_only, kickoffs, and to_play for a
    file that counts only while a game is still to play."""
    out = []
    for it in items:
        args = (it["last"], it["limit_h"], it["report_only"], it["kickoffs"], it.get("to_play", False))
        n_now, n_then = injury_overdue(now, *args), injury_overdue(since, *args)
        if n_now is None or (n_then is not None and n_then >= n_now):
            continue
        last = it["last"]
        when = f"last refreshed {last:%a %b %-d %H:%M} UTC, {(now - last).total_seconds() / 3600:.0f} h ago" if last else "no refresh time found"
        out.append(f"{it['name']}: not refreshed in over {it['limit_h']} h during a game week ({when})")
    return out


def _get_json(url: str, token: bool = False):
    h = {"Accept": "application/vnd.github+json", "User-Agent": "fb-value-board-watchdog"}
    if token and os.environ.get("GH_TOKEN"):
        h["Authorization"] = f"Bearer {os.environ['GH_TOKEN']}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as r:
        return json.loads(r.read())


def injury_items(now: datetime, files=INJURY_FILES) -> list[dict]:
    """Read each dashboard injury file (or, with files=DASHBOARD_FILES, each dashboard data file) and the
    last successful run of the Action that writes it (public, no credits)."""
    kicks = {"nfl": nfl_kickoffs(NFL_BOARD), "cfb": nfl_kickoffs(CFB_BOARD)}
    items = []
    for name, lg, url, field, wf, limit_h, report_only in files:
        times = []
        try:
            t = (_get_json(f"{url}?t={int(now.timestamp())}") or {}).get(field)
            if t:
                times.append(_t(str(t)))
        except Exception as e:
            print(f"{name}: file could not be read ({str(e)[:80]}).")
        if wf:
            try:
                runs = _get_json(f"https://api.github.com/repos/rhyman7/{wf[0]}/actions/workflows/{wf[1]}/runs?status=success&per_page=1",
                                 token=True).get("workflow_runs") or []
                if runs:
                    times.append(_t(runs[0].get("updated_at") or runs[0]["created_at"]))
            except Exception as e:
                print(f"{name}: {wf[1]} runs could not be read ({str(e)[:80]}).")
        if not times:                             # nothing could be read: say so, raise nothing
            print(f"{name}: no refresh time could be read; not checked.")
            continue
        last = max(times)
        ks, to_play = kicks[lg], False
        if name in TO_PLAY:
            try:
                ks = [_t(g["start"]) for g in _get_json(f"{TO_PLAY[name]}?t={int(now.timestamp())}")["weekGames"]
                      if g.get("start") and not g.get("completed")]
                to_play = True
            except Exception as e:
                print(f"{name}: the dashboard's games could not be read ({str(e)[:80]}); using the board's.")
        scope = ("games still to play" if games_to_play(now, ks) else "no game left to play in the next 7 days") if to_play \
            else ("game week" if game_week(now, ks) else "no game within 7 days")
        print(f"{name}: last refreshed {last:%a %H:%M} UTC ({(now - last).total_seconds() / 3600:.1f} h ago; "
              f"limit {limit_h} h{', Wed-Sat report days only' if report_only else ''}; "
              f"{scope}).")
        items.append({"name": name, "last": last, "limit_h": limit_h, "report_only": report_only, "kickoffs": ks, "to_play": to_play})
    return items


def _through(s) -> datetime | None:
    """meta.games_through ("Dec 6, 2026") as the end of that day, US Eastern."""
    try:
        d = datetime.strptime(str(s).strip(), "%b %d, %Y")
    except ValueError:
        return None
    return (d + timedelta(days=1)).replace(tzinfo=ET).astimezone(UTC)


def results_overdue(t: datetime, through: datetime | None, kickoffs: list[datetime],
                    limit_h: float = RESULTS_LIMIT_H) -> int | None:
    """At time `t`: None when every game that kicked off more than limit_h ago is on or before the
    graded date; otherwise how many whole days past the limit the oldest such game is."""
    late = [k for k in kickoffs if (through is None or k >= through) and t - k > timedelta(hours=limit_h)]
    if not late:
        return None
    return int((t - min(late) - timedelta(hours=limit_h)) / timedelta(hours=24))


def results_alerts(boards: list[dict], since: datetime, now: datetime) -> list[str]:
    """Each value board newly behind on grading in (since, now], plus once more for each further 24 h.
    `boards`: dicts with name, through (datetime or None), through_text, kickoffs."""
    out = []
    for b in boards:
        n_now = results_overdue(now, b["through"], b["kickoffs"])
        n_then = results_overdue(since, b["through"], b["kickoffs"])
        if n_now is None or (n_then is not None and n_then >= n_now):
            continue
        late = [k for k in b["kickoffs"] if (b["through"] is None or k >= b["through"]) and now - k > timedelta(hours=RESULTS_LIMIT_H)]
        out.append(f"{b['name']}: {len(late)} game(s) that kicked off over {RESULTS_LIMIT_H} h ago are still ungraded "
                   f"(graded through {b['through_text'] or 'unknown'}; first kickoff {min(late):%a %b %-d %H:%M} UTC). "
                   "Usually the results source hasn't published yet; the next board build grades them once it has.")
    return out


def results_boards() -> list[dict]:
    """The two value boards' graded-through date and the kickoffs on their slates (the committed files)."""
    out = []
    for name, path in (("NFL Value Board results", NFL_BOARD), ("College Value Board results", CFB_BOARD)):
        try:
            meta = json.loads(Path(path).read_text()).get("meta") or {}
        except (OSError, ValueError):
            print(f"{name}: board file could not be read; not checked.")
            continue
        txt = meta.get("games_through")
        out.append({"name": name, "through": _through(txt), "through_text": txt, "kickoffs": nfl_kickoffs(path)})
    return out


def availability_window(now: datetime) -> bool:
    """Is this a time the conferences post Game Day reports? (The old tasks' hours.)"""
    et = now.astimezone(ET)
    if et.month not in AVAIL_MONTHS:
        return False
    mins = et.hour * 60 + et.minute
    if et.weekday() == 5:                         # Saturday
        return 9 * 60 + 20 <= mins < 22 * 60
    if et.weekday() in (1, 2, 3, 4):              # Tuesday to Friday
        return 15 * 60 + 20 <= mins < 20 * 60
    return False


def decide(runs: list[dict], since: datetime) -> tuple[bool, str]:
    """Start a run? `runs` are the workflow's recent runs; only those created at or after `since`
    count. Returns (start, reason)."""
    recent = [r for r in runs if _t(r["created_at"]) >= since]
    active = [r for r in runs if r.get("status") in ACTIVE]
    if active:
        return False, f"run {active[0]['id']} is {active[0]['status']}"
    ok = [r for r in recent if r.get("conclusion") == "success"]
    if ok:
        return False, f"run {ok[0]['id']} succeeded at {ok[0]['created_at']}"
    failed = [r for r in recent if r.get("status") == "completed"]
    if len(failed) >= 2:
        return False, "gave up: " + ", ".join(f"run {r['id']} {r.get('conclusion')}" for r in failed[:3])
    why = "GitHub's schedule did not start one"
    if failed:
        why = f"run {failed[0]['id']} ended {failed[0].get('conclusion')}"
    return True, why


def next_sleep(now: datetime, acted: bool, kickoffs: list[datetime] = (), soon: bool = False,
               windows: list[datetime] = (), cfb_kicks: list[datetime] = (),
               shadow_kicks: list[datetime] = ()) -> int:
    """Seconds until the next check is worth making. `kickoffs`: NFL kickoff times to wake
    PROPS_LEAD minutes before (only when the closing-props clock is on); `soon`: a closing-props run
    was just started, so look again in 5 minutes in case the board-commits queue cancels it."""
    cands = []
    if soon:
        cands.append(now + timedelta(seconds=MIN_SLEEP - 60))
    if acted or availability_window(now):
        cands.append(now + timedelta(minutes=20))
    for k in kickoffs:
        for t in (k - timedelta(minutes=PROPS_LEAD), k + timedelta(minutes=PROPS_AFTER)):
            if t > now and t.month in PROPS_MONTHS:
                cands.append(t)
    for k in windows:                             # fix A4: 75 minutes before each kickoff, both leagues
        for w in KICK_WAKE:
            t = k - timedelta(minutes=w)
            if t > now and t.month in KICKOFF_MONTHS:
                cands.append(t)
    for k in cfb_kicks:                           # fix G4: 85 and 55 minutes before each college kickoff
        for m in AVAIL_KICK:
            t = k - timedelta(minutes=m)
            if t > now and t.month in AVAIL_MONTHS:
                cands.append(t)
    for k in shadow_kicks:                        # F6: 65 minutes before each NFL and college Playoff kickoff
        t = k - timedelta(minutes=SHADOW_LEAD)
        if t > now and t.month in SHADOW_MONTHS:
            cands.append(t)
    for back in (0, 1):                           # F6: the next daily shadow check, 13:31 UTC + 40 minutes
        day = (now + timedelta(days=back)).date()
        t = datetime(day.year, day.month, day.day, *SHADOW_DAILY, tzinfo=UTC) + timedelta(minutes=40)
        if t > now and t.month in SHADOW_MONTHS:
            cands.append(t)
    for back in (0, 1):                           # fix A4: the next College props check, a slot + 40 minutes
        for t, _ in cfb_props_slots((now + timedelta(days=back)).date()):
            t += timedelta(minutes=40)
            if t > now and t.month in CFB_PROPS_MONTHS:
                cands.append(t)
    for back in (0, 1):                           # the next QB check: 17:00 UTC + 40 minutes, Monday to Saturday
        day = (now + timedelta(days=back)).date()
        t = datetime(day.year, day.month, day.day, *QB_SLOT, tzinfo=UTC) + timedelta(minutes=40)
        if t > now and t.month in QB_MONTHS and t.weekday() in QB_DAYS:
            cands.append(t)
    for cfg in BOARD_BUILDS:                      # I8: the next board-build check, a slot + 40 minutes
        for back in (0, 1):
            for t in build_slots((now + timedelta(days=back)).date(), cfg):
                if t + timedelta(minutes=40) > now:
                    cands.append(t + timedelta(minutes=40))
    for back in (0, 1):                           # the next daily props check: 12:47 UTC + 40 minutes
        day = (now + timedelta(days=back)).date()
        t = datetime(day.year, day.month, day.day, *PROPS_DAILY, tzinfo=UTC) + timedelta(minutes=40)
        if t > now and t.month in PROPS_MONTHS:
            cands.append(t)
    for back in (-1, 0, 1):                       # the next market check: a slot + 40 minutes
        day = (now + timedelta(days=back)).date()
        for h, m in MARKET_SLOTS:
            t = datetime(day.year, day.month, day.day, h, m, tzinfo=UTC) + timedelta(minutes=40)
            if t > now and t.month in MARKET_MONTHS:
                cands.append(t)
    for back in (0, 1):                           # the next Polymarket US log check: a slot + 40 minutes
        for t in pm_slots((now + timedelta(days=back)).date()):
            if t + timedelta(minutes=40) > now:
                cands.append(t + timedelta(minutes=40))
    probe = now                                   # the next availability window, by 20-minute steps
    for _ in range(3 * 24 * 7):
        probe += timedelta(minutes=20)
        if availability_window(probe):
            cands.append(probe)
            break
    secs = int((min(cands) - now).total_seconds()) + 60 if cands else MAX_SLEEP
    return max(MIN_SLEEP, min(MAX_SLEEP, secs))


def _api(path: str, method: str = "GET", body: dict | None = None):
    repo = os.environ["GITHUB_REPOSITORY"]
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/{path}", method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}", "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28"})
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read()
    return json.loads(raw) if raw else None


def check(name: str, workflow: str, since: datetime, dry: bool, inputs: dict | None = None,
          ignore_cancelled: bool = False, title_has: str | None = None, only=None) -> bool:
    runs = _api(f"actions/workflows/{workflow}/runs?per_page={40 if (title_has or only) else 15}")["workflow_runs"]
    if title_has:              # props.yml's run-name says which command it ran: count only those
        runs = [r for r in runs if title_has in (r.get("display_title") or "")]
    if only:                   # I8: on a backtest slot, only runs that did the full backtest count
        runs = [r for r in runs if only(r)]
    if ignore_cancelled:       # cancelled in the shared queue before it ran: no credits spent, try again
        runs = [r for r in runs if r.get("conclusion") != "cancelled"]
    start, why = decide(runs, since)
    if not start:
        print(f"{name}: nothing to do ({why}).")
        return False
    if dry:
        print(f"{name}: would start {workflow} ({why}). Dry run, not started.")
        return False
    body = {"ref": "main"}
    if inputs:
        body["inputs"] = inputs
    _api(f"actions/workflows/{workflow}/dispatches", "POST", body)
    print(f"{name}: started {workflow} ({why}).")
    return True


def safe_check(failed: list, name: str, *args, **kw) -> bool:
    """check() that never stops the Watchdog (fix H16, Dec 15, 2026): a GitHub API error on one check is
    printed and noted, the remaining checks still run, and main() raises it as an alert at the end (the
    job ends red after the sleep is recorded, so the chain carries on)."""
    try:
        return check(name, *args, **kw)
    except Exception as e:  # noqa: BLE001
        print(f"{name}: could not be checked ({type(e).__name__}: {str(e)[:120]}).")
        failed.append(name)
        return False


def failing_alerts(failed: list, since: datetime, now: datetime) -> list[str]:
    """Workflows that keep failing, and Prop Ladder prices that stopped (scripts/fail_streaks.py)."""
    out = []
    for name, wf in STREAKS:
        try:
            a = FS.streak_alert(name, _api(f"actions/workflows/{wf}/runs?per_page=100")["workflow_runs"], since, now)
            out += [a] if a else []
        except Exception as e:  # noqa: BLE001
            print(f"{name}: failure streak could not be checked ({type(e).__name__}: {str(e)[:120]}).")
            failed.append(f"{name} (failure streak)")
    if now.month in LADDER_MONTHS:
        try:
            a = FS.prices_alert(_get_json(f"{FS.PRICES_URL}?t={int(now.timestamp())}"), since, now)
            out += [a] if a else []
        except Exception as e:  # noqa: BLE001
            print(f"Prop Ladder prices: could not be read ({type(e).__name__}: {str(e)[:120]}).")
        try:                                      # F18: a step can fail while the prices stay fresh
            a = FS.streak_alert("Prop Ladder refresh", _get_json(FS.REFRESH_RUNS_URL, token=True)["workflow_runs"], since, now)
            out += [a] if a else []
        except Exception as e:  # noqa: BLE001
            print(f"Prop Ladder refresh: failure streak could not be checked ({type(e).__name__}: {str(e)[:120]}).")
    return out


def quiet_alerts(failed: list, since: datetime, now: datetime) -> list[str]:
    """Things that stop without a red run (second review F17, F31): basketball's Watchdog, a board's published
    page, the shadow log; and a board built without the PFF data (F49). Rules: scripts/fail_streaks.py."""
    out = []

    def ask(name, fn):
        try:
            a = fn()
            out.extend([a] if a else [])
        except Exception as e:  # noqa: BLE001
            print(f"{name}: could not be checked ({type(e).__name__}: {str(e)[:120]}).")
    if now.month in BOTH_MONTHS:
        ask("Basketball's Watchdog", lambda: FS.stopped_alert(
            "Basketball's Watchdog", _get_json(OTHER_WATCHDOG, token=True)["workflow_runs"], since, now))
    for name, path in LIVE_FEEDS:
        def live(name=name, path=path):
            mine = json.loads((Path(__file__).resolve().parent.parent / path).read_text())["generated"]
            theirs = _get_json(f"{LIVE_SITE}{path}?t={int(now.timestamp())}")["generated"]
            if FS.built_at(theirs) >= FS.built_at(mine):
                return None
            cs = _api(f"commits?path={path}&since={FS.built_at(theirs):%Y-%m-%dT%H:%M:%SZ}&per_page=100")
            return FS.live_alert(name, theirs, mine, [c["commit"]["committer"]["date"] for c in cs], since, now)
        ask(f"{name} live page", live)
    for name, wf in PFF_BUILDS:
        ask(f"{name} PFF data", lambda name=name, wf=wf: pff_alert(
            name, _api(f"actions/workflows/{wf}/runs?per_page=50")["workflow_runs"], pff_missing, since, now))
    if now.month in SHADOW_MONTHS and any(k > now for k in board_kickoffs()):
        ask("Shadow log", lambda: FS.log_alert(
            "Football shadow log", _api("commits?sha=shadow-log&per_page=1")[0]["commit"]["committer"]["date"], since, now, SHADOW_LOG_H))
    return out


def pff_alert(board: str, runs: list[dict], missing, since: datetime, now: datetime) -> str | None:
    """A board built without the private PFF data (second review F49, Dec 29, 2026): projections move and the run
    stays green. `runs`: the build's recent runs, newest first; `missing(run)`: did its PFF_STEP step run? Asked only
    as far back as the builds without it go, PFF_LOOK at most. Raised once, then once more a day while it lasts."""
    first = last = None
    done = [r for r in runs if r.get("status") == "completed" and r.get("conclusion") in ("success", "failure")]
    for r in done[:PFF_LOOK]:
        if not missing(r):
            break
        first, last = r, last or r
    if not first or not FS._due(FS._t(first.get("updated_at") or first["created_at"]), since, now):
        return None
    return (f"{board}: built without the PFF data since {FS._t(first['created_at']):%a %b %-d %H:%M} UTC, so its projections "
            f"have moved. The PFF_DATA_TOKEN secret may have expired. Latest: {last.get('html_url', '')}").rstrip()


def pff_missing(run: dict) -> bool:
    """Did this build's "PFF data missing" step run? (It is skipped when the PFF data was read.)"""
    jobs = _api(f"actions/runs/{run['id']}/jobs")["jobs"]
    return any(s.get("name") == PFF_STEP and s.get("conclusion") == "success" for j in jobs for s in j.get("steps") or [])


def previous_check(now: datetime) -> datetime:
    """When the previous Watchdog run started, so each coverage problem is raised once; an hour ago if unknown."""
    try:
        me = str(os.environ.get("GITHUB_RUN_ID", ""))
        for r in _api("actions/workflows/watchdog.yml/runs?per_page=5")["workflow_runs"]:
            if str(r.get("id")) != me and _t(r["created_at"]) < now:
                return max(_t(r["created_at"]), now - timedelta(hours=6))
    except Exception:
        pass
    return now - timedelta(hours=1)


def main() -> int:
    dry = "--dry-run" in sys.argv[1:]
    now = datetime.now(UTC)
    print(f"Watchdog check at {now:%Y-%m-%d %H:%M} UTC ({now.astimezone(ET):%a %-I:%M %p} ET)")
    acted, failed = False, []
    slot = market_slot(now)
    if slot:
        acted |= safe_check(failed, f"Market lines, {slot:%H:%M} UTC snapshot", "market.yml", slot - timedelta(minutes=20), dry)
    else:
        print("Market lines: not due (checked from 40 minutes to 3 hours after 02:05, 14:05 and 20:05 UTC).")
    cfb_kicks = []
    try:                                          # fix G4: the college board's kickoffs
        cfb_kicks = [k for k in nfl_kickoffs(CFB_BOARD) if k > now - timedelta(hours=1)]
    except Exception as e:  # noqa: BLE001
        print(f"College kickoffs: could not be read ({type(e).__name__}: {str(e)[:120]}).")
    ak = avail_kick_slot(now, cfb_kicks)
    if ak:
        acted |= safe_check(failed, f"College availability, {ak[0]:%a %H:%M} UTC check before the {ak[1]:%H:%M} UTC kickoff",
                            "cfb-availability.yml", ak[0] - timedelta(minutes=5), dry)
    elif availability_window(now):
        acted |= safe_check(failed, "College availability", "cfb-availability.yml", now - timedelta(minutes=40), dry)
    else:
        print("College availability: outside the Game Day report hours, and no college kickoff in 85 or 55 minutes.")
    pslot = props_daily_slot(now)
    if pslot:
        acted |= safe_check(failed, f"Player props, {pslot:%H:%M} UTC daily run", "props.yml", pslot - timedelta(minutes=20), dry,
                       inputs={"command": "all"}, title_has="(all)")
    else:
        print("Player props daily run: not due (checked from 40 minutes to 3 hours after 12:47 UTC).")
    cps = cfb_props_slot(now)                    # fix A4
    if cps:
        acted |= safe_check(failed, f"College props, {cps[0]:%a %H:%M} UTC {cps[1]} run", "cfb-props.yml",
                            cps[0] - timedelta(minutes=20), dry, inputs={"mode": cps[1]})
    else:
        print("College props: not due (checked from 40 minutes to 3 hours after 12:13 UTC, and 16:13, 20:13 and 23:13 UTC on Saturdays).")
    windows = []
    try:                                          # fix A4: Kickoff refresh alive before each kickoff window
        windows = [k for k in board_kickoffs() if k > now]
    except Exception as e:  # noqa: BLE001
        print(f"Board kickoffs: could not be read ({type(e).__name__}: {str(e)[:120]}).")
    kd = kickoff_due(now, windows)
    if kd:
        acted |= safe_check(failed, f"Kickoff refresh, {kd:%a %H:%M} UTC kickoff", "kickoff.yml",
                            now - timedelta(minutes=KICK_RECENT), dry)
    else:
        nxt = f"next kickoff {windows[0]:%a %H:%M} UTC" if windows else "no kickoff on either board"
        print(f"Kickoff refresh: not due ({nxt}; kept alive from 5 hours to 40 minutes before each kickoff).")
    qs = qb_slot(now)
    if qs:
        acted |= safe_check(failed, f"QB starter check, {qs:%a %H:%M} UTC run", "qb-check.yml", qs - timedelta(minutes=20), dry)
    else:
        print("QB starter check: not due (checked from 40 minutes to 3 hours after 17:00 UTC, Monday to Saturday).")
    for cfg in BOARD_BUILDS:                      # review item I8 (Dec 19, 2026): the two board builds
        bs = build_slot(now, cfg)
        if bs:
            slot, full = bs
            acted |= safe_check(failed, f"{cfg[0]}, {slot:%a %H:%M} UTC build{' (full backtest)' if full else ''}", cfg[1],
                                slot - timedelta(minutes=20), dry, inputs={"backtest": "true"} if full else None,
                                only=full_backtest_run if full else None, ignore_cancelled=True)   # replaced in the board-commits queue: try again
        else:
            print(f"{cfg[0]}: not due (checked from 40 minutes to 3 hours after each scheduled build).")
    pm = pm_slot(now)
    if pm:
        acted |= safe_check(failed, f"Polymarket US log, {pm:%a %H:%M} UTC run", "polymarket-us-log.yml", pm - timedelta(minutes=20), dry)
    else:
        print("Polymarket US log: not due (checked from 40 minutes after each of its runs).")
    ss = shadow_daily_slot(now)                   # second review F6 (Dec 23, 2026): the rechecks' shadow builds
    if ss:
        acted |= safe_check(failed, f"Shadow columns, {ss:%a %H:%M} UTC daily run", "shadow-columns.yml", ss - timedelta(minutes=20),
                            dry, inputs={"board": "both"}, only=shadow_run_covers("both"), ignore_cancelled=True)
    shadow_kicks = {}
    try:
        shadow_kicks = {"nfl": nfl_kickoffs(NFL_BOARD), "cfb": playoff_kickoffs()}
    except Exception as e:  # noqa: BLE001
        print(f"Shadow columns kickoffs: could not be read ({type(e).__name__}: {str(e)[:120]}).")
    due = {b: k for b, ks in shadow_kicks.items() if (k := shadow_kick_due(now, ks))}
    for b, k in due.items():
        acted |= safe_check(failed, f"Shadow columns ({b}), {k:%a %H:%M} UTC kickoff", "shadow-columns.yml",
                            k - timedelta(minutes=SHADOW_COVERS), dry, inputs={"board": b}, only=shadow_run_covers(b),
                            ignore_cancelled=True)
    if not ss and not due:
        print("Shadow columns: not due (checked from 40 minutes to 3 hours after 13:31 UTC, and 66 to 45 minutes "
              "before each NFL and college Playoff kickoff).")
    alerts = []
    since = previous_check(now)
    try:
        cov = json.loads(COVERAGE.read_text()) if COVERAGE.exists() else None
        alerts = coverage_alerts(cov, since, now, clock_on())
    except Exception as e:                        # the check must never stop the Watchdog
        print(f"Prop coverage: could not be checked ({str(e)[:120]}).")
    if not alerts:
        print("Prop coverage: no new problems.")
    try:                                          # fix C7: the dashboards' injury files
        inj = injury_alerts(injury_items(now), since, now)
        alerts += inj
        if not inj:
            print("Injury files: no new problems.")
    except Exception as e:
        print(f"Injury files: could not be checked ({str(e)[:120]}).")
    try:                                          # Dec 7, 2026: the dashboards' data files
        dsh = injury_alerts(injury_items(now, DASHBOARD_FILES), since, now)
        alerts += dsh
        if not dsh:
            print("Dashboard data: no new problems.")
    except Exception as e:
        print(f"Dashboard data: could not be checked ({str(e)[:120]}).")
    try:                                          # Dec 7, 2026: finished games still ungraded
        res = results_alerts(results_boards(), since, now)
        alerts += res
        if not res:
            print("Results: no new problems.")
    except Exception as e:
        print(f"Results: could not be checked ({str(e)[:120]}).")
    stuck = failing_alerts(failed, since, now)    # Dec 22, 2026
    alerts += stuck
    if not stuck:
        print("Keeps failing: no new problems.")
    try:                                          # second review F17, F31
        quiet = quiet_alerts(failed, since, now)
        alerts += quiet
        if not quiet:
            print("Stopped or unpublished: no new problems.")
    except Exception as e:  # noqa: BLE001
        print(f"Stopped or unpublished: could not be checked ({str(e)[:120]}).")
    for a in alerts:
        print(f"ALERT {a}")
    if alerts and os.environ.get("ALERT_FILE"):
        with open(os.environ["ALERT_FILE"], "a") as f:
            f.write("".join(a + "\n" for a in alerts))
    kicks, soon = [], False
    if clock_on():
        try:
            kicks = [k for k in nfl_kickoffs() if k > now - timedelta(minutes=PROPS_AFTER)]
        except Exception as e:  # noqa: BLE001
            print(f"NFL kickoffs: could not be read ({type(e).__name__}: {str(e)[:120]}).")
            failed.append("NFL kickoffs")
        k = props_close_due(now, kicks)
        if k:
            soon = safe_check(failed, f"NFL closing props, {k:%a %H:%M} UTC kickoff", "props.yml", k - timedelta(minutes=PROPS_FROM),
                         dry, inputs={"command": "close"}, ignore_cancelled=True)
        else:
            nxt = f"next kickoff {kicks[0]:%a %H:%M} UTC" if kicks else "no kickoff on the board"
            print(f"NFL closing props: not due ({nxt}; started 30 to 8 minutes before each kickoff).")
    else:
        print("NFL closing props: clock off (repository variable PROPS_CLOSE_CLOCK is not \"on\").")
    print(f"sleep={next_sleep(now, acted, kicks, soon, windows, cfb_kicks, sorted(k for ks in shadow_kicks.values() for k in ks))}")
    if failed:                                    # raised like a coverage alert: the job ends red after the sleep is recorded
        msg = f"Watchdog could not check: {', '.join(failed)} (GitHub API error; see the log)"
        print(f"ALERT {msg}")
        if os.environ.get("ALERT_FILE"):
            with open(os.environ["ALERT_FILE"], "a") as f:
                f.write(msg + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
