"""The Watchdog's rules (scripts/watchdog.py): when a skipped Action is started, and when it isn't."""
import json
import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

spec = importlib.util.spec_from_file_location("watchdog", Path(__file__).resolve().parent.parent / "scripts" / "watchdog.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)
UTC = timezone.utc


def run(i, created, status="completed", conclusion="success"):
    return {"id": i, "created_at": created.strftime("%Y-%m-%dT%H:%M:%SZ"), "status": status, "conclusion": conclusion}


def test_market_slot_is_checked_from_40_minutes_to_3_hours_after():
    d = lambda h, m: datetime(2026, 11, 25, h, m, tzinfo=UTC)
    assert W.market_slot(d(14, 30)) is None                      # too soon: GitHub may still start it
    assert W.market_slot(d(14, 45)) == d(14, 5)
    assert W.market_slot(d(17, 0)) == d(14, 5)
    assert W.market_slot(d(17, 10)) is None
    assert W.market_slot(datetime(2026, 11, 26, 0, 30, tzinfo=UTC)) is None
    assert W.market_slot(datetime(2026, 11, 26, 2, 50, tzinfo=UTC)) == datetime(2026, 11, 26, 2, 5, tzinfo=UTC)
    assert W.market_slot(datetime(2026, 5, 10, 14, 50, tzinfo=UTC)) is None      # out of season


def test_availability_hours_match_the_old_tasks():
    et = lambda y, mo, d, h, m: datetime(y, mo, d, h, m, tzinfo=W.ET).astimezone(UTC)
    assert W.availability_window(et(2026, 11, 28, 9, 22))        # Saturday
    assert W.availability_window(et(2026, 11, 28, 21, 22))
    assert not W.availability_window(et(2026, 11, 28, 8, 0))
    assert not W.availability_window(et(2026, 11, 28, 22, 30))
    assert W.availability_window(et(2026, 11, 25, 15, 22))       # Wednesday
    assert W.availability_window(et(2026, 11, 24, 19, 22))       # Tuesday
    assert not W.availability_window(et(2026, 11, 25, 12, 0))
    assert not W.availability_window(et(2026, 11, 23, 16, 0))    # Monday
    assert not W.availability_window(et(2026, 11, 29, 16, 0))    # Sunday
    assert not W.availability_window(et(2026, 4, 4, 12, 0))      # out of season


def test_a_run_github_started_means_nothing_to_do():
    slot = datetime(2026, 11, 25, 14, 5, tzinfo=UTC)
    since = slot - timedelta(minutes=20)
    assert W.decide([run(1, slot + timedelta(minutes=9))], since)[0] is False
    assert W.decide([run(1, slot + timedelta(minutes=30), "in_progress", None)], since)[0] is False
    assert W.decide([run(1, slot - timedelta(hours=6), "queued", None)], since)[0] is False   # anything active


def test_a_skipped_slot_is_started_and_old_runs_do_not_count():
    slot = datetime(2026, 11, 25, 14, 5, tzinfo=UTC)
    start, why = W.decide([run(1, slot - timedelta(hours=12))], slot - timedelta(minutes=20))
    assert start and "did not start" in why


def test_a_failed_run_is_retried_once_then_left_alone():
    slot = datetime(2026, 11, 25, 14, 5, tzinfo=UTC)
    since = slot - timedelta(minutes=20)
    one = [run(2, slot + timedelta(minutes=5), conclusion="failure")]
    start, why = W.decide(one, since)
    assert start and "failure" in why
    two = [run(3, slot + timedelta(minutes=45), conclusion="startup_failure")] + one
    start, why = W.decide(two, since)
    assert not start and why.startswith("gave up")               # never a third: credits are not burned


def test_next_check_is_soon_in_report_hours_and_never_past_five_hours():
    sat = datetime(2026, 11, 28, 12, 0, tzinfo=W.ET).astimezone(UTC)
    assert W.next_sleep(sat, False) <= 21 * 60 + 60
    quiet = datetime(2026, 11, 30, 3, 0, tzinfo=UTC)             # Sunday night ET, after the 02:05 check
    assert W.MIN_SLEEP <= W.next_sleep(quiet, False) <= W.MAX_SLEEP
    just_before = datetime(2026, 11, 30, 14, 40, tzinfo=UTC)     # 5 minutes before the 14:45 check
    assert W.next_sleep(just_before, False) <= 6 * 60 + 60
    assert W.next_sleep(quiet, True) <= 21 * 60 + 60             # after starting a run, look again soon


# Fix C1 (Dec 4, 2026): the closing-props clock


def test_closing_props_due_from_30_to_8_minutes_before_each_kickoff():
    k1 = datetime(2026, 12, 6, 18, 0, tzinfo=UTC)
    k2 = datetime(2026, 12, 6, 21, 5, tzinfo=UTC)
    kicks = [k1, k2]
    assert W.props_close_due(k1 - timedelta(minutes=31), kicks) is None
    assert W.props_close_due(k1 - timedelta(minutes=24), kicks) == k1
    assert W.props_close_due(k1 - timedelta(minutes=8), kicks) == k1
    assert W.props_close_due(k1 - timedelta(minutes=7), kicks) is None       # too late to be a close worth starting
    assert W.props_close_due(k2 - timedelta(minutes=20), kicks) == k2
    assert W.props_close_due(datetime(2026, 5, 10, 17, 35, tzinfo=UTC), [datetime(2026, 5, 10, 18, 0, tzinfo=UTC)]) is None


def test_the_chain_wakes_25_minutes_before_each_kickoff_and_soon_after_starting_a_close():
    k = datetime(2026, 12, 8, 1, 15, tzinfo=UTC)                  # a Monday night game (Sunday afternoons now
    now = datetime(2026, 12, 8, 0, 0, tzinfo=UTC)                 # also wake for the hourly Polymarket runs)
    secs = W.next_sleep(now, False, [k])
    assert secs == int((k - timedelta(minutes=25) - now).total_seconds()) + 60
    assert W.next_sleep(now, False) > secs                                   # off: no kickoff wake-up
    assert W.next_sleep(k - timedelta(minutes=24), False, [k], soon=True) == W.MIN_SLEEP


def test_kickoffs_are_read_from_the_published_board(tmp_path):
    p = tmp_path / "data.json"
    p.write_text('{"slate": {"games": [{"kickoff": "2026-12-06T18:00Z"}, {"kickoff": "2026-12-06T18:00Z"},'
                 ' {"kickoff": "2026-12-06T21:25Z"}, {"kickoff": null}, {}]}}')
    assert W.nfl_kickoffs(p) == [datetime(2026, 12, 6, 18, 0, tzinfo=UTC), datetime(2026, 12, 6, 21, 25, tzinfo=UTC)]
    assert W.nfl_kickoffs(tmp_path / "missing.json") == []


def test_clock_is_off_unless_the_variable_says_on(monkeypatch):
    monkeypatch.delenv("PROPS_CLOSE_CLOCK", raising=False)
    assert not W.clock_on()
    monkeypatch.setenv("PROPS_CLOSE_CLOCK", "off")
    assert not W.clock_on()
    monkeypatch.setenv("PROPS_CLOSE_CLOCK", "on")
    assert W.clock_on()


def test_a_close_cancelled_in_the_queue_is_started_again(monkeypatch):
    k = datetime(2026, 12, 6, 18, 0, tzinfo=UTC)
    since = k - timedelta(minutes=30)
    cancelled = [run(5, k - timedelta(minutes=24), conclusion="cancelled"), run(6, k - timedelta(minutes=19), conclusion="cancelled")]
    sent = []
    monkeypatch.setattr(W, "_api", lambda path, method="GET", body=None:
                        {"workflow_runs": cancelled} if method == "GET" else sent.append((path, body)))
    assert W.check("props", "props.yml", since, False, inputs={"command": "close"}, ignore_cancelled=True)
    assert sent == [("actions/workflows/props.yml/dispatches", {"ref": "main", "inputs": {"command": "close"}})]
    sent.clear()
    assert not W.check("props", "props.yml", since, False)                   # the market rule still gives up after two
    assert sent == []


# ---- fix C3: the daily Player props run and the prop-coverage alerts

def test_props_daily_slot_is_checked_from_40_minutes_to_3_hours_after_12_47():
    d = lambda h, m: datetime(2026, 12, 4, h, m, tzinfo=UTC)
    assert W.props_daily_slot(d(13, 10)) is None
    assert W.props_daily_slot(d(13, 30)) == d(12, 47)
    assert W.props_daily_slot(d(15, 40)) == d(12, 47)
    assert W.props_daily_slot(d(15, 50)) is None
    assert W.props_daily_slot(datetime(2026, 6, 4, 13, 30, tzinfo=UTC)) is None   # out of season


def test_coverage_alert_for_a_missed_close_is_raised_once():
    ko = datetime(2026, 12, 6, 18, 0, tzinfo=UTC)
    g = {"label": "CIN at CLE", "kickoff": ko.strftime("%Y-%m-%dT%H:%M:%SZ"), "pricing": "2026-12-04T21:17:00Z", "close": None}
    cov = {"nfl": {"board_week": 13, "props_week": 13, "games": [g]}}
    now = ko + timedelta(minutes=10)
    a = W.coverage_alerts(cov, ko - timedelta(minutes=15), now, clock=True)
    assert len(a) == 1 and "CIN at CLE" in a[0]
    assert W.coverage_alerts(cov, ko + timedelta(minutes=5), now + timedelta(minutes=20), clock=True) == []   # next check: already raised
    assert W.coverage_alerts(cov, ko - timedelta(minutes=15), now, clock=False) == []                       # clock off: no close expected


def test_coverage_alert_for_an_unpriced_game_and_a_week_mismatch():
    now = datetime(2026, 12, 4, 15, 50, tzinfo=UTC)                     # just after 12:47 + 3 h
    g = {"label": "A at B", "kickoff": "2026-12-06T18:00:00Z", "pricing": None, "close": None}
    cov = {"nfl": {"board_week": 13, "props_week": 13, "games": [g]}}
    assert len(W.coverage_alerts(cov, now - timedelta(minutes=20), now, clock=True)) == 1
    cov = {"nfl": {"board_week": 14, "props_week": 13, "board_built": "2026-12-04T12:40:00Z", "games": []}}
    a = W.coverage_alerts(cov, now - timedelta(minutes=20), now, clock=True)
    assert len(a) == 1 and "Week 13" in a[0]
    assert W.coverage_alerts(None, now, now, clock=True) == []


def _week_cov(props, board, built="2026-12-21T12:03:00Z"):
    return {"nfl": {"board_week": board, "props_week": props, "board_built": built,
                    "games": [{"label": "NE at KC", "week": 15, "kickoff": "2026-12-22T01:15:00Z",
                               "pricing": "2026-12-19T13:30:24Z", "close": "2026-12-22T00:50:00Z"}]}}


def test_nfl_props_one_week_ahead_waits_for_monday_night():
    t = lambda d, h, m=0: datetime(2026, 12, d, h, m, tzinfo=UTC)
    ahead = _week_cov(16, 15)
    assert W.coverage_alerts(ahead, t(21, 14, 55), t(21, 15, 6), clock=True) == []             # Dec 21: the false alert
    assert W.coverage_alerts(_week_cov(16, 15, "2026-12-22T05:00:00Z"), t(22, 7, 50), t(22, 8, 15), clock=True) == []
    a = W.coverage_alerts(ahead, t(23, 1), t(23, 1, 30), clock=True)                           # a stuck board, with no new build
    assert len(a) == 1 and "Week 16" in a[0]
    assert W.coverage_alerts(ahead, t(23, 1, 30), t(23, 2), clock=True) == []                  # raised once
    for props in (14, 17):                                                                     # behind, or two ahead: as before
        assert len(W.coverage_alerts(_week_cov(props, 15), t(21, 14, 55), t(21, 15, 6), clock=True)) == 1
    college = {"cfb": _week_cov(16, 15)["nfl"]}                                                # the wait is NFL only
    assert len(W.coverage_alerts(college, t(21, 14, 55), t(21, 15, 6), clock=True)) == 1


def test_college_tags_count_only_with_a_game_to_play():
    def alert(last, games, since, now):
        it = [{"name": "College injury tags", "last": last, "limit_h": 26, "report_only": False, "kickoffs": games, "to_play": True}]
        return W.injury_alerts(it, since, now)
    t = lambda d, h, m=0: datetime(2026, 12, d, h, m, tzinfo=UTC)
    assert alert(t(6, 7, 50), [t(5, 17), t(6, 1)], t(7, 9), t(7, 13)) == []                    # Dec 7: every game played
    assert len(alert(t(20, 5, 20), [t(19, 17), t(21, 16)], t(21, 3), t(21, 8, 16))) == 1       # Dec 21: a real miss
    assert alert(t(1, 0), [t(20, 17)], t(2, 1), t(2, 4)) == []                                 # next game over 7 days off


def test_college_tags_read_the_dashboard_and_fall_back_to_the_board(monkeypatch):
    now = datetime(2026, 12, 21, 8, 16, tzinfo=UTC)
    board = [datetime(2026, 12, 19, 17, tzinfo=UTC)]
    monkeypatch.setattr(W, "nfl_kickoffs", lambda *a, **k: board)
    files = [f for f in W.INJURY_FILES if f[0] == "College injury tags"]
    games = {"weekGames": [{"start": "2026-12-20T00:00Z", "completed": True}, {"start": "2026-12-21T16:00Z", "completed": False}]}

    def get(url, token=False):
        if "injuries.json" in url:
            return {"generatedAt": "2026-12-20T05:20:16+00:00"}
        if games is None:
            raise OSError("down")
        return games
    monkeypatch.setattr(W, "_get_json", get)
    it = W.injury_items(now, files)[0]
    assert it["to_play"] and it["kickoffs"] == [datetime(2026, 12, 21, 16, tzinfo=UTC)]
    games = None
    it = W.injury_items(now, files)[0]
    assert not it["to_play"] and it["kickoffs"] == board


def test_watchdog_wakes_after_each_kickoff_and_for_the_daily_props_check():
    now = datetime(2026, 12, 6, 17, 40, tzinfo=UTC)
    ko = datetime(2026, 12, 6, 18, 0, tzinfo=UTC)
    secs = W.next_sleep(now, False, [ko - timedelta(hours=1), ko])
    assert secs <= 31 * 60 + 60                                              # kickoff + 10 minutes at the latest
    morning = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    assert W.next_sleep(morning, False) <= int((timedelta(minutes=87)).total_seconds()) + 60


# ---- fix C7: injury-file gaps
def _item(last, limit_h=24, report_only=False, kicks=None):
    kicks = kicks if kicks is not None else [datetime(2026, 11, 28, 17, 0, tzinfo=UTC), datetime(2026, 12, 5, 17, 0, tzinfo=UTC)]
    return {"name": "X", "last": last, "limit_h": limit_h, "report_only": report_only, "kickoffs": kicks}


def test_the_nov_29_college_gap_is_raised_once_then_daily():
    # the college injury tags: last written Sun Nov 29 07:42 UTC, next Tue Dec 1 14:47 UTC (55 h)
    last = datetime(2026, 11, 29, 7, 42, tzinfo=UTC)
    it = [_item(last, limit_h=26)]
    t = last + timedelta(hours=26)
    assert W.injury_alerts(it, t - timedelta(hours=2), t - timedelta(minutes=5)) == []      # not yet
    a = W.injury_alerts(it, t - timedelta(hours=2), t + timedelta(minutes=30))
    assert len(a) == 1 and "over 26 h" in a[0]
    assert W.injury_alerts(it, t + timedelta(minutes=30), t + timedelta(hours=3)) == []      # raised once
    assert len(W.injury_alerts(it, t + timedelta(hours=23), t + timedelta(hours=25))) == 1   # and again a day later


def test_a_once_a_day_write_a_few_minutes_late_is_not_raised():
    last = datetime(2026, 11, 22, 14, 50, tzinfo=UTC)
    assert W.injury_alerts([_item(last, limit_h=26)], last + timedelta(hours=20), last + timedelta(hours=24, minutes=10)) == []


def test_no_alert_outside_a_game_week():
    last = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)
    kicks = [datetime(2026, 12, 5, 17, 0, tzinfo=UTC)]                                   # last game over a week ago
    assert W.injury_alerts([_item(last, kicks=kicks)], last + timedelta(hours=20), last + timedelta(hours=30)) == []
    assert W.game_week(datetime(2026, 12, 1, tzinfo=UTC), kicks)
    assert not W.game_week(datetime(2026, 12, 13, tzinfo=UTC), kicks)


def test_availability_counts_only_wednesday_to_sunday_morning():
    et = lambda d, h: datetime(2026, 12, d, h, 0, tzinfo=W.ET).astimezone(UTC)
    assert not W.report_days(et(6, 12)) and not W.report_days(et(7, 20)) and not W.report_days(et(8, 23))   # Sun noon, Mon, Tue
    assert W.report_days(et(9, 0)) and W.report_days(et(12, 23)) and W.report_days(et(13, 5))             # Wed .. Sun 5 am
    last = et(5, 22)                                                                                  # Saturday night's last run
    it = [_item(last, report_only=True, kicks=[et(12, 15)])]
    assert W.injury_alerts(it, et(7, 18), et(8, 22)) == []          # Sun-Tue: no reports, no alert
    assert len(W.injury_alerts(it, et(8, 22), et(9, 1))) == 1       # still stale once Wednesday starts


def test_a_file_with_no_time_counts_as_overdue_and_is_raised_only_once():
    now = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
    assert len(W.injury_alerts([_item(None)], now - timedelta(hours=1), now)) == 0     # was already due an hour ago
    assert W.injury_overdue(now, None, 24, False, _item(None)["kickoffs"]) == 0


def test_the_dec_3_cfb_dashboard_gap_is_raised_at_54_hours():
    # the CFB dashboard data: written Thu Dec 3 14:44 UTC, next Sun Dec 6 14:37 UTC (72 h)
    last = datetime(2026, 12, 3, 14, 44, tzinfo=UTC)
    kicks = [datetime(2026, 12, 5, 1, 0, tzinfo=UTC)]
    it = [{"name": "CFB dashboard data", "last": last, "limit_h": 54, "report_only": False, "kickoffs": kicks}]
    t = last + timedelta(hours=54)
    assert W.injury_alerts(it, t - timedelta(hours=2), t - timedelta(minutes=5)) == []
    a = W.injury_alerts(it, t - timedelta(hours=2), t + timedelta(minutes=30))
    assert len(a) == 1 and "CFB dashboard data" in a[0] and "over 54 h" in a[0]
    assert [x[0] for x in W.DASHBOARD_FILES] == ["NFL dashboard data", "CFB dashboard data"]


def test_games_through_is_the_end_of_that_day_eastern():
    assert W._through("Nov 28, 2026") == datetime(2026, 11, 29, 5, 0, tzinfo=UTC)
    assert W._through("") is None and W._through(None) is None


def test_ungraded_college_week_14_is_raised_once_then_daily():
    # college board on Dec 7: graded through Nov 28; week 14 kicked off Fri Dec 4 (01:00 UTC Dec 5) to Sat Dec 5
    through = W._through("Nov 28, 2026")
    kicks = [datetime(2026, 12, 5, 1, 0, tzinfo=UTC), datetime(2026, 12, 5, 17, 0, tzinfo=UTC), datetime(2026, 12, 6, 0, 30, tzinfo=UTC)]
    b = [{"name": "College Value Board results", "through": through, "through_text": "Nov 28, 2026", "kickoffs": kicks}]
    first = kicks[0] + timedelta(hours=48)
    assert W.results_alerts(b, first - timedelta(hours=2), first - timedelta(minutes=5)) == []      # within 48 h: normal
    a = W.results_alerts(b, first - timedelta(hours=2), first + timedelta(minutes=30))
    assert len(a) == 1 and "1 game(s)" in a[0] and "graded through Nov 28, 2026" in a[0]
    assert W.results_alerts(b, first + timedelta(minutes=30), first + timedelta(hours=6)) == []      # raised once
    assert len(W.results_alerts(b, first + timedelta(hours=23), first + timedelta(hours=25))) == 1   # and again a day later


def test_graded_games_raise_nothing():
    kicks = [datetime(2026, 12, 6, 18, 0, tzinfo=UTC)]
    b = [{"name": "NFL Value Board results", "through": W._through("Dec 6, 2026"), "through_text": "Dec 6, 2026", "kickoffs": kicks}]
    assert W.results_alerts(b, datetime(2026, 12, 9, tzinfo=UTC), datetime(2026, 12, 10, tzinfo=UTC)) == []


# Dec 10, 2026: the Polymarket US log backup
def test_polymarket_slots_four_a_day_plus_weekend_hours():
    thu = datetime(2026, 12, 10, tzinfo=UTC).date()
    sat = datetime(2026, 12, 12, tzinfo=UTC).date()
    sun = datetime(2026, 12, 13, tzinfo=UTC).date()
    assert [f"{t:%H:%M}" for t in W.pm_slots(thu)] == ["02:12", "14:12", "20:12", "23:12"]
    assert len(W.pm_slots(sat)) == 4 + 10 and len(W.pm_slots(sun)) == 4 + 7
    assert f"{W.pm_slots(sat)[-1]:%H:%M}" == "23:52"


def test_polymarket_slot_is_the_latest_one_40_minutes_to_3_hours_ago():
    d = lambda day, h, m: datetime(2026, 12, day, h, m, tzinfo=UTC)
    assert W.pm_slot(d(10, 14, 40)) is None                        # 28 minutes after 14:12: too soon
    assert W.pm_slot(d(10, 14, 52)) == d(10, 14, 12)
    assert W.pm_slot(d(10, 17, 20)) is None                        # over 3 hours, before 20:52
    assert W.pm_slot(d(11, 0, 10)) == d(10, 23, 12)                # across midnight UTC
    assert W.pm_slot(d(12, 16, 35)) == d(12, 15, 52)               # Saturday: the hourly run
    assert W.pm_slot(d(12, 16, 25)) == d(12, 14, 52)               # :52 run not yet 40 minutes old


def test_a_skipped_polymarket_run_is_started_and_a_late_one_counts():
    slot = datetime(2026, 12, 5, 2, 12, tzinfo=UTC)
    assert W.decide([], slot - timedelta(minutes=20))[0]
    late = [run(1, datetime(2026, 12, 5, 2, 50, tzinfo=UTC), "in_progress", None)]
    assert not W.decide(late, slot - timedelta(minutes=20))[0]
    gw403 = [run(2, slot, conclusion="failure"), run(3, slot + timedelta(minutes=45), conclusion="failure")]
    assert not W.decide(gw403, slot - timedelta(minutes=20))[0]   # two failures: left alone


def test_the_chain_wakes_40_minutes_after_each_polymarket_run():
    now = datetime(2026, 12, 10, 21, 0, tzinfo=UTC)                # a Thursday: 20:52 market check is next
    assert W.next_sleep(now, False) <= 53 * 60 + 60
    sat = datetime(2026, 12, 12, 15, 10, tzinfo=UTC)               # 14:52 + 40 = 15:32
    assert W.next_sleep(sat, False) <= 22 * 60 + 60


# ---- fix A4 (Dec 15, 2026): Kickoff refresh and College props revives ----

def test_kickoff_due_from_5_hours_to_40_minutes_before_either_league():
    k = datetime(2026, 12, 20, 18, 0, tzinfo=UTC)
    assert W.kickoff_due(k - timedelta(hours=2), [k]) == k
    assert W.kickoff_due(k - timedelta(minutes=40), [k]) == k
    assert W.kickoff_due(k - timedelta(hours=5), [k]) == k
    assert W.kickoff_due(k - timedelta(minutes=20), [k]) is None          # too late for the 35-minute refresh
    assert W.kickoff_due(k - timedelta(hours=6), [k]) is None             # too early: a run would end first
    early = datetime(2026, 12, 20, 13, 0, tzinfo=UTC)
    assert W.kickoff_due(k - timedelta(hours=2), [early, k]) == k        # a past kickoff doesn't count
    june = datetime(2026, 6, 6, 18, 0, tzinfo=UTC)
    assert W.kickoff_due(june - timedelta(hours=2), [june]) is None       # out of season


def test_board_kickoffs_reads_both_boards(tmp_path):
    nfl, cfb = tmp_path / "nfl.json", tmp_path / "cfb.json"
    nfl.write_text(json.dumps({"slate": {"games": [{"kickoff": "2026-12-20T18:00Z"}, {"kickoff": "2026-12-20T18:00Z"}]}}))
    cfb.write_text(json.dumps({"slate": {"games": [{"kickoff": "2026-12-19T17:00Z"}]}}))
    assert W.board_kickoffs((nfl, cfb)) == [datetime(2026, 12, 19, 17, 0, tzinfo=UTC), datetime(2026, 12, 20, 18, 0, tzinfo=UTC)]
    assert W.board_kickoffs((tmp_path / "missing.json", cfb)) == [datetime(2026, 12, 19, 17, 0, tzinfo=UTC)]


def test_kickoff_refresh_starts_only_with_no_run_alive_or_just_started():
    now = datetime(2026, 12, 20, 16, 0, tzinfo=UTC)
    since = now - timedelta(minutes=W.KICK_RECENT)
    assert W.decide([], since)[0] is True
    alive = [{"id": 1, "status": "in_progress", "created_at": "2026-12-20T13:00:00Z"}]
    assert W.decide(alive, since)[0] is False
    just = [{"id": 2, "status": "completed", "conclusion": "success", "created_at": "2026-12-20T15:55:00Z"}]
    assert W.decide(just, since)[0] is False
    old = [{"id": 3, "status": "completed", "conclusion": "success", "created_at": "2026-12-20T10:00:00Z"}]
    assert W.decide(old, since)[0] is True                                 # an earlier run that ended doesn't cover


def test_next_sleep_wakes_75_and_45_minutes_before_each_kickoff():
    k = datetime(2026, 12, 19, 17, 0, tzinfo=UTC)                         # a college Saturday kickoff
    now = k - timedelta(hours=3)
    assert W.next_sleep(now, False, windows=[k]) <= int(timedelta(minutes=105).total_seconds()) + 60
    after75 = k - timedelta(minutes=74)
    assert W.next_sleep(after75, False, windows=[k]) <= int(timedelta(minutes=29).total_seconds()) + 60


def test_cfb_props_slot_daily_and_saturday_modes():
    tue = lambda h, m: datetime(2026, 12, 15, h, m, tzinfo=UTC)
    assert W.cfb_props_slot(tue(12, 40)) is None                           # under 40 minutes
    assert W.cfb_props_slot(tue(13, 0)) == (tue(12, 13), "day")
    assert W.cfb_props_slot(tue(15, 10)) == (tue(12, 13), "day")
    assert W.cfb_props_slot(tue(15, 20)) is None                           # over 3 hours
    sat = lambda h, m: datetime(2026, 12, 19, h, m, tzinfo=UTC)
    assert W.cfb_props_slot(sat(17, 0)) == (sat(16, 13), "kick")
    assert W.cfb_props_slot(sat(21, 0)) == (sat(20, 13), "kick")
    assert W.cfb_props_slot(datetime(2026, 12, 20, 0, 0, tzinfo=UTC)) == (sat(23, 13), "kick")   # into Sunday UTC
    assert W.cfb_props_slot(datetime(2026, 12, 15, 16, 0, tzinfo=UTC)) is None   # Tuesday: no 16:13 slot
    assert W.cfb_props_slot(datetime(2026, 3, 3, 13, 0, tzinfo=UTC)) is None    # out of season


def test_main_starts_cfb_props_and_kickoff_when_github_skipped_them(monkeypatch, tmp_path):
    now = datetime(2026, 12, 19, 17, 0, tzinfo=UTC)                        # Saturday, 47 min after the 16:13 slot
    k = now + timedelta(hours=2)
    board = tmp_path / "b.json"
    board.write_text(json.dumps({"slate": {"games": [{"kickoff": k.strftime("%Y-%m-%dT%H:%MZ")}]}}))
    monkeypatch.setattr(W, "NFL_BOARD", board)
    monkeypatch.setattr(W, "CFB_BOARD", board)
    monkeypatch.setattr(W, "board_kickoffs", lambda paths=None: W.nfl_kickoffs(board))
    monkeypatch.setattr(W, "COVERAGE", tmp_path / "none.json")
    monkeypatch.setattr(W, "injury_items", lambda *a, **k: [])
    monkeypatch.setattr(W, "results_boards", lambda: [])

    class FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return now
    monkeypatch.setattr(W, "datetime", FakeDT)
    started = []

    def api(path, method="GET", body=None):
        if method == "POST":
            started.append((path.split("/")[2], body))
            return None
        return {"workflow_runs": []}
    monkeypatch.setattr(W, "_api", api)
    monkeypatch.setattr(W.sys, "argv", ["watchdog.py"])
    W.main()
    names = {w: b for w, b in started}
    assert names["cfb-props.yml"] == {"ref": "main", "inputs": {"mode": "kick"}}
    assert names["kickoff.yml"] == {"ref": "main"}


# ---- Dec 15, 2026: QB starter check revive ----

def test_qb_slot_noon_est_monday_to_saturday():
    d = lambda day, h, m: datetime(2026, 12, day, h, m, tzinfo=UTC)
    assert W.qb_slot(d(15, 17, 30)) is None                     # Tuesday, under 40 minutes
    assert W.qb_slot(d(15, 17, 40)) == d(15, 17, 0)
    assert W.qb_slot(d(15, 19, 55)) == d(15, 17, 0)
    assert W.qb_slot(d(15, 20, 0)) is None                      # 3 hours on
    assert W.qb_slot(d(19, 18, 0)) == d(19, 17, 0)              # Saturday
    assert W.qb_slot(d(20, 18, 0)) is None                      # Sunday: no check
    assert W.qb_slot(datetime(2026, 6, 2, 18, 0, tzinfo=UTC)) is None   # out of season


def test_next_sleep_wakes_for_the_qb_check():
    now = datetime(2026, 12, 16, 17, 10, tzinfo=UTC)            # Wednesday, 10 minutes after the slot
    assert W.next_sleep(now, False) <= 30 * 60 + 60


# fix G4 (Dec 16, 2026): College availability checks 85 and 55 minutes before each college kickoff, any day

def test_avail_kick_slot_85_and_55_minutes_before_any_day():
    tue = datetime(2026, 12, 16, 2, 0, tzinfo=UTC)                         # BUFF@UNT, a Tuesday-night bowl (Mon 9 PM ET)
    assert W.avail_kick_slot(tue - timedelta(minutes=90), [tue]) is None
    assert W.avail_kick_slot(tue - timedelta(minutes=84), [tue]) == (tue - timedelta(minutes=85), tue)
    assert W.avail_kick_slot(tue - timedelta(minutes=58), [tue]) is None   # the 85 check has lapsed (25 minutes)
    assert W.avail_kick_slot(tue - timedelta(minutes=50), [tue]) == (tue - timedelta(minutes=55), tue)
    assert W.avail_kick_slot(tue, [tue]) is None                           # kicked off
    sun = datetime(2027, 1, 3, 20, 0, tzinfo=UTC)                          # a Sunday CFP game
    assert W.avail_kick_slot(sun - timedelta(minutes=55), [sun]) == (sun - timedelta(minutes=55), sun)
    sat = datetime(2026, 12, 19, 17, 0, tzinfo=UTC)                        # two kickoffs: the latest due slot wins,
    later = sat + timedelta(minutes=30)                                    # and one run covers both
    assert W.avail_kick_slot(sat - timedelta(minutes=50), [sat, later]) == (later - timedelta(minutes=85), later)
    assert W.avail_kick_slot(sat - timedelta(minutes=70), [sat, later]) == (sat - timedelta(minutes=85), sat)
    feb = datetime(2027, 2, 6, 20, 0, tzinfo=UTC)
    assert W.avail_kick_slot(feb - timedelta(minutes=55), [feb]) is None    # out of season


def test_next_sleep_wakes_85_and_55_minutes_before_each_college_kickoff():
    k = datetime(2026, 12, 18, 1, 0, tzinfo=UTC)                           # Indiana at BYU, Fri Dec 18, 8 PM ET
    now = k - timedelta(minutes=100)
    assert W.next_sleep(now, False, cfb_kicks=[k]) <= int(timedelta(minutes=15).total_seconds()) + 60
    assert W.next_sleep(k - timedelta(minutes=84), False, cfb_kicks=[k]) <= int(timedelta(minutes=29).total_seconds()) + 60


# Review item I8 (Dec 19, 2026): the two board builds
NFL_B, CFB_B = W.BOARD_BUILDS


def test_build_slot_nfl_daily_and_tuesday_backtest():
    d = lambda day, h, m: datetime(2026, 12, day, h, m, tzinfo=UTC)
    assert W.build_slot(d(19, 11, 50), NFL_B) is None                       # under 40 minutes
    assert W.build_slot(d(19, 12, 0), NFL_B) == (d(19, 11, 17), False)      # Saturday
    assert W.build_slot(d(22, 13, 0), NFL_B) == (d(22, 11, 17), True)       # Tuesday: the full backtest
    assert W.build_slot(d(19, 14, 20), NFL_B) is None                       # 3 hours on
    assert W.build_slot(datetime(2026, 6, 2, 12, 0, tzinfo=UTC), NFL_B) is None


def test_build_slot_college_saturday_and_monday_backtest():
    d = lambda day, h, m: datetime(2026, 12, day, h, m, tzinfo=UTC)
    assert W.build_slot(d(19, 17, 30), CFB_B) == (d(19, 16, 43), False)     # Saturday extra slot
    assert W.build_slot(d(19, 21, 30), CFB_B) == (d(19, 20, 43), False)
    assert W.build_slot(d(21, 13, 30), CFB_B) == (d(21, 12, 43), True)      # Monday 12:43: backtest
    assert W.build_slot(datetime(2027, 2, 3, 13, 30, tzinfo=UTC), CFB_B) is None   # February: off


def test_full_backtest_run_counts_schedule_or_named_runs():
    assert W.full_backtest_run({"event": "schedule", "display_title": "Update board"})
    assert W.full_backtest_run({"event": "workflow_dispatch", "display_title": "Update board (backtest)"})
    assert not W.full_backtest_run({"event": "workflow_dispatch", "display_title": "Update board"})


def test_next_sleep_wakes_40_minutes_after_a_build_slot():
    now = datetime(2026, 12, 19, 11, 20, tzinfo=UTC)
    assert W.next_sleep(now, False) <= 37 * 60 + 60


def test_backtest_day_starts_a_backtest_when_only_quick_builds_ran(monkeypatch):
    now = datetime(2026, 12, 22, 12, 30, tzinfo=UTC)                         # Tuesday
    quick = {**run(1, datetime(2026, 12, 22, 11, 40, tzinfo=UTC)), "event": "workflow_dispatch", "display_title": "Update board"}
    calls = []
    def api(path, method="GET", body=None):
        calls.append((path, method, body))
        return {"workflow_runs": [quick]} if method == "GET" else None
    monkeypatch.setattr(W, "_api", api)
    assert W.check("Update board", "update.yml", now - timedelta(minutes=90), False, inputs={"backtest": "true"},
                   only=W.full_backtest_run, ignore_cancelled=True)
    assert calls[-1][1] == "POST" and calls[-1][2]["inputs"] == {"backtest": "true"}
    # on an ordinary day the same quick build covers the slot
    calls.clear()
    assert not W.check("Update board", "update.yml", now - timedelta(minutes=90), False)


# Second review F6 (Dec 23, 2026): the January rechecks' shadow builds
def test_shadow_runs_are_due_after_the_daily_slot_and_66_to_45_minutes_before_a_kickoff():
    k = datetime(2026, 12, 27, 18, 0, tzinfo=UTC)
    assert W.shadow_kick_due(k - timedelta(minutes=67), [k]) is None
    assert W.shadow_kick_due(k - timedelta(minutes=64), [k]) == k
    assert W.shadow_kick_due(k - timedelta(minutes=44), [k]) is None          # too late to finish
    assert W.shadow_daily_slot(datetime(2026, 12, 27, 14, 0, tzinfo=UTC)) is None
    assert W.shadow_daily_slot(datetime(2026, 12, 27, 14, 12, tzinfo=UTC)) == datetime(2026, 12, 27, 13, 31, tzinfo=UTC)
    assert W.shadow_daily_slot(datetime(2027, 3, 1, 14, 12, tzinfo=UTC)) is None
    now = k - timedelta(minutes=74)
    assert W.next_sleep(now, False, shadow_kicks=[k]) == 9 * 60 + 60          # wakes at 65 minutes


def test_a_shadow_run_covers_only_its_own_board():
    old, both, nfl = ({"display_title": t} for t in ("Shadow columns", "Shadow columns (both)", "Shadow columns (nfl)"))
    assert all(W.shadow_run_covers("nfl")(r) for r in (old, both, nfl))
    assert not W.shadow_run_covers("cfb")(nfl) and not W.shadow_run_covers("both")(nfl)


def test_only_playoff_games_on_the_college_board_get_a_shadow_run(tmp_path):
    b, p = tmp_path / "data.json", tmp_path / "post.csv"
    b.write_text(json.dumps({"slate": {"games": [{"game_id": 1, "kickoff": "2026-12-31T00:30Z"},
                                                   {"game_id": 2, "kickoff": "2026-12-31T17:00Z"},
                                                   {"game_id": 3, "kickoff": "2026-12-31T20:00Z"}]}}))
    p.write_text("game_id,season,kind,note\n1,2026,cfp,x\n2,2026,bowl,y\n")
    assert W.playoff_kickoffs(b, p) == [datetime(2026, 12, 31, 0, 30, tzinfo=UTC)]
    assert W.playoff_kickoffs(b, tmp_path / "none.csv") == []


def test_the_shadow_workflow_names_its_runs_for_the_watchdog():
    y = (Path(W.__file__).resolve().parent.parent / ".github/workflows/shadow-columns.yml").read_text()
    assert "run-name: Shadow columns (${{ inputs.board || 'both' }})" in y and "options: [both, nfl, cfb]" in y
    assert f"{W.SHADOW_DAILY[1]} {W.SHADOW_DAILY[0]} * 9-12,1-2 *" in y


def test_a_board_built_without_the_pff_data_is_raised_once_then_daily():
    """Second review F49: the build stays green without the PFF data, so the Watchdog asks each run for its marker step."""
    d = lambda h: datetime(2026, 12, 29, 0, 0, tzinfo=UTC) + timedelta(hours=h)
    runs = [run(4, d(6)), run(3, d(4), conclusion="cancelled"), run(2, d(2)), run(1, d(0))]      # newest first, as GitHub lists them
    a = lambda gone, since, now, rs=runs: W.pff_alert("NFL board", rs, lambda r: r["id"] in gone, d(since), d(now))
    assert a(set(), 5.5, 6.5) is None                                  # the data was read
    assert a({1, 2}, 5.5, 6.5) is None                                 # it is back in the latest build
    msg = a({4}, 5.5, 6.5)
    assert msg and "NFL board" in msg and "PFF_DATA_TOKEN" in msg and "Dec 29 06:00" in msg
    assert a({4}, 6.5, 7.5) is None                                    # already raised
    assert a({2, 4}, 5.5, 6.5) is None                                 # same trouble since the 02:00 build (a cancelled run says nothing)
    assert a({2, 4}, 25.5, 26.5) is not None                           # a day on
    assert a({4}, 5.5, 6.5, [run(5, d(6.4), status="in_progress", conclusion=None)] + runs) is not None


def test_the_pff_marker_step_is_read_from_the_run_and_is_in_both_builds(monkeypatch):
    jobs = lambda end: {"jobs": [{"steps": [{"name": "PFF data (private)", "conclusion": "success"}, {"name": W.PFF_STEP, "conclusion": end}]}]}
    monkeypatch.setattr(W, "_api", lambda p: jobs("success"))
    assert W.pff_missing({"id": 1})
    monkeypatch.setattr(W, "_api", lambda p: jobs("skipped"))
    assert not W.pff_missing({"id": 1})
    monkeypatch.setattr(W, "_api", lambda p: {"jobs": [{"steps": [{"name": "PFF data (private)", "conclusion": "success"}]}]})
    assert not W.pff_missing({"id": 1})                                # a build from before the step
    for _, wf in W.PFF_BUILDS:
        text = (Path(__file__).resolve().parent.parent / ".github" / "workflows" / wf).read_text()
        assert f"- name: {W.PFF_STEP}\n        if: steps.pff.outcome == 'failure'" in text and "id: pff\n" in text
