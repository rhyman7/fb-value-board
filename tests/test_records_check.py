"""The records check (scripts/records_check.py, review item N9), on throwaway git repos: nothing here
reads the live records, so a bad row can never stop a board through pytest."""
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import records_check as K  # noqa: E402
import records_rules as R  # noqa: E402

NOW = dt.datetime(2026, 12, 23, 18, tzinfo=dt.timezone.utc)
PICKS = "row_id,game_id,market,side,line,odds_net\na,g1,Spread,home,-3.0,-110\nb,g1,Total,under,44.5,150\n"
RES = "row_id,graded_at,home_score,away_score,result,units\na,2026-12-20 01:00,27,20,W,0.9091\n"


@pytest.fixture
def repo(tmp_path):
    def git(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")

    def commit(files):
        for p, t in files.items():
            f = tmp_path / p
            if t is None:
                f.unlink()
            else:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(t)
        git("add", "-A")
        git("commit", "-q", "--allow-empty", "-m", "x")
        return git("rev-parse", "HEAD")
    return SimpleNamespace(root=tmp_path, commit=commit)


def _rules(checks=()):
    return SimpleNamespace(RECORDS=[("data/shadow.csv", "csv", R._started), ("data/*.csv", "csv", None),
                                    ("docs/archive/2*.json", "json", R._archive)], CHECKS=list(checks))


def _run(repo, a, b, checks=()):
    return K.run(a, b, _rules(checks), repo.root, NOW)


def test_adding_rows_or_a_column_is_fine(repo):
    a = repo.commit({"data/x.csv": "id,v\n1,99\n2,5\n"})
    b = repo.commit({"data/x.csv": "id,v,w\n1,99.0,\n2,5,\n3,7,1\n"})
    assert _run(repo, a, b) == ([], [])


@pytest.mark.parametrize("new", ["id,v\n1,98\n2,5\n3,1\n", "id,v\n2,5\n3,1\n", "id\n1\n2\n", None])
def test_a_changed_or_lost_row_fails(repo, new):
    a = repo.commit({"data/x.csv": "id,v\n1,99\n2,5\n"})
    b = repo.commit({"data/x.csv": new})
    bad, _ = _run(repo, a, b)
    assert len(bad) == 1 and "data/x.csv" in bad[0]


def test_one_of_two_identical_rows_lost_fails(repo):
    a = repo.commit({"data/x.csv": "id,v\n1,9\n1,9\n"})
    b = repo.commit({"data/x.csv": "id,v\n1,9\n2,9\n"})
    assert _run(repo, a, b)[0]


def test_a_correction_needs_its_own_new_marker(repo):
    a = repo.commit({"data/x.csv": "id,v\n1,9\n", "data/y.csv": "id,v\n1,9\n"})
    m = json.dumps({"files": ["data/x.csv"], "decision": "test"})
    b = repo.commit({"data/x.csv": "id,v\n1,8\n", "data/corrections/fix.json": m})
    bad, notes = _run(repo, a, b)
    assert not bad and "approved" in notes[0]
    c = repo.commit({"data/x.csv": "id,v\n1,7\n"})                          # the old marker covers nothing new
    assert _run(repo, b, c)[0]
    d = repo.commit({"data/y.csv": "id,v\n1,7\n", "data/corrections/fix2.json": m})   # names another file
    assert "data/y.csv" in _run(repo, c, d)[0][0]


def test_rows_replaced_until_kickoff_then_final(repo):
    rows = "game,kickoff,v\ng1,2026-12-20T18:00Z,{}\ng2,2026-12-27T18:00Z,{}\n"
    a = repo.commit({"data/shadow.csv": rows.format(1, 1)})
    b = repo.commit({"data/shadow.csv": rows.format(1, 2)})
    assert _run(repo, a, b) == ([], [])
    c = repo.commit({"data/shadow.csv": rows.format(2, 2)})
    assert _run(repo, b, c)[0]


def test_an_archived_forecast_and_grade_are_final(repo):
    g = {"games": {"g1": {"kickoff": "2026-12-20T18:00Z", "v": 1}, "g2": {"kickoff": "2026-12-27T18:00Z", "v": 1}}, "results": {}}
    a = repo.commit({"docs/archive/2026_w16.json": json.dumps(g)})
    g["games"]["g2"]["v"] = 2
    g["results"]["g1"] = {"home": 3}
    b = repo.commit({"docs/archive/2026_w16.json": json.dumps(g)})
    assert _run(repo, a, b) == ([], [])
    g["games"]["g1"]["v"], g["results"]["g1"] = 5, {"home": 4}
    c = repo.commit({"docs/archive/2026_w16.json": json.dumps(g)})
    assert "2 problem(s)" in _run(repo, b, c)[0][0]


def test_a_postponed_game_is_open_until_its_new_kickoff(repo):
    """The Rose Bowl, Jan 2, 2027: put back a day by a storm, its refreshed forecast read as a deleted record."""
    def save(ko, v, results=None, drop=False):
        g = {} if drop else {"g1": {"kickoff": ko, "v": v}}
        return repo.commit({"docs/archive/2026_w20.json": json.dumps({"games": g, "results": results or {}})})
    old, ahead, past = "2026-12-22T18:00Z", "2026-12-23T21:00Z", "2026-12-23T01:00Z"
    a = save(old, 1)
    assert _run(repo, a, save(ahead, 2)) == ([], [])                        # put back, not yet played: may be refreshed
    assert "changed: games g1" in _run(repo, a, save(old, 2))[0][0]         # same kickoff: final
    assert "changed: games g1" in _run(repo, a, save(past, 2))[0][0]        # the new kickoff has passed too: final
    assert "deleted: games g1" in _run(repo, a, save(ahead, 2, drop=True))[0][0]
    res = {"g1": {"home": 3}}
    b = save(old, 1, res)
    assert "deleted: games g1" in _run(repo, b, save(ahead, 2, res))[0][0]  # graded: final


def test_a_replayed_game_may_be_rebuilt(repo):
    g = {"games": {"g1": {"kickoff": "2026-09-05T18:00Z", "v": 1, "backfilled": True}}, "results": {"g1": {"home": 3}}}
    a = repo.commit({"docs/archive/2026_w01.json": json.dumps(g)})
    g["games"]["g1"]["v"] = 2
    b = repo.commit({"docs/archive/2026_w01.json": json.dumps(g)})
    assert _run(repo, a, b) == ([], [])


CHECK = [("ledger", R.graded("p.csv", "r.csv", "odds_net"))]


@pytest.mark.parametrize("row, word", [
    ("b,2026-12-20 01:00,27,20,L,-1.0\n", None),            # 47 points, under 44.5
    ("b,2026-12-20 01:00,27,20,W,1.5\n", "doesn't fit"),    # wrong grade
    ("a,2026-12-20 01:00,27,20,W,0.9091\n", "duplicate"),
    ("c,2026-12-20 01:00,27,20,W,0.9091\n", "no pick"),
])
def test_grades(repo, row, word):
    a = repo.commit({"p.csv": PICKS, "r.csv": RES})
    b = repo.commit({"r.csv": RES + row})
    bad, _ = _run(repo, a, b, CHECK)
    assert (not bad) if word is None else word in bad[0]


def test_wrong_units_fail(repo):
    a = repo.commit({"p.csv": PICKS})
    b = repo.commit({"r.csv": RES.replace("0.9091", "1.0")})
    assert "doesn't fit" in _run(repo, a, b, CHECK)[0][0]


def test_a_problem_already_on_main_only_warns(repo):
    a = repo.commit({"p.csv": PICKS, "r.csv": RES.replace("0.9091", "1.0")})
    b = repo.commit({"other.txt": "x"})
    bad, notes = _run(repo, a, b, CHECK)
    assert not bad and "already on main" in notes[0]


def test_a_check_that_cannot_run_fails_once_then_warns(repo):
    a = repo.commit({"p.csv": PICKS, "r.csv": RES})
    b = repo.commit({"r.csv": "row_id\na\n"})
    assert "could not run" in _run(repo, a, b, CHECK)[0][0]
    c = repo.commit({"other.txt": "x"})
    assert not _run(repo, b, c, CHECK)[0]


def test_every_action_that_pushes_a_record_runs_it():
    for f in ("update", "update-cfb", "props", "market"):
        t = (ROOT / ".github" / "workflows" / f"{f}.yml").read_text()
        assert "if git pull --rebase origin main; then python scripts/records_check.py || exit 1; git push && break; fi" in t
        assert "git pull --rebase origin main && git push" not in t


# ---- flags and the college prop rules (Outstanding tracker F34, Jan 2, 2027) ----

def _flag_repo(repo, rows):
    return repo.commit({"data/p.csv": "row_id,market\na,Spread\nb,Team total\nc,1H Total\nd,Teaser\ne,Total\n",
                        "data/r.csv": "row_id,graded_at,result,clv\n" + rows})


def test_a_graded_bet_with_no_close_is_flagged_and_never_stops_a_push(repo):
    a = _flag_repo(repo, "a,2026-12-20 08:00,W,1.5\n")
    b = _flag_repo(repo, "a,2026-12-20 08:00,W,1.5\n" + "".join(f"{x},2026-12-27 08:00,{res},\n" for x, res in zip("bcde", "WWWL")))
    rules = SimpleNamespace(RECORDS=[], CHECKS=[], FLAGS=[("NFL ledger", R.no_close("data/r.csv", "data/p.csv"))])
    bad, notes = K.run(a, b, rules, repo.root, NOW)
    assert bad == [] and notes == ["NFL ledger: 1 graded 2026-12-27 08:00 UTC with no closing price, e.g. e"]
    assert K.run(b, b, rules, repo.root, NOW) == ([], [])
    at, hour = dt.datetime(2026, 12, 27, 8, tzinfo=dt.timezone.utc), dt.timedelta(hours=1)
    t = K.Tree(b, repo.root)
    assert len(K.flags_between(rules, at - hour, at, t)) == 1 and K.flags_between(rules, at, at + hour, t) == []


def test_a_flag_that_cannot_be_read_warns_only(repo):
    a = repo.commit({"x": "1"})
    b = repo.commit({"x": "2"})
    rules = SimpleNamespace(RECORDS=[], CHECKS=[], FLAGS=[("F", lambda t: 1 / 0 if t.text("x") == "2" else [])])
    bad, notes = K.run(a, b, rules, repo.root, NOW)
    assert bad == [] and "could not be read" in notes[0]


def test_an_nfl_game_graded_with_no_closing_snapshot_is_flagged(repo):
    log = "row_id,game_id\n" + "".join(f"{g}{i},{g}\n" for g in "xy" for i in range(8))
    res = "row_id,graded,result,close_price\n" + "".join(f"{g}{i},2026-12-28 05:00,win,{'' if g == 'x' or i == 0 else -110}\n" for g in "xy" for i in range(8))
    t = K.Tree(repo.commit({"data/props/prop_log/2026_w16.csv": log, "data/props/prop_results.csv": res}), repo.root)
    assert R.props_no_close(t) == [("2026-12-28 05:00", "x: 8 of 8 graded props have no closing price")]


def test_college_props_log_box_score_and_closes_are_held(repo):
    head = "game_id,player_id,market,line\n"
    t = K.Tree(repo.commit({"data/props/cfb_prop_log.csv": head + "g,1,m,5.5\ng,1,m,6.5\ng,1,m,5.5\n"}), repo.root)
    assert len(R.college_props(t)) == 1
    now = dt.datetime(2026, 12, 23, 18, tzinfo=dt.timezone.utc)
    assert R._day_after({"commence": "2026-12-22T17:00:00Z"}, now) and not R._day_after({"commence": "2026-12-23T00:00:00Z"}, now)
    d = {"games": {}, "results": {}, "actuals": {"g": {"1": {"rec": 3}}, "h": {}}, "full": ["g"]}
    assert R._archive(d, now) == {"box score g": {"1": {"rec": 3}}}
