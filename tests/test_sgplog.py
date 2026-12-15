"""Same-game pairs record (nflmodel/sgplog.py, fix B5): priced as the page prices them, logged once
per game and kind of link, graded from the archive, no stake."""
import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from nflmodel import parlaylog as PL
from nflmodel import sgplog as S

ROOT = Path(__file__).resolve().parents[1]
CORR = {"game": {"gg|fav|over|3.5-7": 0.2}, "props": {"team|pass_yds@QB|rec_yds@R1": 0.45}, "td": {}}


def _data():
    def prop(p, s, d, L, w, r, tm):
        return {"g": "G1", "m": "prop", "lab": f"{p} {d} {L} {s}", "L": L, "d": d, "s": s, "w": w, "h": 0.0, "tm": tm,
                "bk": {"dk": -115}, "c": {"k": "prop", "p": p, "r": r}}
    legs = [{"g": "G1", "m": "spread", "lab": "DAL -6.5", "L": -6.5, "w": 0.52, "h": 0.0, "bk": {"dk": -110}, "c": {"k": "cover", "tm": "DAL"}},
            {"g": "G1", "m": "total", "lab": "Over 46.5", "L": 46.5, "w": 0.5, "h": 0.0, "bk": {"fd": -110}, "c": {"k": "over"}},
            {"g": "G1", "m": "total", "lab": "Under 46.5", "L": 46.5, "w": 0.5, "h": 0.0, "bk": {"fd": -110}, "c": {"k": "under"}},
            prop("q", "pass_yds", "over", 240.5, 0.5, "QB", "DAL"), prop("r", "rec_yds", "over", 59.5, 0.48, "R1", "DAL")]
    return {"season": 2026, "games": {"G1": {"home": "DAL", "away": "ARI", "spread": 6.5, "ko": "2099-01-02T18:00Z", "week": 9}},
            "legs": legs, "corr": CORR}


def test_logs_the_lifted_pair_once_per_game_and_kind_and_grades_without_a_stake(tmp_path, monkeypatch):
    now = dt.datetime(2099, 1, 1, tzinfo=dt.timezone.utc)
    data = _data()
    assert S.snapshot(data, "nfl", now=now, root=tmp_path) == 2               # gg and team
    assert S.snapshot(data, "nfl", now=now, root=tmp_path) == 0
    log = pd.read_csv(tmp_path / "nfl_sgp_log.csv").set_index("kind")
    gg = log.loc["gg"]
    assert "Over" in gg["legs"] and "Under" not in gg["legs"]                  # the favourite with the over: the link lifts it
    assert gg["chance"] > gg["product"] and log.loc["team"]["qb"] == 1
    assert "units" not in log.columns
    arch = {"games": [{"id": "G1", "home": "DAL", "away": "ARI"}], "results": {"G1": {"home_score": 31, "away_score": 20}},
            "actuals": {"G1": {"q": {"pass_yds": 280}, "r": {"rec_yds": 40}}}}
    monkeypatch.setattr(PL, "_archive", lambda league, season, week: arch)
    assert S.grade("nfl", now=now, root=tmp_path) == 2
    res = pd.read_csv(tmp_path / "nfl_sgp_results.csv").set_index("kind")
    assert res.loc["gg", "result"] == "W" and res.loc["team", "result"] == "L"
    s = S.summary("nfl", root=tmp_path)
    assert s["kinds"]["gg"]["both_won"] == 1.0 and s["kinds"]["qb"]["graded"] == 1 and s["pending"] == 0


_JS = r"""
const fs = require("fs");
const h = fs.readFileSync(process.argv[2], "utf8"), m = h.match(/<script>([\s\S]*?)<\/script>/g);
const c = m[m.length - 1].replace(/^<script>|<\/script>$/g, "");
const b = c.slice(c.indexOf("function Phi("), c.indexOf("function legPrice("));
const cases = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const out = cases.map(k => {
  const J = new Function("CORR", "GAMES", b + ";return {jointGroup};")({[k.lg]: k.corr}, k.games);
  const nl = J.jointGroup(k.legs, true).p, w = J.jointGroup(k.legs.map(l => ({...l, h: 0})), true).p;
  return w / (1 - (nl - w));          // the graded footing: both win, given no push set aside (H10)
});
console.log(JSON.stringify(out));
"""


def test_joint_chance_matches_the_page():
    """The pairs' joint chance is the page's own (site/parlays.html jointGroup, run in node), on the
    graded footing: P(both win) / (1 - P(a push and no loss)), from the page's no-loss and all-win chances."""
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    cases, want = [], []
    for lg in ("nfl", "cfb"):
        path = ROOT / "docs" / "parlays" / f"{lg}.json"
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        now = dt.datetime.fromisoformat(d["built"].replace(" UTC", "")).replace(tzinfo=dt.timezone.utc)
        for r in S.pairs(d, lg, now):
            labs = {x["lab"] for x in r["legs"]}
            legs = [dict(l, lg=lg) for l in d["legs"] if l["g"] == r["game"] and l["lab"] in labs]
            if len(legs) != 2:
                continue
            cases.append({"lg": lg, "corr": d["corr"], "games": {lg + k: v for k, v in d["games"].items()}, "legs": legs})
            want.append(r["chance"])
    if not cases:
        pytest.skip("no leg files")
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        js, cf = Path(t) / "t.js", Path(t) / "c.json"
        js.write_text(_JS)
        cf.write_text(json.dumps(cases))
        got = json.loads(subprocess.run(["node", str(js), str(ROOT / "site" / "parlays.html"), str(cf)],
                                        capture_output=True, text=True, check=True).stdout)
    assert len(got) == len(want)
    assert max(abs(g - w) for g, w in zip(got, want)) < 1e-4


def test_a_push_is_not_counted_as_a_win_fix_h10():
    """Fix H10: a pair with a whole-number leg is logged as P(both win | not a push), not P(no loss)."""
    a = {"m": "spread", "w": 0.4551, "h": 0.0696, "c": {"k": "cover", "tm": "DEL"}}
    b = {"m": "total", "w": 0.5, "h": 0.0, "c": {"k": "over"}}
    p, prod = S.graded(a, b, 0.0, {})
    assert prod == pytest.approx(0.4551 * 0.5 / (1 - 0.0696 * 0.5))
    assert p == pytest.approx(prod, abs=1e-9)                      # rho 0: the copula is the product
    nl, nlprod, _ = S.joint(a, b, 0.0, {})
    assert nlprod == pytest.approx(0.5247 * 0.5) and p < nl        # the old footing counted the push as a win
    a0 = {**a, "h": 0.0}
    assert S.graded(a0, b, 0.2, {}) == S.joint(a0, b, 0.2, {})[:2]  # no push: unchanged
