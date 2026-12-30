"""The Parlays page's legs (nflmodel/parlays.py): push math, the haircut, prop guards."""
import numpy as np
import pandas as pd

from nflmodel import parlays as X


def _game():
    # home favoured by 3: P(home margin > x) on the projection and the market's curve
    lines = np.arange(-3.5, 10.0, 1.0)
    proj = {x: float(np.clip(0.62 - 0.05 * (x - 0.5), 0.02, 0.98)) for x in lines}
    sp = [{"line": float(x), "home": proj[x] - 0.02, "away": 1 - proj[x] + 0.02, "home_proj": proj[x], "away_proj": 1 - proj[x]} for x in lines]
    to = [{"line": float(x), "over": 0.5, "under": 0.5, "over_proj": 0.5, "under_proj": 0.5} for x in np.arange(40.5, 50.0, 1.0)]
    return {"id": "2026_09_AAA_BBB", "kickoff": "2099-01-01T18:00Z", "home": "BBB", "away": "AAA",
            "market": {"spread": 3.0, "total": 45.5}, "win": {"adj": 0.62, "market": 0.60},
            "books": {"draftkings": {"spread_line": 3.0, "home_spread_odds": -110, "away_spread_odds": -110,
                                     "total_line": 45.5, "over_odds": -110, "under_odds": -110,
                                     "home_moneyline": -150, "away_moneyline": 130}},
            "alts": {"spread": sp, "total": to}}


def test_whole_number_spread_has_push():
    legs = X.game_legs(_game(), "nfl", haircut=1.0)
    home3 = [l for l in legs if l["m"] == "spread" and l["lab"] == "BBB -3"][0]
    # wins if margin > 3 (= the 3.5 line), pushes on exactly 3 (the 2.5 line minus the 3.5 line)
    g = {r["line"]: r["home_proj"] for r in _game()["alts"]["spread"]}
    assert abs(home3["w"] - g[3.5]) < 1e-4
    assert abs(home3["h"] - (g[2.5] - g[3.5])) < 1e-4
    assert home3["bk"] == {"dk": -110}
    away3 = [l for l in legs if l["m"] == "spread" and l["lab"] == "AAA +3"][0]
    assert abs(home3["w"] + home3["h"] + away3["w"] - 1) < 1e-3


def test_haircut_zero_uses_the_market():
    legs = X.game_legs(_game(), "nfl", haircut=0.0)
    ml = [l for l in legs if l["m"] == "ml" and l["c"]["tm"] == "BBB"][0]
    assert abs(ml["w"] - 0.60) < 1e-9 and abs(ml["pm"] - 0.62) < 1e-9


def test_prop_pull_is_capped():
    assert X._pull(0.40, 0.2) == X.PULL_MAX
    assert X._pull(-0.40, 0.2) == -X.PULL_MAX
    assert abs(X._pull(0.05, 0.2) - 0.01) < 1e-12


def test_rung_calibration_is_monotone_and_harsh_at_the_ends():
    p_long = X._fair_rung(1500)        # implied 6.25%
    p_short = X._fair_rung(-1000)      # implied 90.9%
    assert p_long < 1 / 16 and p_short < 10 / 11
    assert X._fair_rung(-200) < X._fair_rung(-400) < X._fair_rung(-1000)


def test_american():
    assert X.american(0.5) == -100 and X.american(0.75) == -300 and X.american(0.2) == 400


def test_alternate_ladders_reach_the_legs(tmp_path):
    """A fetched ladder is stored, matched to the board's game and priced on its legs."""
    import datetime as dt
    import pandas as pd
    from nflmodel import market as M

    class Client:
        last_cost = 0
        def events(self, sport):
            return [{"id": "ev1", "commence_time": "2099-01-01T18:00:00Z", "home_team": "Dallas Cowboys", "away_team": "Arizona Cardinals"}]
        def event_odds(self, event_id, markets, books=None, sport=None):
            self.last_cost = 2
            return {"id": "ev1", "commence_time": "2099-01-01T18:00:00Z", "home_team": "Dallas Cowboys", "away_team": "Arizona Cardinals",
                    "bookmakers": [{"key": "draftkings", "markets": [
                        {"key": "alternate_spreads", "outcomes": [{"name": "Dallas Cowboys", "price": -150, "point": -1.5},
                                                                  {"name": "Arizona Cardinals", "price": 125, "point": 1.5}]},
                        {"key": "alternate_totals", "outcomes": [{"name": "Over", "price": -200, "point": 42.5},
                                                                 {"name": "Under", "price": 160, "point": 42.5}]}]}]}

    now = dt.datetime(2098, 12, 30, tzinfo=dt.timezone.utc)
    assert M.snapshot_alternates(Client(), "nfl", now=now, root=tmp_path, days=5) == 4
    games = pd.DataFrame([{"game_id": "2026_09_ARI_DAL", "home_team": "DAL", "away_team": "ARI", "kickoff": pd.Timestamp("2099-01-01T18:00Z")}])
    q = M.alt_quotes(games, "nfl", root=tmp_path)
    assert q["2026_09_ARI_DAL"]["dk"]["spread"][1.5] == {"home": -150.0, "away": 125.0}
    assert q["2026_09_ARI_DAL"]["dk"]["total"][42.5] == {"over": -200.0, "under": 160.0}
    g = {**_game(), "home": "DAL", "away": "ARI"}
    legs = X.game_legs(g, "nfl", 1.0, q["2026_09_ARI_DAL"])
    dal = [l for l in legs if l["lab"] == "DAL -1.5"][0]
    ari = [l for l in legs if l["lab"] == "ARI +1.5"][0]
    under = [l for l in legs if l["lab"] == "Under 42.5"][0]
    assert dal["bk"] == {"dk": -150} and ari["bk"] == {"dk": 125} and under["bk"] == {"dk": 160}
    assert "moved line" not in dal["t"]


def test_college_uses_its_own_side_total_pairs():
    """College legs get the college gg|fav|over buckets; the NFL keeps its own; prop pairs are shared."""
    nfl, cfb = X.correlations(None, "nfl")["game"], X.correlations(None, "cfb")["game"]
    assert "gg|fav|over|7.5+" in nfl and "gg|fav|over|21+" not in nfl
    assert {"gg|fav|over|7.5-13", "gg|fav|over|13.5-20.5", "gg|fav|over|21+"} <= set(cfb)
    assert "gg|fav|over|7.5+" not in cfb
    assert cfb["gg|fav|over|21+"] > 0.1                          # big college favorites go with the over
    assert {k: v for k, v in nfl.items() if not k.startswith("gg|")} == {k: v for k, v in cfb.items() if not k.startswith("gg|")}


def test_college_passing_td_map_is_off_and_nothing_is_clipped():
    """The college pass_td|QB map (Dec 1, 2026) clipped chances <= 0.223 to 0.001 and >= 0.777 to 0.999;
    fix H2 (Dec 13, 2026) switched it off. College QBs use the college pass_td map, which doesn't clip."""
    import json
    from nflmodel import config as C, props as P
    m = P.PropModel.load(X.prop_params_path("cfb"))
    assert "pass_td|QB" not in m.iso and "pass_td" in m.iso
    d = pd.DataFrame({"pass_td_proj": [0.3, 0.9, 1.3, 1.7, 2.1, 3.0], "pass_att_proj": [20.0, 26, 30, 33, 36, 40]})
    over, _, _ = m.probs(d, "pass_td", "QB", np.full(len(d), 0.5))
    assert np.all((over > 0.01) & (over < 0.99)) and np.all(np.diff(over) > 0)
    # the waiting row's flip still holds the old map, so it can be written back
    row = next(r for r in json.loads((C.DATA / "whats_live.json").read_text())["waiting"] if r["id"] == "cfb-pass-td-correction")
    old = row["flip"]["edits"][0]["value"]
    assert row["flip"]["edits"][0]["create"] and len(old["x"]) == len(old["y"]) == 1001


def test_alternate_rung_label_is_the_number_needed():
    """parlays.rung_label: over 49.5 reads "50+", as the books show it (it read "49+" on the NFL legs)."""
    assert X.rung_label("A Player", 49.5, "rush_yds") == "A Player 50+ rush yds"
    assert X.rung_label("A Player", 9.5, "rec_yds") == "A Player 10+ rec yds"
    assert X.rung_label("A Player", 0.5, "receptions").startswith("A Player 1+ ")


_PAGE_JS = r"""
const fs = require("fs");
const h = fs.readFileSync(process.argv[2], "utf8"), m = h.match(/<script>([\s\S]*?)<\/script>/g);
const c = m[m.length - 1].replace(/^<script>|<\/script>$/g, "");
const b = c.slice(c.indexOf("function Phi("), c.indexOf("function legPrice("));
const td = {"R1|0.5": [0.9335, 1.4537], "R2|0.5": [1.016, 1.4428], "R1|1.5": [1.0066, 1.0309], "R2|1.5": [1.1048, 1.1358]};
const corr = {nfl: {props: {"team|pass_td@QB|anytime_td@R1": 0.4, "team|anytime_td@R1|pass_td@QB": 0.4, "opp|pass_td@QB|pass_td@QB": 0.1}, game: {}, td}};
const J = new Function("CORR", "GAMES", b + ";return {jointGroup, tdNested, pairRho};")(corr, {});
const mk = (tm, s, d, L, w, p, r) => ({lg: "nfl", g: "G", m: "prop", s, d, L, w, h: 0, tm, c: {p, r}});
const out = {};
const q = mk("A", "pass_td", "over", 0.5, 0.8, "p0", "QB"), a = mk("A", "anytime_td", "over", 0.5, 0.45, "p1", "R1"), r2 = mk("A", "anytime_td", "over", 0.5, 0.35, "p2", "R2");
out.nested = J.tdNested(q, a) != null && J.tdNested(q, r2) != null;
out.pairs = [[q, a], [q, r2], [a, r2]].map(g => J.jointGroup(g, true).p);
out.slip3 = J.jointGroup([q, a, r2], true).p;
out.search3 = J.jointGroup([q, a, r2], false).p;
out.four = J.jointGroup([mk("A", "pass_td", "under", 1.5, 0.55, "q1", "QB"), mk("A", "anytime_td", "over", 0.5, 0.4, "r1", "R1"),
                         mk("B", "pass_td", "under", 1.5, 0.55, "q2", "QB"), mk("B", "anytime_td", "over", 0.5, 0.4, "r2", "R1")], true);
console.log(JSON.stringify(out));
"""


def test_parlays_page_joint_chance_never_exceeds_a_pair_inside_it(tmp_path):
    """site/parlays.html jointGroup, run in node: a quarterback's TD pass with two teammates'
    touchdowns is no likelier than the two touchdowns alone (it was: the nested pair was priced
    by the pairwise product), on the slip and in the search; and a four-leg group whose pair
    correlations cannot all hold is still priced instead of refused. The copy in docs/ matches."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    import pytest
    root = Path(__file__).resolve().parents[1]
    assert (root / "site" / "parlays.html").read_text() == (root / "docs" / "parlays.html").read_text()
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    js = tmp_path / "t.js"
    js.write_text(_PAGE_JS)
    out = json.loads(subprocess.run(["node", str(js), str(root / "site" / "parlays.html")], capture_output=True, text=True, check=True).stdout)
    assert out["nested"]
    assert out["slip3"] <= min(out["pairs"]) + 1e-9 and out["search3"] <= min(out["pairs"]) + 1e-9
    assert out["slip3"] > 0.5 * min(out["pairs"])                       # and not crushed either
    assert out["four"]["ok"] and 0 < out["four"]["p"] < 0.4 * 0.4 * 1.5


_RNG_JS = r"""
const fs = require("fs");
const h = fs.readFileSync(process.argv[2], "utf8"), m = h.match(/<script>([\s\S]*?)<\/script>/g);
const c = m[m.length - 1].replace(/^<script>|<\/script>$/g, "");
const b = c.slice(c.indexOf("function Phi("), c.indexOf("function legPrice("));
const J = new Function("CORR", "GAMES", b + ";return {jointGroup, normals, bothWin};")({nfl: {props: {}, game: {}}}, {});
const ind = ps => ps.map((w, i) => ({lg: "nfl", g: "X", m: "prop", s: "s" + i, d: "over", L: 0.5, w, h: 0, tm: "A", c: {p: "p" + i}}));
const out = {distinct: new Set(J.normals(20000, 8).map(r => r.join(","))).size, indep: []};
for (const ps of [[.5,.5,.5], [.5,.5,.5,.5], [.5,.5,.5,.5,.5], [.5,.5,.5,.5,.5,.5], [.3,.6,.8], [.7,.7,.7,.7], [.2,.5,.9,.6,.4], [.8,.8,.8]])
  out.indep.push({ps, p: J.jointGroup(ind(ps), true).p});
out.two = J.jointGroup(ind([.45, .6]), true).p; out.two_exact = J.bothWin(.45, .6, 0);
console.log(JSON.stringify(out));
"""


def test_parlays_page_simulation_is_unbiased_fix_h9(tmp_path):
    """Fix H9 (review F-05, Dec 14, 2026): the slip's same-game simulation uses a seeded mulberry32.
    The old generator multiplied past 2^53 and cycled (5,605 distinct rows of 20,000), pricing three
    independent 50% legs at 0.1187 instead of 0.125. Independent legs now land within 3 simulation SEs
    of the exact product for 3-6 legs, every row is distinct, and a 2-leg price (no simulation) is exact."""
    import json
    import math
    import shutil
    import subprocess
    from pathlib import Path

    import pytest
    root = Path(__file__).resolve().parents[1]
    assert (root / "site" / "parlays.html").read_text() == (root / "docs" / "parlays.html").read_text()
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    js = tmp_path / "rng.js"
    js.write_text(_RNG_JS)
    out = json.loads(subprocess.run(["node", str(js), str(root / "site" / "parlays.html")], capture_output=True, text=True, check=True).stdout)
    assert out["distinct"] == 20000
    for r in out["indep"]:
        ex = math.prod(r["ps"])
        assert abs(r["p"] - ex) <= 3 * math.sqrt(ex * (1 - ex) / 20000), r
    assert out["two"] == pytest.approx(out["two_exact"], abs=1e-9) and out["two"] == pytest.approx(0.27, abs=1e-6)


_PUSH_JS = r"""
const fs = require("fs");
const h = fs.readFileSync(process.argv[2], "utf8"), m = h.match(/<script>([\s\S]*?)<\/script>/g);
const c = m[m.length - 1].replace(/^<script>|<\/script>$/g, "");
const b = c.slice(c.indexOf("function Phi("), c.indexOf("function readForm("));
const J = new Function("CORR", "GAMES", "const UNIT = 10, BANKROLL_UNITS = 100, MAX_UNITS = 2, KELLY = 0.25; const EST_HOLD = {game: 0.05, prop: 0.10};" +
  "const dec = a => a == null ? null : (a > 0 ? 1 + a / 100 : 1 + 100 / -a);" + b + ";return {evaluate};")({nfl: {props: {}, game: {}}}, {});
const leg = (g, w, h) => ({lg: "nfl", g, m: "spread", L: -3, w, h, c: {k: "cover", tm: "A" + g}});
const pr = d => ({d, a: 0, book: "dk"});
const out = {};
const one = J.evaluate([leg("1", .4551, .0696)], [pr(1.98)], 0, true);
const oneB = J.evaluate([leg("1", .4551, .0696)], [pr(1.98)], 0.3, true);
const two = J.evaluate([leg("1", .4551, .0696), leg("2", .4652, .0696)], [pr(1.98), pr(1.909)], 0, true);
const none = J.evaluate([leg("1", .52, 0), leg("2", .5, 0)], [pr(1.909), pr(1.909)], 0.25, true);
out.one = one; out.oneB = oneB; out.two = two; out.none = none;
// the builder's typed price: value 0 exactly at Needs
out.typedAtNeed = oneB.PwinV * (1 + (oneB.need - 1) * 1.3 - oneB.fairV);
console.log(JSON.stringify(out));
"""


def test_fair_and_needs_count_a_push_as_the_stake_returned_fix_h10(tmp_path):
    """Fix H10 (review F-06, Dec 14, 2026): Fair and Needs are break-even prices with a push counted
    as the stake returned, not a win; the card's value (already push-aware) is unchanged."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    import pytest
    root = Path(__file__).resolve().parents[1]
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    js = tmp_path / "push.js"
    js.write_text(_PUSH_JS)
    o = json.loads(subprocess.run(["node", str(js), str(root / "site" / "parlays.html")], capture_output=True, text=True, check=True).stdout)
    w, h = 0.4551, 0.0696
    assert o["one"]["fair"] == pytest.approx((1 - h) / w) and o["one"]["need"] == pytest.approx((1 - h) / w)
    assert o["one"]["ev"] == pytest.approx(w * 1.98 + h - 1)                           # the card's value
    assert (o["one"]["D"] >= o["one"]["need"]) == (o["one"]["ev"] >= 0)                 # Needs agrees with the value
    assert o["oneB"]["need"] == pytest.approx(1 + ((1 - h) / w - 1) / 1.3)
    assert o["oneB"]["ev"] == pytest.approx(w * (1 + 0.98 * 1.3) + h - 1)
    assert o["typedAtNeed"] == pytest.approx(0, abs=1e-12)
    assert o["two"]["fair"] == pytest.approx((1 - h) / w * (1 - h) / 0.4652)          # different games: the product
    assert o["none"]["fair"] == pytest.approx(1 / (0.52 * 0.5)) and o["none"]["Pwin"] == pytest.approx(0.26)
    assert o["none"]["need"] == pytest.approx((1 / 0.26 - 1) / 1.25 + 1)               # no pushes: as before


def test_moved_line_anchor_reads_the_curve_at_the_posted_line_fix_h11():
    """Fix H11 (review F-11, Dec 15, 2026): the moved-line correction reads today's curve at the
    posted line itself, interpolated between grid points, not at the nearest grid point."""
    import pytest
    from nflmodel.parlays import curve_at
    s = [0.9, 0.7, 0.5, 0.3, 0.1]                 # P(stat >= k x step), k = 1..5
    assert curve_at(s, 0.4) == pytest.approx(1 - 0.4 * 0.1)          # a 1.5-yd line, step 5: not 1.0
    assert curve_at(s, 0.0) == 1.0 and curve_at(s, -1) == 1.0         # 1.0 only below the first point
    assert curve_at(s, 2.0) == pytest.approx(0.7)                      # on a grid point: that point
    assert curve_at(s, 6.4) == pytest.approx(0.0) and curve_at(s, 5.5) == pytest.approx(0.05)
    assert curve_at(s, 2.6) == pytest.approx(0.7 - 0.6 * 0.2)          # 31.5 yds at step 5 reads between 30 and 35


def _h12_rows(tmp_path, rows):
    import json
    p = tmp_path / "2026_w15.json"
    p.write_text(json.dumps({"props": rows}))
    return p


def _h12_row(**kw):
    r = {"g": "2026_15_CLE_X", "id": "p1", "n": "Shedeur Sanders", "t": "CLE", "pos": "QB", "s": "rush_yds", "alt": False,
         "L": 29.5, "po": 0.48, "pu": 0.52, "pp": 0.0, "bk": {}, "wn": "", "at": "2026-12-17T12:00:00Z",
         "ko": "2099-12-20T18:00:00Z"}
    r.update(kw)
    return r


def test_starter_conflict_rows_never_reach_the_legs_fix_h12(tmp_path):
    """Fix H12 (review F-17, Dec 15, 2026): a prop row whose why_not names a starter conflict
    (propmarket.starter_conflict) is left out of the Parlays legs, as the Props section hides it."""
    import datetime as dt
    now = dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc)
    rows = [_h12_row(id="a", n="Posted QB", wn="edge,starter", bk={"draftkings": [-110, -110]}),
            _h12_row(id="b", n="Board QB", wn="edge", bk={"draftkings": [-110, -110]}),
            _h12_row(id="c", n="Starter Two", wn="starters", bk={"draftkings": [-110, -110]})]   # a different word: kept
    legs = X.nfl_prop_legs(_h12_rows(tmp_path, rows), tmp_path / "none.json", {}, {}, now)
    names = {l["pl"] for l in legs}
    assert "Posted QB" not in names and {"Board QB", "Starter Two"} <= names


def test_rung_at_a_main_line_adds_its_book_price_fix_h12(tmp_path):
    """Fix H12: an alternate rung at the same line as a main line is not a second leg, but its
    books' prices join the main line's over leg; a book in both keeps the better price."""
    import datetime as dt
    now = dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc)
    rows = [_h12_row(bk={"fanduel": [-114, -114]}),                                     # main line at FanDuel only
            _h12_row(alt=True, pu=None, bk={"draftkings": [102, None], "fanduel": [-120, None]})]   # rung at 29.5
    legs = X.nfl_prop_legs(_h12_rows(tmp_path, rows), tmp_path / "none.json", {}, {}, now)
    over = [l for l in legs if l["d"] == "over" and l["L"] == 29.5]
    under = [l for l in legs if l["d"] == "under" and l["L"] == 29.5]
    assert len(over) == 1 and over[0]["bk"] == {"fd": -114, "dk": 102}           # DK added; FD keeps its better main price
    assert over[0]["t"] == [] and under[0]["bk"] == {"fd": -114}                    # still the main line's leg; the under unchanged
    # the main line's chance is untouched by the merge
    solo = X.nfl_prop_legs(_h12_rows(tmp_path, rows[:1]), tmp_path / "none.json", {}, {}, now)
    assert [l["w"] for l in legs] == [l["w"] for l in solo]


def test_merge_prices_keeps_the_better_price():
    bk = {"dk": -120, "fd": 100}
    X.merge_prices(bk, {"dk": -110, "fd": -105})
    assert bk == {"dk": -110, "fd": 100}


_STAKE_JS = r"""
const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8");
const cut = (a, b) => src.slice(src.indexOf(a), src.indexOf(b, src.indexOf(a)));
const consts = src.match(/^const [^\n]*KELLY[^\n]*$/m)[0];
const code = consts + "\n" + ["BANKROLL_UNITS", "MAX_UNITS", "UNIT"].filter(n => !consts.includes(n)).map(n => src.match(new RegExp("^const [^\\n]*\\b" + n + "\\b[^\\n]*$", "m"))[0]).filter((x, i, a) => a.indexOf(x) === i).join("\n") +
  "\n" + cut("function stakeUnits", "// ----") + "\nreturn { stakeUnits, stakeText };";
const { stakeUnits, stakeText } = new Function(code)();
const r = { ev: 0.3, P: 0.15, Pv: 0.15, Deff: 9 };
console.log(JSON.stringify({ none: stakeUnits(r, 0, 0), boost: stakeUnits(r, 0.3, 25), neg: stakeUnits({ ...r, ev: -0.1 }, 0.3, 25),
  tNone: stakeText(0, 0), tBoost: stakeText(1, 0.3), tZero: stakeText(0, 0.3) }));
"""


def test_no_stake_without_a_boost_f30(tmp_path):
    """Ryan's decision, Dec 30, 2026 (second review F30): the finder and the Builder suggest a stake
    only when a boost is entered."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    import pytest
    root = Path(__file__).resolve().parents[1]
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    js = tmp_path / "stake.js"
    js.write_text(_STAKE_JS)
    o = json.loads(subprocess.run(["node", str(js), str(root / "site" / "parlays.html")], capture_output=True, text=True, check=True).stdout)
    assert o["none"] == 0 and o["boost"] > 0 and o["neg"] == 0
    assert o["tNone"] == "none without a boost" and o["tBoost"].startswith("1 u ($") and o["tZero"] == "0 u"
