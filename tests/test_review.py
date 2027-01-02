"""Weekly Review: the chance ledger and the lean verdicts."""
from nflmodel import review as R
from nflmodel import reviewdraft as D

PTS = {"fumble": 3.0, "nonoff_td": 7.0, "fg_miss": 1.0}


def side(**k):
    base = dict(fumbles=0, fum_lost=0, nonoff_td=0, fg_miss_short=0, qb_exit=None, success=0.4, epa_play=0.0)
    base.update(k)
    return base


def test_chance_signs_favour_the_lucky_side():
    h = side(fumbles=2, fum_lost=0, nonoff_td=1)
    a = side(fumbles=1, fum_lost=1, fg_miss_short=1)
    c = R.chance(h, a, PTS)
    assert c["fumble_bounces"] == 3.0 * 1.5          # away lost 1 of 1, home 0 of 2: 1.5 bounces to home
    assert c["return_def_tds"] == 7.0
    assert c["short_fg_misses"] == 1.0
    assert c["total_pts_nonoff"] == 7
    assert c["total"] == 4.5 + 7.0 + 1.0


def game(margin, total, spread=-3.0, mtotal=45.0, model=(-6.0, 50.0), h=None, a=None):
    h, a = h or side(), a or side()
    g = {"home": "HOM", "away": "AWY", "market": {"spread": spread, "total": mtotal},
         "model": {"margin": model[0], "total": model[1]}, "margin": margin, "total": total,
         "box": {"HOM": h, "AWY": a}}
    g["chance"] = R.chance(h, a, PTS)
    g["neutral_margin"] = margin - g["chance"]["total"]
    g["leans"] = {}
    for k, mv, lv, act, hi in (("spread", model[0], spread, margin, "home"), ("total", model[1], mtotal, total, "over")):
        s = hi if mv > lv else ("away" if hi == "home" else "under")
        d = act - lv
        g["leans"][k] = {"side": s, "gap": mv - lv, "result": "W" if (d > 0) == (s == hi) else "L"}
    return g


def test_verdict_is_chance_only_when_luck_flips_it():
    # model likes the away side (−6 vs −3); away wins by 5 → W on merit
    assert D.verdicts(game(-5, 40))["spread"] == "W"
    # home won by 1 only thanks to a pick-six: without it away covers → chance
    g = game(1, 40, h=side(nonoff_td=1))
    assert g["leans"]["spread"]["result"] == "L"
    assert D.verdicts(g)["spread"] == "chance"
    # the over (model 50 vs 45) cashed at 48 only because of 7 defensive points → chance
    assert D.verdicts(game(-5, 48, a=side(nonoff_td=1)))["total"] == "chance"


def test_qb_exit_marks_both_leans_chance():
    a = side(qb_exit={"qb": "A.Starter", "share": 0.2, "qtr": 1, "time": "10:00", "why": "injured"})
    v = D.verdicts(game(-5, 40, a=a))
    assert v == {"spread": "chance", "total": "chance"}


def test_drive_kinds_and_short_reason():
    from nflmodel import reviewctx as C
    assert C._drive_kind("Touchdown") == "TD"
    assert C._drive_kind("Missed field goal") == "Missed FG"
    assert C._drive_kind("Turnover on downs") == "Downs"
    assert C._drive_kind("INT") == "Turnover"
    m = {"name": "A Back", "pos": "RB", "team": "AWY", "stat": "rush_yds", "proj": 65.0, "act": 15.0,
         "volume": {"kind": "carries", "proj": 13.0, "act": 7.0}, "script": {"trailing9": 0.95, "leading9": 0.0},
         "prev": {"week": 9, "val": 143}, "season_avg": 88.0, "season_low": 15.0}
    s = D.why_short(m)
    assert "Usage fell: 7 carries against 13 projected" in s
    assert "trailed by 9+" in s and "season low" in s


def test_players_scorecard_leaves_out_early_exits():
    from nflmodel import reviewplayers as P
    row = lambda st, pj, a, c=True, s="rec_yds", p="WR": {"n": f"{st}{pj}", "t": "AWY", "p": p, "s": s, "pj": pj, "a": a, "st": st, "c": c}
    rows = [row("played", 50, 60), row("played", 50, 50), row("played", 50, 10), row("played", 6, 0, c=False),
            row("left", 80, 5), row("dnp", 40, 0), row("nostat", 30, 0)]
    c = P.scorecard(rows)
    assert (c["all"]["n"], c["all"]["met"], c["all"]["short"]) == (3, 2, 1)      # met = at or above
    assert c["left"]["players"] == 1 and c["left"]["short"] == 1
    assert c["dnp"]["players"] == 2


def test_players_page_minimums():
    from nflmodel.reviewplayers import on_page
    assert not on_page("WR", "rec_yds", 20) and on_page("WR", "rec_yds", 20.1)
    assert not on_page("TE", "rec_yds", 15) and on_page("TE", "rec_yds", 15.1)
    assert not on_page("RB", "rush_yds", 15) and on_page("RB", "rush_yds", 15.1)
    assert not on_page("RB", "rec_yds", 9.9) and on_page("RB", "rec_yds", 10)
    assert on_page("QB", "rush_yds", 4)


def test_players_typical_share():
    from nflmodel import reviewplayers as P
    r = lambda a, md: {"n": "x", "t": "T", "p": "WR", "s": "rec_yds", "pj": 50, "a": a, "st": "played", "c": True, "md": md}
    c = P.scorecard([r(45, 44), r(40, 44), r(60, 44), {**r(10, None)}])
    assert (c["all"]["typ_n"], c["all"]["typ_met"]) == (3, 2) and c["all"]["met"] == 1


def test_best_matchups_marks_only_listed_players_on_their_stat():
    from nflmodel import reviewplayers as P
    row = lambda n, t, p, s, pj, a: {"n": n, "t": t, "p": p, "s": s, "pj": pj, "a": a, "st": "played", "c": True}
    rows = [row("A Back", "AAA", "RB", "rush_yds", 60, 70), row("A Back", "AAA", "RB", "rec_yds", 15, 5),
            row("A Passer", "AAA", "QB", "pass_yds", 250, 200), row("B Wideout", "BBB", "WR", "rec_yds", 70, 80)]
    ids = {0: "1", 1: "1", 2: "2", 3: "3"}
    wk = {"picks": {"AAA": {"rk": 1, "name": "A Back", "pos": "RB", "log": "AAA|1", "kind": "scrim", "res": "beat"},
                    "BBB": {"rk": 2, "name": "B Wideout", "pos": "WR", "log": "BBB|3", "kind": "rec", "res": "miss"}}}
    b = P.best_matchups(rows, wk, ids)
    assert [r.get("bm") for r in rows] == [1, 1, None, 2]
    assert (b["card"]["all"]["n"], b["card"]["all"]["met"]) == (3, 2)
    assert b["card"]["beat_avg"] == {"n": 2, "beat": 1} and all(x["found"] for x in b["picks"])
    assert P.best_matchups(rows, None, ids) is None


def test_best_matchups_college_week_20_is_by_game_and_leaves_bowls_out_l22():
    """Outstanding tracker L22 (outside review F17, F18): week 20 keeps a pick per team and game."""
    import json
    from pathlib import Path
    from nflmodel import bowls, reviewplayers as P
    row = lambda n, t, g, a: {"n": n, "t": t, "p": "WR", "g": g, "s": "rec_yds", "pj": 50, "a": a, "st": "played", "c": True}
    rows = [row("A Wideout", "AAA", "one", 60), row("A Wideout", "AAA", "two", 10), row("B Wideout", "BBB", "one", 80)]
    ids, gids = {0: "1", 1: "1", 2: "2"}, {0: "9001", 1: "9002", 2: "9001"}
    pick = lambda rk, log, res, **k: {"rk": rk, "name": log, "pos": "WR", "log": log, "kind": "rec", "res": res, **k}
    wk = {"picks": {"AAA|9001": pick(1, "AAA|1", "beat"), "AAA|9002": pick(4, "AAA|1", "miss"),       # one team, two Playoff games
                    "BBB|9001": pick(2, "BBB|2", "beat", bowl=1),                                     # a bowl
                    "CCC|9003": pick(3, "CCC|3", None)}}                                              # a game not in the review yet
    b = P.best_matchups(rows, wk, ids, gids)
    assert [(x["t"], x["rk"], x["found"]) for x in b["picks"]] == [("AAA", 1, True), ("AAA", 4, True)]
    assert [r.get("bm") for r in rows] == [1, 4, None]
    assert b["card"]["beat_avg"] == {"n": 2, "beat": 1} and b["card"]["all"]["n"] == 2
    # the published week 20: no bowl team, every player found
    d = json.loads((Path(__file__).resolve().parents[1] / "review/data/cfb/2026_w20.players.json").read_text())
    assert d["best"]["picks"] and all(x["found"] and "|" not in x["t"] for x in d["best"]["picks"])
    real = next(iter(bowls.bowl_ids()))
    assert P.best_matchups([row("A Wideout", "AAA", "one", 60)], {"picks": {f"AAA|{real}": pick(1, "AAA|1", "beat")}}, {0: "1"}, {0: real}) is None


def test_best_matchups_ladder_rungs():
    from nflmodel import reviewplayers as P
    row = lambda n, t, p, s, pj, a, st="played": {"n": n, "t": t, "p": p, "s": s, "pj": pj, "a": a, "st": st, "c": True}
    rows = [row("A Back", "AAA", "RB", "rush_yds", 60, 55), row("B Wideout", "BBB", "WR", "rec_yds", 70, 10),
            row("C End", "CCC", "TE", "rec_yds", 40, 50), row("D Left", "DDD", "WR", "rec_yds", 50, 5, "left")]
    ids = {0: "1", 1: "2", 2: "3", 3: "4"}
    lad4 = lambda a: [[a, -110], [a - 10, -160], [a - 20, -250], [a - 30, -400]]
    wk = {"picks": {
        "AAA": {"rk": 1, "name": "A Back", "log": "AAA|1", "kind": "scrim", "res": "miss", "ly": 55,
                "lad": {"dk": lad4(59.5), "fd": [[50.5, -114], [40.5, -150], [30.5, -250], [20.5, -400]]}},
        "BBB": {"rk": 2, "name": "B Wideout", "log": "BBB|2", "kind": "rec", "res": "miss", "ly": 10, "lad": {"fd": lad4(49.5)}},
        "CCC": {"rk": 3, "name": "C End", "log": "CCC|3", "kind": "rec", "res": "beat", "ly": 50, "lad": {"fd": [[39.5, -114]]}},
        "DDD": {"rk": 4, "name": "D Left", "log": "DDD|4", "kind": "rec", "res": "miss", "ly": 5, "lad": {"dk": lad4(45.5)}},
        "EEE": {"rk": 5, "name": "No Ladder", "log": "EEE|5", "kind": "rec", "res": "beat", "ly": 80}}}
    b = P.best_matchups(rows, wk, ids)
    L = {x["t"]: x.get("lad") for x in b["picks"]}
    assert L["AAA"]["book"] == "dk" and L["AAA"]["stat"] == "rush_yds" and L["AAA"]["deep"] == 1
    assert L["AAA"]["deep_by"] == {"dk": 1, "fd": 0}
    assert L["BBB"]["book"] == "fd" and L["BBB"]["deep"] is None
    assert L["DDD"]["st"] == "left" and L["EEE"] is None
    r = b["card"]["rungs"]
    assert r["ou"] == {"n": 3, "hit": 1} and r["n"] == 2 and r["hit"] == [0, 1, 1, 1]
    assert r["no_alts"] == 1 and r["left"] == 1


def test_college_no_stat_players_sorted_by_snaps():
    from nflmodel import reviewplayers as P
    snaps = {P._pkey("Joe Smith Jr."): (40.0, 45.0), P._pkey("Al Low"): (8.0, 40.0), P._pkey("New Guy"): (30.0, None)}
    assert P.on_field(snaps, "Joe Smith") == "zero"        # his usual snaps, nothing recorded: a real zero
    assert P.on_field(snaps, "Al Low") == "limited"        # under half his usual
    assert P.on_field(snaps, "New Guy") == "zero"          # no earlier weeks to compare
    assert P.on_field(snaps, "Not Listed") == "sat"
    assert P.on_field(None, "Joe Smith") is None           # no private data: unknown, as before
    assert P.PUBLISH_PLAYER is False                       # licensed data: totals only


def test_review_lists_every_bet_the_board_staked_b5():
    """Review item B5 (Dec 18, 2026): a game's staked bets are the ones the board showed a stake for
    (archive.shown_stake: model, book or bucket), checked from NFL week 8 and college week 9 on."""
    import json
    from pathlib import Path
    from nflmodel import archive as AR
    root = Path(__file__).resolve().parents[1]
    checked = 0
    for lg, arch, first in (("nfl", "docs/archive", 8), ("cfb", "docs/cfb/archive", 9)):
        for f in sorted((root / "review/data" / lg).glob("2026_w??.json")):
            wk = int(f.stem[-2:])
            a = root / arch / f.name
            if wk < first or not a.exists():
                continue
            R, A = json.loads(f.read_text()), json.loads(a.read_text())
            for g in R["games"]:
                ag = A["games"].get(g["id"])
                if ag is None:
                    continue
                want = [b["pick"] for b in ag.get("bets", []) if AR.shown_stake(b) > 0]
                assert [b["pick"] for b in g["bets"]] == want, (f.name, g["id"])
                checked += 1
            assert R["summary"]["bets"] == [sum(b["result"] == r for g in R["games"] for b in g["bets"]) for r in ("W", "L", "P")]
    if checked == 0:
        import pytest
        pytest.skip("archives not in this checkout")
