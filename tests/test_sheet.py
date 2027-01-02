"""The bet sheet (nflmodel/sheet.py), alternate lines and teasers (alts.py), the ledger
(ledger.py) and the haircut fail-safe (pipeline.haircut_factor)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nflmodel import alts as ALT, bets as B, bowls, ledger as LG, sheet as SH
from nflmodel import config as C
from nflmodel.pipeline import haircut_factor

ROOT = Path(__file__).resolve().parent.parent


def _game(**over):
    g = {"id": "2026_08_BAL_BUF", "week": 8, "away": "BAL", "home": "BUF", "anchor": "pinnacle", "roof": "outdoors",
         "market": {"spread": 3.5, "total": 54.0}, "model": {"margin": 9.6, "total": 49.1},
         "open": {"seen": "2026-10-20", "spread": 2.5, "total": 53.5, "moves": 3}, "opening_spread": 3.5,
         "sharp_open": {"seen": "2026-10-30 02:41", "spread": 3.5, "total": 54.0},
         "wind": {"mph": 14.0, "under_angle": True},
         "detail": {"breakdown": {"margin": [{"key": "ratings", "label": "Team ratings", "value": 3.8}, {"key": "home_qb", "label": "BUF quarterback", "value": 0.1},
                                             {"key": "away_qb", "label": "BAL quarterback", "value": 2.2}, {"key": "hfa", "label": "Home field", "value": 2.1}],
                                  "total": [{"key": "base", "label": "League baseline", "value": 47.4}, {"key": "wind", "label": "Wind", "value": -2.2}]}},
         "bets": [{"market": "Spread", "side": "home", "pick": "BUF -3.5", "odds": 108, "ev": 0.095, "best": "fanduel", "best_ev": 0.08, "beats_sharp": None, "stake": 0.0,
                   "books": [{"book": "fanduel", "line": -3.0, "odds": -112, "odds_net": -112, "ev": 0.08, "stake": 0.0}]},
                  {"market": "Spread", "side": "away", "pick": "BAL +3.5", "odds": -122, "ev": -0.14, "stake": 0.0},
                  {"market": "Moneyline", "side": "home", "pick": "BUF ML", "odds": -175, "ev": 0.065, "stake": 0.01, "best": "betmgm", "best_ev": 0.07, "beats_sharp": None,
                   "books": [{"book": "betmgm", "line": None, "odds": -165, "odds_net": -165, "ev": 0.07, "stake": 0.012}]},
                  {"market": "Moneyline", "side": "away", "pick": "BAL ML", "odds": 153, "ev": -0.18, "stake": 0.0, "beats_sharp": "kalshi", "sharp_ev": 0.02,
                   "best": "kalshi", "best_ev": -0.1, "books": [{"book": "kalshi", "line": None, "odds": 156, "odds_net": 150, "ev": -0.1, "ev_line": 0.02, "stake": 0.0}]},
                  {"market": "Total", "side": "over", "pick": "Over 54", "odds": -112, "ev": -0.04, "stake": 0.0},
                  {"market": "Total", "side": "under", "pick": "Under 54", "odds": -104, "ev": -0.02, "stake": 0.0}]}
    g.update(over)
    return g


def test_sheet_tiers_and_opener_source():
    g = _game()
    SH.annotate(g, "nfl")
    by = {b["pick"]: b for b in g["bets"]}
    # the data's opener (nfelo) is the one the bucket was backtested on, so it comes first
    assert by["BUF -3.5"]["opener_src"] == "data" and by["BUF -3.5"]["opener_gap"] == pytest.approx(6.1)
    assert by["BUF -3.5"]["gap"] == pytest.approx(6.1) and by["BUF -3.5"]["move"] == pytest.approx(0.0)
    assert by["BUF -3.5"]["tier"] == "opener" and by["BAL +3.5"]["tier"] is None
    assert by["BUF ML"]["tier"] is None                       # a +EV moneyline is not a bet unless the price beats the sharp line
    assert by["BAL ML"]["tier"] == "price"
    g5 = _game(); g5["bets"][3]["sharp_ev"] = 0.004; SH.annotate(g5, "nfl")
    assert {b["pick"]: b for b in g5["bets"]}["BAL ML"]["tier"] is None    # under 1% over the sharp line is not a bet
    assert by["Under 54"]["tier"] == "wind" and by["Over 54"]["tier"] is None
    assert [w["label"] for w in by["BUF -3.5"]["why"][:2]] == ["Team ratings", "BAL quarterback"] and by["BUF -3.5"]["why"][1]["news"]
    assert all(w["label"] != "League baseline" for w in by["Under 54"]["why"])
    # college: no wind bucket, and spreads are never the opener bucket (they lost on the holdout seasons)
    g2 = _game(); SH.annotate(g2, "cfb")
    by2 = {b["pick"]: b for b in g2["bets"]}
    assert by2["Under 54"]["tier"] is None and by2["BUF -3.5"]["tier"] == "model"
    # without the data's opener: the sharp opener when the log caught the open, else the board's first line
    g4 = _game(opening_spread=None, sharp_open={"seen": "2026-10-19 23:00", "spread": 2.0, "total": 53.0}); SH.annotate(g4, "nfl")
    assert {b["pick"]: b for b in g4["bets"]}["BUF -3.5"]["opener_src"] == "sharp"
    g6 = _game(opening_spread=None); SH.annotate(g6, "nfl")
    assert {b["pick"]: b for b in g6["bets"]}["BUF -3.5"]["opener_src"] == "board"


def test_opener_tier_judged_at_the_current_line():
    # opened 3.5, model 6.0: 2.5 off. At 4.5 (a point toward, 1.5 left) the market has taken it: model tier, missed
    g = _game(model={"margin": 6.0, "total": 49.1}, market={"spread": 4.5, "total": 54.0}); SH.annotate(g, "nfl")
    b = {x["pick"]: x for x in g["bets"]}["BUF -3.5"]
    assert b["move"] == pytest.approx(1.0) and b["tier"] == "model" and b["missed"]
    # half a point toward still counts as the opener
    g = _game(model={"margin": 6.0, "total": 49.1}, market={"spread": 4.0, "total": 54.0}); SH.annotate(g, "nfl")
    b = {x["pick"]: x for x in g["bets"]}["BUF -3.5"]
    assert b["tier"] == "opener" and not b["missed"]
    # a big gap that is still 2+ at the current line stays in the bucket after a move
    g = _game(model={"margin": 9.0, "total": 49.1}, market={"spread": 5.0, "total": 54.0}); SH.annotate(g, "nfl")
    assert {x["pick"]: x for x in g["bets"]}["BUF -3.5"]["tier"] == "opener"


def test_wind_under_drops_once_the_total_has_moved():
    g = _game(market={"spread": 3.5, "total": 52.0}, sharp_open={"seen": "2026-10-19 23:00", "spread": 3.5, "total": 54.0}); SH.annotate(g, "nfl")
    b = {x["pick"]: x for x in g["bets"]}["Under 54"]
    assert b["move"] == pytest.approx(2.0) and b["tier"] != "wind" and b["missed"]


def test_bucket_stakes_size_opener_and_wind_only():
    g = _game(); SH.annotate(g, "nfl")
    openers = {"rows": [{"threshold": 2, "win_pct": 0.545, "roi": 0.04, "holdout": {"n": 615, "win_pct": 0.546, "roi": 0.041}}]}
    wind = {"eras": [{"label": "2014-2018", "win_pct": 0.571}, {"label": "2019-", "win_pct": 0.592}]}
    n = SH.bucket_stakes([g], openers, wind, 0.25, 0.03)
    by = {b["pick"]: b for b in g["bets"]}
    assert by["BUF -3.5"]["bucket_book"] == "fanduel"
    assert n == 2 and by["BUF -3.5"]["bucket_stake"] > 0 and by["Under 54"]["bucket_stake"] > 0
    assert by["BUF ML"]["bucket_stake"] == 0 and by["BAL ML"]["bucket_stake"] == 0
    assert by["Under 54"]["bucket_stake"] > by["BUF -3.5"]["bucket_stake"]      # the stronger bucket, similar prices
    assert by["BUF -3.5"]["bucket_stake"] <= 0.03
    # a bucket that lost on the holdout seasons sizes nothing
    assert SH.bucket_stakes([_game_annotated()], {"rows": [{"threshold": 2, "win_pct": 0.55, "roi": 0.03, "holdout": {"n": 50, "win_pct": 0.5, "roi": -0.02}}]}, None, 0.25, 0.03) == 0


def _game_annotated():
    g = _game(); SH.annotate(g, "nfl"); return g


def test_haircut_fails_closed(monkeypatch):
    monkeypatch.setattr(C, "EDGE_HAIRCUT", True)
    assert haircut_factor(None, verbose=False) == 0.0
    assert haircut_factor({"factor": None}, verbose=False) == 0.0
    assert haircut_factor({"factor": 0.52}, verbose=False) == 0.52
    monkeypatch.setattr(C, "EDGE_HAIRCUT", False)
    assert haircut_factor(None, verbose=False) == 1.0


def _dist():
    return {"margin": np.ones(len(B.D.MARGINS)), "total": np.ones(len(B.D.TOTALS)), "sd_margin": 13.0, "sd_total": 13.5, "sd_win": 12.0, "n": 1}


def test_alts_and_teasers():
    df = pd.DataFrame({"game_id": ["g"], "season": [2026], "week": [8], "home_team": ["BUF"], "away_team": ["BAL"],
                       "spread_line": [3.5], "total_line": [54.0], "home_spread_odds": [-110.0], "away_spread_odds": [-110.0],
                       "over_odds": [-110.0], "under_odds": [-110.0], "home_moneyline": [-175.0], "away_moneyline": [150.0],
                       "proj_margin": [5.2], "proj_total": [53.0], "model_margin": [9.6], "model_total": [49.0]})
    out = ALT.price(df, _dist())["g"]
    sp = out["alts"]["spread"]
    assert sp[0]["line"] == -3.5 and sp[-1]["line"] == 10.5 and len(sp) == 29
    homes = [x["home"] for x in sp]
    assert all(a >= b - 1e-9 for a, b in zip(homes, homes[1:]))        # home covers less often as it lays more
    at = next(x for x in sp if x["line"] == 3.5)
    assert abs(at["home"] - 0.5) < 0.01 and at["home_proj"] > at["home"]  # anchored at the market; the projection likes the home side
    t6 = out["teasers"]["6"]
    assert t6["home"] > at["home"] and t6["away"] > at["away"] and out["teasers"]["7"]["home"] > t6["home"]
    assert t6["over"] > 0.5 and t6["under"] > 0.5
    assert ALT.wong(8.0, "home") and ALT.wong(2.0, "away") and not ALT.wong(3.5, "home") and not ALT.wong(8.0, "away")


def test_ledger_records_once_and_grades(tmp_path):
    g = _game_annotated()
    kick = {"2026_08_BAL_BUF": pd.Timestamp("2026-11-01T18:00Z")}
    path, res = tmp_path / "ledger.csv", tmp_path / "ledger_results.csv"
    now = pd.Timestamp("2026-10-30T09:00Z").to_pydatetime()
    assert LG.record([g], 2026, kick, path, now=now) == 3                  # the opener bet, the price bet and the wind under
    assert LG.record([g], 2026, kick, path, now=now) == 0                  # never twice
    led = pd.read_csv(path)
    row = led[led.pick == "BUF -3.5"].iloc[0]
    assert row.book == "fanduel" and row.line == -3.0 and row.odds == -112 and row.tier == "opener"
    assert led[led.pick == "BAL ML"].iloc[0].book == "kalshi"
    assert LG.record([g], 2026, kick, path, now=pd.Timestamp("2026-11-01T19:00Z").to_pydatetime()) == 0   # kicked off
    # grade: BUF wins 27-20 (covers -3 at FanDuel); BAL ML loses
    scores = {"2026_08_BAL_BUF": (27.0, 20.0)}
    close = {"2026_08_BAL_BUF": {"spread_line": 4.0, "home_spread_odds": -110.0, "away_spread_odds": -110.0, "total_line": 54.0,
                                 "over_odds": -110.0, "under_odds": -110.0, "home_moneyline": -190.0, "away_moneyline": 160.0}}
    n = LG.grade(path, res, scores, close, lambda df: B.curves(df, _dist(), "line"))
    assert n == 3 and LG.grade(path, res, scores, close, None) == 0
    r = pd.read_csv(res).set_index("row_id")
    assert r.loc["2026_08_BAL_BUF|Spread|home", "result"] == "W" and r.loc["2026_08_BAL_BUF|Spread|home", "units"] == pytest.approx(100 / 112, abs=1e-3)
    assert r.loc["2026_08_BAL_BUF|Spread|home", "clv"] > 0                 # -3 taken, closed at 4: beat the close
    assert r.loc["2026_08_BAL_BUF|Moneyline|away", "result"] == "L"
    s = LG.summary(path, res)
    assert r.loc["2026_08_BAL_BUF|Total|under", "result"] == "W"           # 47 points, under 54
    assert s["all"]["graded"] == 3 and s["all"]["w"] == 2 and s["by_tier"]["opener"]["w"] == 1 and s["by_tier"]["price"]["l"] == 1
    assert s["rows"][0]["pick"] in ("BUF -3.5", "BAL ML", "Under 54") and s["since"] == "2026-10-30"
    assert LG.settle("Spread", "away", 3.0, 3.0, 50.0) == ("P", 0.0)
    assert LG.settle("Total", "under", 44.5, 3.0, 44.0) == ("W", 1.0)


def test_ledger_discovery_logs_pinnacles_move(tmp_path):
    """fill_discovery: one append-only entry per graded game-line row; Pinnacle moving toward the
    bet between flag time and kickoff is positive, no flag-time quote is logged as "none", and the
    summary carries the averages."""
    g = _game_annotated()
    kick = {"2026_08_BAL_BUF": pd.Timestamp("2026-11-01T18:00Z")}
    path, res = tmp_path / "ledger.csv", tmp_path / "ledger_results.csv"
    LG.record([g], 2026, kick, path, now=pd.Timestamp("2026-10-30T09:00Z").to_pydatetime())
    q = lambda sp: {"spread_line": sp, "home_spread_odds": -110.0, "away_spread_odds": -110.0, "total_line": 54.0,
                    "over_odds": -110.0, "under_odds": -110.0, "home_moneyline": -190.0, "away_moneyline": 160.0}
    curve = lambda df: B.curves(df, _dist(), "line")
    LG.grade(path, res, {"2026_08_BAL_BUF": (27.0, 20.0)}, {"2026_08_BAL_BUF": q(4.0)}, curve)
    need = LG.discovery_needed(path, res)
    assert "2026_08_BAL_BUF|Spread|home" in need and need["2026_08_BAL_BUF|Spread|home"][0] == "2026_08_BAL_BUF"
    flag = {"2026_08_BAL_BUF|Spread|home": q(2.5)}                         # Pinnacle BUF -2.5 at flag time, -4 at the close
    assert LG.fill_discovery(path, res, flag, {"2026_08_BAL_BUF": q(4.0)}, curve) == len(need)
    assert LG.fill_discovery(path, res, flag, {"2026_08_BAL_BUF": q(4.0)}, curve) == 0   # never twice
    d = pd.read_csv(LG.discovery_path(path)).set_index("row_id")
    assert d.loc["2026_08_BAL_BUF|Spread|home", "ref"] == "pinnacle" and d.loc["2026_08_BAL_BUF|Spread|home", "disc"] > 0
    assert (d.drop(index="2026_08_BAL_BUF|Spread|home")["ref"] == "none").all()
    s = LG.summary(path, res)
    assert s["all"]["disc_n"] == 1 and s["all"]["disc_toward"] == 1 and s["by_tier"]["opener"]["disc"] > 0


def test_pin_moves_marks_open_sheet_bets(tmp_path):
    """pin_moves: a sheet bet in the ledger gets Pinnacle's move since it was flagged (toward the
    bet is positive, in EV and in points); one with no Pinnacle quote at flag time gets nothing."""
    g = _game_annotated()
    kick = {"2026_08_BAL_BUF": pd.Timestamp("2026-11-01T18:00Z")}
    path = tmp_path / "ledger.csv"
    LG.record([g], 2026, kick, path, now=pd.Timestamp("2026-10-30T09:00Z").to_pydatetime())
    when = LG.open_rows(path, now=pd.Timestamp("2026-10-31T09:00Z").to_pydatetime())
    assert "2026_08_BAL_BUF|Spread|home" in when
    assert LG.open_rows(path, now=pd.Timestamp("2026-11-01T19:00Z").to_pydatetime()) == {}      # kicked off
    q = lambda sp: {"spread_line": sp, "home_spread_odds": -110.0, "away_spread_odds": -110.0, "total_line": 54.0,
                    "over_odds": -110.0, "under_odds": -110.0, "home_moneyline": -190.0, "away_moneyline": 160.0}
    rid = "2026_08_BAL_BUF|Spread|home"
    n = LG.pin_moves([g], path, {rid: q(2.5)}, {rid: q(3.5)}, lambda df: B.curves(df, _dist(), "line"))
    assert n == 1
    b = next(b for b in LG.sheet_bets(g) if b["market"] == "Spread" and b["side"] == "home")
    assert b["pin_move"]["ev"] > 0 and b["pin_move"]["pts"] == 1.0 and b["pin_move"]["since"] == "2026-10-30 09:00"
    assert all("pin_move" not in x for x in LG.sheet_bets(g) if x is not b)


def test_ledger_files_are_consistent():
    """The committed ledgers (both boards): one row per bet, results only for ledger rows."""
    for led, res in ((C.DATA / "ledger.csv", C.DATA / "ledger_results.csv"), (ROOT / "data" / "cfb" / "ledger.csv", ROOT / "data" / "cfb" / "ledger_results.csv")):
        if not led.exists():
            continue
        x = LG._read(led, LG.COLS)
        # price_other: a price edge only at a book Ryan doesn't bet, logged at no stake (H-D1a, Dec 13, 2026)
        assert x["row_id"].is_unique and set(x["tier"].dropna()) <= set(SH.TIERS) | {"", LG.PRICE_OTHER}
        if res.exists():
            r = LG._read(res, LG.RES_COLS)
            assert r["row_id"].is_unique and set(r["row_id"]) <= set(x["row_id"])
        dp = LG.discovery_path(led)
        if dp.exists():
            d = LG._read(dp, LG.DISC_COLS)
            assert d["row_id"].is_unique and set(d["row_id"]) <= set(x["row_id"]) and set(d["ref"]) <= {"pinnacle", "none"}


def test_board_data_carries_the_sheet():
    """Every bet in both boards' data.json has a tier field, and the games carry alts and teasers."""
    for f in (C.DOCS / "data.json", ROOT / "docs" / "cfb" / "data.json"):
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        games = d["slate"]["games"]
        if not games or "ledger" not in d:          # a build from before the sheet
            continue
        assert all("tier" in b and "why" in b for g in games for b in g["bets"])
        assert all(b["tier"] in (None, "price") for g in games for b in g["bets"] if b["market"] == "Moneyline")
        assert all("kickoff" in g and ("alts" in g) == ("teasers" in g) for g in games)
        assert "inputs" in d["meta"] and d["meta"]["inputs"].get("generated")
        if d["meta"].get("haircut_on") and not (d["meta"].get("haircut") or {}).get("factor"):
            assert d["meta"]["haircut_factor"] == 0.0                     # fails closed


def test_nfl_haircut_is_capped_like_college():
    """nflmodel/config.HAIRCUT_CAP (Ryan, Dec 9, 2026): the measured share never sizes a stake above the cap."""
    from cfbmodel import config as CC
    assert C.HAIRCUT_CAP == 0.0 == CC.HAIRCUT_CAP
    src = (ROOT / "nflmodel" / "pipeline.py").read_text()
    assert "h_factor = float(C.HAIRCUT_CAP)" in src and '"haircut_note"' in src
    d = json.loads((C.DOCS / "data.json").read_text()) if (C.DOCS / "data.json").exists() else None
    if d and "haircut_note" in d["meta"]:                              # a board built since the cap
        assert d["meta"]["haircut_factor"] <= C.HAIRCUT_CAP


def test_best_bets_card_is_wired():
    """Both templates carry the best-bets view, its print page style and the buttons; the PDF
    script parses and names both boards."""
    import ast
    for t in (ROOT / "site" / "template.html", ROOT / "site" / "cfb-template.html"):
        html = t.read_text()
        assert 'id="view-bestbets"' in html and 'id="bb-page"' in html and 'id="bb-doc"' in html
        assert 'href="best-bets.pdf"' in html and 'href="#bestbets"' in html
        assert 'h === "bestbets"' in html and "renderBestBets()" in html
        # the model's opinions that are not bets: their own document, button and PDF
        assert 'id="view-leans"' in html and 'href="model-leans.pdf"' in html and 'href="#leans"' in html and "renderLeans()" in html
    assert 'id="view-bestbets"' in (ROOT / "site" / "cfb-template.html").read_text()
    src = (ROOT / "scripts" / "build_pdf.py").read_text()
    ast.parse(src)
    assert '"nfl"' in src and '"cfb"' in src and "best-bets.pdf" in src and "model-leans.pdf" in src
    landing = (ROOT / "index.html").read_text()
    assert 'href="docs/best-bets.pdf"' in landing and 'href="docs/cfb/best-bets.pdf"' in landing
    assert 'href="docs/model-leans.pdf"' in landing and 'href="docs/cfb/model-leans.pdf"' in landing


def test_bucket_stake_picks_the_book_on_price_and_uses_the_close_rate_after_a_move():
    openers = {"rows": [{"threshold": 2, "win_pct": 0.545, "roi": 0.04, "holdout": {"n": 615, "win_pct": 0.546, "roi": 0.041, "close_win_pct": 0.518}}]}
    g = _game(); SH.annotate(g, "nfl")
    b = g["bets"][0]
    # Kalshi at plus money on a worse number (2.7% under Pinnacle) vs FanDuel at -112 (2% under): FanDuel, on price
    b["books"] = [{"book": "kalshi", "line": -3.5, "odds": 113, "odds_net": 105.4, "ev": 0.02, "ev_line": -0.027, "stake": 0.0},
                  {"book": "fanduel", "line": -3.0, "odds": -112, "odds_net": -112, "ev": 0.08, "ev_line": -0.02, "stake": 0.0}]
    SH.bucket_stakes([g], openers, None, 0.25, 0.03)
    assert b["bucket_book"] == "fanduel" and 0 < b["bucket_stake"] < 0.02
    # once the line has moved toward the side (within the half point that keeps it in the bucket), the close rate sizes nothing
    g = _game(market={"spread": 4.0, "total": 54.0}); SH.annotate(g, "nfl")
    SH.bucket_stakes([g], openers, None, 0.25, 0.03)
    assert g["bets"][0]["tier"] == "opener" and g["bets"][0]["bucket_stake"] == 0


def test_line_moves_status_teaser_and_bucket():
    openers = {"rows": [{"threshold": 2, "win_pct": 0.545, "roi": 0.04, "holdout": {"n": 615, "win_pct": 0.546, "roi": 0.041}}]}
    alts = {"spread": [{"line": float(x) / 2, "home": 0.5 + x / 100, "away": 0.5 - x / 100} for x in range(-30, 31)], "total": []}
    g = _game(alts=alts)
    rows = SH.line_moves([g], "nfl", openers)
    r = next(x for x in rows if x["market"] == "Spread")
    assert r["side"] == "home" and r["pick"] == "BUF -3.5" and r["status"] == "Live" and r["bucket"]["threshold"] == 2
    assert r["tease"]["line"] == pytest.approx(2.5) and not r["tease"]["wong"]
    # a fresher sharp line overrides the board's: BUF -9 has reached the model (9.6 vs 9.0 leaves 0.6, a 5.5 move)
    r = next(x for x in SH.line_moves([g], "nfl", openers, {g["id"]: {"spread": 9.0}}) if x["market"] == "Spread")
    assert r["fresh"] and r["status"] == "Partly gone" and r["closed"] == pytest.approx(0.9, abs=0.01)
    r = next(x for x in SH.line_moves([g], "nfl", openers, {g["id"]: {"spread": 10.0}}) if x["market"] == "Spread")
    assert r["status"] == "Missed"
    assert SH.move_status(3.0, 1.0, 2.0) == "Live" and SH.move_status(1.5, 0.5, 2.0) == "Live" and SH.move_status(1.5, 1.0, 2.0) == "Partly gone"
    # college spreads under 5 off the opener have no backtested edge
    cfb_op = {"rows": [{"threshold": 3, "win_pct": 0.519, "roi": -0.009, "holdout": {"n": 1639, "win_pct": 0.519, "roi": -0.009}},
                       {"threshold": 5, "win_pct": 0.543, "roi": 0.036, "holdout": {"n": 735, "win_pct": 0.543, "roi": 0.036}}]}
    assert SH.bucket_record(cfb_op, "Spread", 4.0) is None and SH.bucket_record(cfb_op, "Spread", 6.1)["threshold"] == 5


def test_cap_week_scales_a_week_together():
    g1, g2 = _game(), _game(id="2026_08_X_Y")
    for g in (g1, g2):
        SH.annotate(g, "nfl")
    openers = {"rows": [{"threshold": 2, "win_pct": 0.545, "roi": 0.04, "holdout": {"n": 615, "win_pct": 0.546, "roi": 0.041}}]}
    SH.bucket_stakes([g1, g2], openers, {"eras": [{"win_pct": 0.592}]}, 0.25, 0.03)
    before = sum(SH.taken_stake(b) for g in (g1, g2) for b in g["bets"])
    out = SH.cap_week([g1, g2], 0.03)
    after = sum(SH.taken_stake(b) for g in (g1, g2) for b in g["bets"])
    assert out["8"]["stake"] == pytest.approx(before, abs=1e-3) and out["8"]["scale"] < 1
    assert after == pytest.approx(0.03, abs=2e-3) and g1["week_scale"] == out["8"]["scale"]
    assert SH.cap_week([_game_annotated()], 1.0)["8"]["scale"] == 1.0


def _cap_bet(tier, book_stake=0.0, bucket=0.0, book="draftkings"):
    return {"market": "Spread", "side": "home", "tier": tier, "stake": 0.0, "best": book, "bucket_book": book if bucket else None,
            "bucket_stake": bucket, "books": [{"book": book, "stake": book_stake, "mine": True}]}


def test_cap_games_counts_bucket_stakes_fix_h8b():
    """Fix H8b (Dec 14, 2026): the 5% game cap counts bucket stakes and runs on the final stakes."""
    price, opener = _cap_bet("price", book_stake=0.03), _cap_bet("opener", bucket=0.03, book="fanduel")
    g = {"week": 8, "bets": [price, opener], "derivs": []}
    assert SH.cap_games([g], 0.05) == 1
    assert g["game_stake"] == pytest.approx(0.06) and g["stake_scale"] == pytest.approx(0.05 / 0.06, abs=1e-4)
    assert price["books"][0]["stake"] == pytest.approx(0.025, abs=1e-4) and opener["bucket_stake"] == pytest.approx(0.025, abs=1e-4)
    assert sum(SH.taken_stake(b) for b in g["bets"]) == pytest.approx(0.05, abs=2e-4)
    # under the cap: unchanged
    small = {"week": 8, "bets": [_cap_bet("price", book_stake=0.02), _cap_bet("opener", bucket=0.02)], "derivs": []}
    assert SH.cap_games([small], 0.05) == 0 and small["stake_scale"] == 1.0 and small["bets"][1]["bucket_stake"] == 0.02


def test_cap_games_ignores_stakes_set_to_zero_and_week_cap_still_applies():
    """A stake model_no_stake removes no longer shrinks the game's real bets; the week cap applies after."""
    model = _cap_bet(None, book_stake=0.03)                 # untiered: model_no_stake sets it to 0
    price = _cap_bet("price", book_stake=0.03)
    g = {"week": 8, "bets": [model, price], "derivs": []}
    SH.model_no_stake([g])
    assert SH.cap_games([g], 0.05) == 0 and price["books"][0]["stake"] == 0.03
    g2 = {"week": 8, "bets": [_cap_bet("price", book_stake=0.03)], "derivs": []}
    SH.cap_games([g, g2], 0.05)
    out = SH.cap_week([g, g2], 0.05)
    assert out["8"]["scale"] == pytest.approx(0.05 / 0.06, abs=1e-4)


def test_pipelines_cap_games_after_the_stake_steps():
    for f in ("nflmodel/pipeline.py", "cfbmodel/pipeline.py"):
        s = (ROOT / f).read_text()
        i = {k: s.index(k) for k in ("sheet.bucket_stakes(", "sheet.model_no_stake(", "sheet.plain_post_at(", "sheet.cap_games(", "sheet.cap_week(", "ledger.record(")}
        assert i["sheet.bucket_stakes("] < i["sheet.model_no_stake("] < i["sheet.plain_post_at("] < i["sheet.cap_games("] < i["sheet.cap_week("] < i["ledger.record("], f
    for f in ("nflmodel/slate.py", "cfbmodel/board.py"):
        assert "capped = cap_game(" not in (ROOT / f).read_text(), f


def test_ledger_marks_bets_withdrawn_before_kickoff(tmp_path):
    import datetime as dt
    path = tmp_path / "ledger.csv"
    g = _game(); SH.annotate(g, "nfl")
    ko = {g["id"]: pd.Timestamp("2026-11-01T18:00Z")}
    t0 = dt.datetime(2026, 10, 30, 12, tzinfo=dt.timezone.utc)
    assert LG.record([g], 2026, ko, path, now=t0) > 0
    # the board changes its mind: BUF -3.5 is no longer flagged
    g2 = _game(); SH.annotate(g2, "nfl"); g2["bets"][0]["tier"] = None
    LG.record([g2], 2026, ko, path, now=t0 + dt.timedelta(hours=20))
    st = pd.read_csv(LG.status_path(path), dtype={"row_id": str})
    assert list(st["on_sheet"]) == [0] and st["row_id"].iloc[0].endswith("|Spread|home")
    LG.record([g2], 2026, ko, path, now=t0 + dt.timedelta(hours=21))       # no change, no new row
    assert len(pd.read_csv(LG.status_path(path))) == 1
    s = LG.summary(path, tmp_path / "ledger_results.csv")
    assert s["withdrawn"]["n"] == 1 and s["kept"]["n"] == s["all"]["n"] - 1
    assert next(r for r in s["rows"] if r["row_id"].endswith("|Spread|home"))["kept"] is False
    # after kickoff nothing is tracked
    LG.record([g], 2026, ko, path, now=dt.datetime(2026, 11, 2, tzinfo=dt.timezone.utc))
    assert len(pd.read_csv(LG.status_path(path))) == 1


def test_kalshi_post_at_uses_the_haircut_chance():
    out = {("g", "Spread", "home"): [
        {"book": "kalshi", "odds": 100.0, "odds_net": 96.0, "prob": 0.60, "p_push": 0.0, "ev": 0.1, "p_post": 0.50},
        {"book": "draftkings", "odds": -110.0, "odds_net": -110.0, "prob": 0.60, "p_push": 0.0, "ev": 0.14, "p_post": 0.50}]}
    k = B.with_post_at(out)[("g", "Spread", "home")]
    k = next(q for q in k if q["book"] == "kalshi")
    assert k["post_at"] is not None and k["post_at"] <= 50          # against the 50% the stakes are sized from, not the model's 60%


def test_best_bets_record_counts_the_card_at_kickoff(tmp_path):
    import datetime as dt
    from nflmodel import bestbets as BB
    path, res = tmp_path / "bestbets.csv", tmp_path / "bestbets_results.csv"
    openers = {"rows": [{"threshold": 2, "win_pct": 0.545, "roi": 0.04, "holdout": {"n": 615, "win_pct": 0.546, "roi": 0.041}}]}
    def board(change=None):
        g = _game()
        if change:
            change(g)
        SH.annotate(g, "nfl"); SH.bucket_stakes([g], openers, {"eras": [{"win_pct": 0.592}]}, 0.25, 0.03); return g
    ko = {"2026_08_BAL_BUF": pd.Timestamp("2026-11-01T18:00Z")}
    t0 = dt.datetime(2026, 10, 30, 12, tzinfo=dt.timezone.utc)
    g = board()
    n = BB.record([g], 2026, ko, path, "nfl", now=t0)
    card = {f"{g['id']}|{b['market']}|{b['side']}" for b in g["bets"] if BB.on_card(b, "nfl")}
    assert n == len(card) and n > 0
    assert BB.record([g], 2026, ko, path, "nfl", now=t0 + dt.timedelta(hours=1)) == 0     # nothing changed
    # the price bet leaves the card before kickoff; BUF -3.5 changes book
    def change(x):
        x["bets"][3]["beats_sharp"] = None
        x["bets"][0]["books"].append({"book": "draftkings", "line": -3.5, "odds": -105, "odds_net": -105, "ev": 0.09, "ev_line": 0.0, "stake": 0.0})
    g2 = board(change)
    # the fixture's price bet carries no stake, so it was never on the card (M45, Dec 17, 2026): only the book change logs
    assert "2026_08_BAL_BUF|Moneyline|away" not in card
    assert BB.record([g2], 2026, ko, path, "nfl", now=t0 + dt.timedelta(hours=2)) == 1
    after = dt.datetime(2026, 11, 2, tzinfo=dt.timezone.utc)
    f = BB.final(path, after)
    assert "2026_08_BAL_BUF|Moneyline|away" not in set(f["row_id"])
    assert f.set_index("row_id").loc["2026_08_BAL_BUF|Spread|home", "book"] == "draftkings"
    # graded on the score like the ledger; nothing logged after kickoff
    assert BB.grade(path, res, {"2026_08_BAL_BUF": (27, 20)}, now=after) == len(f)
    s = BB.summary(path, res, after)
    assert s["all"]["n"] == len(f) and s["all"]["graded"] == len(f) and s["by_week"][0]["week"] == 8
    assert BB.record([g], 2026, ko, path, "nfl", now=after) == 0


def test_final_week_sides_only_on_price():
    """Final regular-season week: spreads off the opener or the model are not bets; prices still are."""
    from nflmodel import sheet as S
    g = {"final_week": True, "anchor": "pinnacle", "model": {"margin": 6.0, "total": 44.0}, "market": {"spread": 2.0, "total": 44.0},
         "open": {"spread": 2.0, "total": 44.0}, "opening_spread": 2.0, "detail": None, "wind": None, "roof": "dome",
         "bets": [{"market": "Spread", "side": "home", "ev": 0.05},
                  {"market": "Spread", "side": "away", "ev": 0.01, "beats_sharp": True, "sharp_ev": 0.02}]}
    S.annotate(g, "nfl")
    assert g["bets"][0]["tier"] is None
    assert g["bets"][1]["tier"] == "price"


def test_final_week_mask():
    import pandas as pd
    from nflmodel import model as M
    df = pd.DataFrame({"season": [2020, 2020, 2023, 2023, 2023], "week": [17, 18, 17, 18, 19],
                       "game_type": ["REG", "WC", "REG", "REG", "WC"]})
    assert M.final_week(df).tolist() == [False, False, False, True, False]


def test_clv_guard_mutes_a_kind_losing_to_the_close():
    from nflmodel import sheet as S
    games = [{"bets": [{"tier": "opener", "stake": 0.02, "bucket_stake": 0.01, "books": [{"stake": 0.02}]},
                       {"tier": "price", "stake": 0.01, "books": []}]}]
    summary = {"by_tier": {"opener": {"clv_n": 60, "clv": -0.03, "clv_se": 0.01},     # -3% +- 1%: off
                           "price": {"clv_n": 60, "clv": -0.01, "clv_se": 0.01},      # within 2 SE: stays
                           "wind": {"clv_n": 20, "clv": -0.10, "clv_se": 0.02}}}      # too few bets: stays
    muted = S.clv_guard(games, summary)
    assert set(muted) == {"opener"}
    o, p = games[0]["bets"]
    assert o["muted"] and o["stake"] == 0 and o["bucket_stake"] == 0 and o["books"][0]["stake"] == 0
    assert p["stake"] == 0.01 and not p.get("muted")
    assert S.clv_guard(games, None) == {}


def test_wind_bucket_stake_is_halved():
    from nflmodel import sheet as S
    def bet(tier):
        return {"tier": tier, "stake": 0.0, "odds": -110, "market": "Total", "side": "under", "best": "dk", "opener_gap": 3.5, "move": 0.0,
                "books": [{"book": "dk", "stake": 0.0, "ev_line": 0.0, "odds_net": -110, "p_push": 0.0}]}
    g = [{"bets": [bet("wind")]}]
    S.bucket_stakes(g, None, {"eras": [{"win_pct": 0.57}]}, 0.25, 0.03)
    half = g[0]["bets"][0]["bucket_stake"]
    S.WIND_STAKE_SCALE, keep = 1.0, S.WIND_STAKE_SCALE
    try:
        g2 = [{"bets": [bet("wind")]}]
        S.bucket_stakes(g2, None, {"eras": [{"win_pct": 0.57}]}, 0.25, 0.03)
        full = g2[0]["bets"][0]["bucket_stake"]
    finally:
        S.WIND_STAKE_SCALE = keep
    assert full > 0 and abs(half - full / 2) < 1e-3


def test_record_split_by_the_books_ryan_bets():
    """ledger.by_books: DraftKings, FanDuel and Kalshi are `mine`; everything else is `other`."""
    x = pd.DataFrame({"book": ["draftkings", "FanDuel", "betmgm", "kalshi", "consensus"], "result": ["W", "L", "W", "L", None],
                      "units": [0.9, -1.0, 1.1, -1.0, np.nan], "stake": [0.01] * 5, "clv": [0.01, 0.02, -0.03, 0.0, np.nan], "ev": [0.02] * 5})
    b = LG.by_books(x)
    assert (b["mine"]["n"], b["mine"]["w"], b["mine"]["l"]) == (3, 1, 2)
    assert (b["other"]["n"], b["other"]["graded"]) == (2, 1)
    for name in ("data", "data/cfb"):
        s = LG.summary(ROOT / name / "ledger.csv", ROOT / name / "ledger_results.csv")
        assert s["by_books"]["mine"]["n"] + s["by_books"]["other"]["n"] == s["all"]["n"]


def test_rows_with_no_book_price_are_listed_but_not_counted(tmp_path):
    """ledger.summary: a row logged at the consensus line (no book quoted the side) stays in the
    rows, marked `counted: false`, and moves no record, so one cannot move the stake rule either."""
    def write(books):
        led = pd.DataFrame([{c: None for c in LG.COLS} for _ in books])
        led["row_id"] = [f"r{i}" for i in range(len(books))]
        led["flagged_at"], led["kickoff"], led["season"], led["week"] = "2026-11-01 10:00", "2026-11-08T18:00Z", 2026, 10
        led["game_id"], led["market"], led["side"], led["pick"], led["tier"] = "2026_10_A_B", "Spread", "home", "B -3", "opener"
        led["book"], led["line"], led["odds"], led["odds_net"], led["ev"], led["stake"] = books, -3.0, -110.0, -110.0, 0.02, 0.01
        res = pd.DataFrame({"row_id": led["row_id"], "graded_at": "2026-11-09 01:00", "home_score": 24, "away_score": 17,
                            "result": "W", "units": 0.9091, "close_line": 4.0, "close_prob": 0.55,
                            "clv": [0.5 if b == "consensus" else 0.01 for b in books], "close_book": "pinnacle", "close_novig": 0.54})
        d = tmp_path / str(len(books)); d.mkdir()
        led[LG.COLS].to_csv(d / "ledger.csv", index=False); res[LG.RES_COLS].to_csv(d / "ledger_results.csv", index=False)
        return LG.summary(d / "ledger.csv", d / "ledger_results.csv")
    base, more = write(["draftkings", "fanduel"]), write(["draftkings", "fanduel", "consensus", "Consensus"])
    for k in ("all", "kept", "withdrawn", "by_tier", "by_market", "by_books", "by_week"):
        assert more[k] == base[k], k
    assert more["all"]["clv"] == 0.01 and more["not_counted"]["n"] == 2 and base["not_counted"]["n"] == 0
    assert len(more["rows"]) == 4 and [r["counted"] for r in more["rows"]].count(False) == 2
    for name in ("data", "data/cfb"):                      # the real files: the totals add up to the rows
        s = LG.summary(ROOT / name / "ledger.csv", ROOT / name / "ledger_results.csv")
        assert s["all"]["n"] + s["not_counted"]["n"] == len(s["rows"])
        assert s["by_books"]["other"]["n"] == sum(r["counted"] and str(r["book"]).lower() not in LG.MY_BOOKS for r in s["rows"])


def _price_game(anchor):
    q = {"book": "fanduel", "line": -6.5, "odds": -110.0, "odds_net": -110.0, "ev": 0.02, "ev_line": 0.02, "stake": 0.006}
    return {"anchor": anchor, "market": {"spread": 7.0, "total": 42.5}, "model": {"margin": 7.0, "total": 42.5},
            "bets": [{"market": "Spread", "side": "home", "ev": 0.0, "stake": 0.0, "odds": -110, "books": [dict(q)], "best": "fanduel",
                      "best_ev": 0.02, "beats_sharp": "fanduel", "sharp_ev": 0.02},
                     {"market": "Moneyline", "side": "home", "ev": 0.0, "stake": 0.0, "odds": -300, "books": [dict(q, line=None)], "best": "fanduel",
                      "best_ev": 0.02, "beats_sharp": "fanduel", "sharp_ev": 0.02}]}


def test_price_tier_needs_the_sharp_books_line():
    """sheet.annotate: a book price that only beats the consensus line (the sharp book has not
    quoted the game) is not a price bet, and model_no_stake then leaves it no stake."""
    g = _price_game("pinnacle")
    SH.annotate(g, "nfl")
    assert [b["tier"] for b in g["bets"]] == ["price", "price"] and g["bets"][0]["beats_sharp"] == "fanduel"
    for anchor in ("consensus", None):
        g = _price_game(anchor)
        SH.annotate(g, "nfl")
        assert all(b["tier"] != "price" and b["beats_sharp"] is None and b["no_sharp"] for b in g["bets"])
        SH.model_no_stake([g])
        assert all(q["stake"] == 0 for b in g["bets"] for q in b["books"])


def test_no_stake_on_a_side_no_book_quotes():
    """sheet.no_book_no_stake: a side with no sportsbook quote carries no stake, once the board
    has book quotes at all; with no market feed nothing changes."""
    quoted = {"tier": "opener", "stake": 0.01, "bucket_stake": 0.0, "books": [{"book": "fanduel", "stake": 0.01}]}
    bare = lambda: {"tier": "opener", "stake": 0.0115, "bucket_stake": 0.004, "bucket_book": None}
    feed_down = [{"bets": [bare()]}]
    assert SH.no_book_no_stake(feed_down) == 0 and feed_down[0]["bets"][0]["stake"] == 0.0115
    games = [{"bets": [quoted]}, {"bets": [bare()]}]
    assert SH.no_book_no_stake(games) == 1
    b = games[1]["bets"][0]
    assert b["stake"] == 0 and b["bucket_stake"] == 0 and b["no_book"] and quoted["stake"] == 0.01
    assert SH.taken_stake(b) == 0


def test_price_bets_flagged_without_the_sharp_line_are_their_own_record():
    """ledger.summary: a price row whose anchor was the consensus is the `price_cons` kind, so the
    price record and its stake rule read only bets that beat the sharp book."""
    for name in ("data", "data/cfb"):
        s = LG.summary(ROOT / name / "ledger.csv", ROOT / name / "ledger_results.csv")
        led = LG.one_bet(bowls.drop_bowls(pd.read_csv(ROOT / name / "ledger.csv")))   # college bowls never count (Dec 20, 2026)
        price = led[(led["tier"] == "price") & (led["book"].str.lower() != "consensus")]
        assert s["by_tier"]["price"]["n"] == int((price["anchor"] == "pinnacle").sum())
        assert s["by_tier"][LG.PRICE_NO_SHARP]["n"] == int((price["anchor"] == "consensus").sum())
        assert all(r["anchor"] == "pinnacle" for r in s["rows"] if r["tier"] == "price")
        assert sum(v["n"] for v in s["by_tier"].values()) == s["all"]["n"]


def test_total_opener_stake_reads_the_totals_record_on_both_boards():
    """sheet._rate: an opener total is sized from the totals record ("total" on the college report,
    "totals" on the NFL one), never from the spread record; with no totals record, or one too thin
    to size from, there is no bucket stake."""
    spread_rows = [{"threshold": 2, "win_pct": 0.55, "close_win_pct": 0.53, "holdout": {"n": 600, "win_pct": 0.545, "close_win_pct": 0.526, "roi": 0.04}},
                   {"threshold": 3, "win_pct": 0.54, "close_win_pct": 0.51, "holdout": {"n": 346, "win_pct": 0.543, "close_win_pct": 0.524, "roi": 0.036}}]
    tot = {"tier": "opener", "market": "Total", "move": 0}
    cfb = {"rows": spread_rows, "total": {"rows": [{"threshold": 3, "win_pct": 0.55, "close_win_pct": 0.53,
                                                    "holdout": {"n": 1288, "win_pct": 0.5533, "close_win_pct": 0.5362, "roi": 0.056}}]}}
    assert SH._rate(cfb, None, tot) == 0.5533 and SH._rate(cfb, None, dict(tot, move=1.0)) == 0.5362
    nfl = {"rows": spread_rows, "totals": {"rows": [{"threshold": 3, "n": 116, "win_pct": 0.5565, "close_win_pct": 0.4957}]}}
    assert SH._rate(nfl, None, tot) is None                                   # 116 bets, no holdout: not the spread's 0.543
    nfl["totals"]["rows"][0]["holdout"] = {"n": 250, "win_pct": 0.56, "close_win_pct": 0.5, "roi": 0.05}
    assert SH._rate(nfl, None, tot) == 0.56                                   # its own record, once it has one
    assert SH._rate({"rows": spread_rows}, None, tot) is None                 # no totals record at all
    assert SH._rate(nfl, None, {"tier": "opener", "market": "Spread", "move": 0}) == 0.545   # spreads unchanged
    live = json.loads((ROOT / "docs" / "data.json").read_text()).get("openers") or {}
    assert "totals" in live and "total" not in live                           # the NFL report's own name for it
    g = [{"bets": [{"tier": "opener", "market": "Total", "side": "over", "move": 0, "stake": 0.0, "odds": -110,
                    "books": [{"book": "fanduel", "odds": -110, "odds_net": -110, "ev_line": 0.0, "stake": 0.0, "p_push": 0.0}], "best": "fanduel"}]}]
    SH.bucket_stakes(g, live, None, 0.25, 0.03)
    assert g[0]["bets"][0]["bucket_stake"] == 0.0


def test_record_adjusted_ev_is_the_ev_at_the_stake_chance():
    """`ev_rec` (bets.price_games, bets.shop): the model's EV when the haircut is 1, the market's own
    (never positive at the anchor's own two-way price) when it is 0, in between otherwise."""
    from nflmodel import odds as O
    p_win, push, fair = np.array([0.55]), np.array([0.02]), np.array([0.50])
    full = float(O.expected_value(B.stake_prob(p_win, push, fair, 1.0), -110.0, push)[0])
    none = float(O.expected_value(B.stake_prob(p_win, push, fair, 0.0), -110.0, push)[0])
    part = float(O.expected_value(B.stake_prob(p_win, push, fair, 0.11), -110.0, push)[0])
    assert np.isclose(full, float(O.expected_value(p_win, -110.0, push)[0]))       # haircut 1: the model's own EV
    assert none < 0 < full and none < part < full
    assert np.isclose(part, none + 0.11 * (full - none))            # linear in the share
    for path in (ROOT / "docs" / "data.json", ROOT / "docs" / "cfb" / "data.json"):
        d = json.loads(path.read_text())
        h = d["meta"].get("haircut_factor")
        for g in d["slate"]["games"]:
            for b in g["bets"]:
                if b.get("ev_rec") is None:                         # built before the field existed
                    continue
                assert b["ev_rec"] <= b["ev"] + 0.002 or b["prob"] <= b["market_prob"], (g["id"], b["pick"])   # rounding room: a failed check here stops a board build
                if h == 0:
                    assert b["ev_rec"] <= 0.005, (g["id"], b["pick"])  # the anchor's own price does not beat its own no-vig number (rounding room)


def test_model_no_stake_clears_stakes_outside_the_staked_tiers_and_keeps_the_record():
    """Nov 26, 2026: a model-tier or untiered side carries no stake, on the bet or on any book
    quote; a model-tier side that had one is still written to the ledger, at no stake."""
    from nflmodel import ledger, sheet
    def bet(tier, stake, qstake):
        return {"market": "Spread", "side": "home", "pick": "X -3", "tier": tier, "stake": stake, "best": "betmgm",
                "books": [{"book": "betmgm", "stake": qstake, "odds": -110, "ev": 0.05}, {"book": "kalshi", "stake": 0.0, "odds": -104, "ev": 0.01}]}
    model, untiered, price, opener, plain = bet("model", 0.0, 0.0014), bet(None, 0.002, 0.003), bet("price", 0.008, 0.008), bet("opener", 0.0, 0.002), bet("model", 0.0, 0.0)
    was = [ledger.flagged(b) for b in (model, untiered, price, opener, plain)]
    assert sheet.model_no_stake([{"bets": [model, untiered, price, opener, plain]}]) == 2
    for b in (model, untiered):
        assert b["stake"] == 0.0 and all(q["stake"] == 0.0 for q in b["books"])
    assert model.get("tracked") is True and not untiered.get("tracked") and not plain.get("tracked")
    assert price["stake"] == 0.008 and price["books"][0]["stake"] == 0.008 and opener["books"][0]["stake"] == 0.002
    assert [ledger.flagged(b) for b in (model, untiered, price, opener, plain)] == was == [True, False, True, True, False]
    assert sheet.taken_stake(model) == 0.0


# ---------------- H-D1 (Dec 13, 2026): BetMGM is a price to see, never a bet ----------------

def _hd1_quotes(mgm_line_ev, dk_line_ev, mgm_ev=0.05, dk_ev=0.02):
    """with_post_at output for one side: BetMGM better on EV, DraftKings and Kalshi behind."""
    out = {("g1", "Spread", "home"): [
        {"book": "betmgm", "line": -3.0, "odds": -105.0, "odds_net": -105.0, "prob": 0.55, "p_push": 0.0, "ev": mgm_ev,
         "ev_line": mgm_line_ev, "stake": 0.02, "p_post": 0.55},
        {"book": "draftkings", "line": -3.0, "odds": -110.0, "odds_net": -110.0, "prob": 0.55, "p_push": 0.0, "ev": dk_ev,
         "ev_line": dk_line_ev, "stake": 0.01, "p_post": 0.55},
        {"book": "kalshi", "line": -3.0, "odds": -115.0, "odds_net": -125.0, "prob": 0.55, "p_push": 0.0, "ev": -0.01,
         "ev_line": None, "stake": 0.0, "p_post": 0.55}]}
    return B.with_post_at(out)


def test_betmgm_never_best_or_beats_sharp_but_still_in_books():
    from nflmodel.slate import bet_books
    sh = _hd1_quotes(mgm_line_ev=0.03, dk_line_ev=0.015)
    r = bet_books(sh, "g1", "Spread", "home")
    assert [q["book"] for q in r["books"]] == ["draftkings", "kalshi", "betmgm"]     # his books first, BetMGM still listed
    mgm = next(q for q in r["books"] if q["book"] == "betmgm")
    assert mgm["mine"] is False and mgm["stake"] == 0.0
    assert all(q["mine"] for q in r["books"] if q["book"] != "betmgm")
    assert r["best"] == "draftkings" and r["best_ev"] == 0.02
    assert r["beats_sharp"] == "draftkings" and r["sharp_ev"] == 0.015 and r["other_beats"] is None


def test_kalshi_post_match_ignores_betmgm():
    sh = _hd1_quotes(mgm_line_ev=0.03, dk_line_ev=0.015, mgm_ev=0.08, dk_ev=0.02)
    k = next(q for q in sh[("g1", "Spread", "home")] if q["book"] == "kalshi")
    from nflmodel import odds as O
    want = O.kalshi_post_at(0.55, 0.0, float(O.expected_value(0.55, -110.0, 0.0)))["post_match"]
    assert k["post_match"] == want


def test_betmgm_only_price_beat_is_untiered_unstaked_and_logged_tracked(tmp_path):
    from nflmodel.slate import bet_books
    sh = _hd1_quotes(mgm_line_ev=0.03, dk_line_ev=-0.01, mgm_ev=0.05, dk_ev=-0.02)
    b = {"market": "Spread", "side": "home", "pick": "BUF -3", "odds": -110, "ev": -0.03, "stake": 0.0, **bet_books(sh, "g1", "Spread", "home")}
    assert b["beats_sharp"] is None and b["other_beats"] == {"book": "betmgm", "ev_line": 0.03}
    g = _game(bets=[b], derivs=[], wind=None, open=None, opening_spread=None, sharp_open=None)
    SH.annotate(g, "nfl")
    assert b["tier"] is None and b["other_only"] and b["tracked"]
    assert b["stake"] == 0.0 and all(q["stake"] == 0.0 for q in b["books"])
    SH.bucket_stakes([g], None, None, 0.25, 0.03)
    assert b["bucket_book"] is None and SH.taken_stake(b) == 0.0
    path = tmp_path / "ledger.csv"
    ko = {g["id"]: pd.Timestamp("2099-01-01", tz="UTC")}
    assert LG.record([g], 2026, ko, path) == 1
    row = pd.read_csv(path).iloc[0]
    assert row["tier"] == LG.PRICE_OTHER and row["book"] == "betmgm" and float(row["stake"]) == 0.0
    s = LG.summary(path, tmp_path / "res.csv")
    assert LG.PRICE_OTHER in s["by_tier"] and "price" not in s["by_tier"]      # the price record holds his books only
    assert s["by_books"]["other"]["n"] == 1 and s["by_books"]["mine"]["n"] == 0


def test_betmgm_under_the_bar_is_not_tracked():
    from nflmodel.slate import bet_books
    sh = _hd1_quotes(mgm_line_ev=0.004, dk_line_ev=-0.01, mgm_ev=0.01, dk_ev=-0.02)
    b = {"market": "Spread", "side": "home", "pick": "BUF -3", "odds": -110, "ev": -0.03, "stake": 0.0, **bet_books(sh, "g1", "Spread", "home")}
    g = _game(bets=[b], derivs=[], wind=None, open=None, opening_spread=None, sharp_open=None)
    SH.annotate(g, "nfl")
    assert b["tier"] is None and not b["other_only"] and not LG.flagged(b)


def test_bucket_book_is_never_betmgm():
    g = _game()
    b = g["bets"][0]                          # BUF -3.5: an opener bet the model sizes nothing for
    b["books"] = [{"book": "betmgm", "mine": False, "line": -3.0, "odds": -102, "odds_net": -102, "ev": 0.09, "ev_line": 0.02, "stake": 0.0, "p_push": 0.0},
                  {"book": "fanduel", "mine": True, "line": -3.0, "odds": -112, "odds_net": -112, "ev": 0.08, "ev_line": -0.005, "stake": 0.0, "p_push": 0.0}]
    SH.annotate(g, "nfl")
    assert b["tier"] == "opener"
    SH.bucket_stakes([g], {"rows": [{"threshold": 2, "win_pct": 0.6, "close_win_pct": 0.56, "holdout": {"n": 300, "win_pct": 0.6, "close_win_pct": 0.56}}]},
                     None, 0.25, 0.03)
    assert b["bucket_book"] in (None, "fanduel")


# ---- H-D3 (Dec 13, 2026): the college price tier is tracked at no stake until its CLV is above zero by 1 SE ----

def _price_games():
    return [{"bets": [{"tier": "price", "stake": 0.01, "bucket_stake": 0.004, "books": [{"book": "fanduel", "stake": 0.01}, {"book": "kalshi", "stake": 0.002}]},
                      {"tier": "opener", "stake": 0.0, "bucket_stake": 0.01, "books": [{"book": "draftkings", "stake": 0.0}]}],
             "derivs": [{"tier": "price", "stake": 0.005, "books": [{"book": "draftkings", "stake": 0.005}]}]}]


def test_price_hold_unstakes_price_bets_while_clv_is_not_above_zero_by_one_se():
    from nflmodel import sheet as S
    g = _price_games()
    rule = S.price_hold(g, {"n": 143, "clv": -0.0009, "se": 0.0059})
    assert rule["state"] == "tracked" and rule["n"] == 143
    p, o = g[0]["bets"]
    d = g[0]["derivs"][0]
    for b in (p, d):
        assert b["price_hold"] and b["tracked"] and b["tier"] == "price" and b["stake"] == 0
        assert all(q["stake"] == 0 for q in b["books"])
    assert p["bucket_stake"] == 0
    assert o["bucket_stake"] == 0.01 and not o.get("price_hold")          # other tiers untouched


def test_price_hold_releases_once_clv_is_above_zero_by_one_se():
    from nflmodel import sheet as S
    g = _price_games()
    assert S.price_hold(g, {"n": 60, "clv": 0.008, "se": 0.006})["state"] == "staked"
    p = g[0]["bets"][0]
    assert p["stake"] == 0.01 and p["books"][0]["stake"] == 0.01 and not p.get("price_hold")
    # positive but within 1 SE, too few bets, or no record: held
    for stat in ({"n": 60, "clv": 0.005, "se": 0.006}, {"n": 49, "clv": 0.02, "se": 0.005}, None, {"n": 60, "clv": 0.01, "se": None}):
        g2 = _price_games()
        assert S.price_hold(g2, stat)["state"] == "tracked" and g2[0]["bets"][0]["stake"] == 0


def test_price_release_stat_uses_his_books_pinnacle_price_rows_clustered_by_game(tmp_path):
    from nflmodel import sheet as S
    led = tmp_path / "ledger.csv"
    res = tmp_path / "ledger_results.csv"
    led.write_text("row_id,game_id,tier,book,anchor\n"
                   "a,g1,price,fanduel,pinnacle\nb,g1,price,kalshi,pinnacle\nc,g2,price,draftkings,pinnacle\n"
                   "d,g3,price,betmgm,pinnacle\ne,g4,price,fanduel,consensus\nf,g5,price_other,betmgm,pinnacle\ng,g6,opener,fanduel,pinnacle\n")
    res.write_text("row_id,clv\na,0.02\nb,0.04\nc,-0.03\nd,0.5\ne,0.5\nf,0.5\ng,0.5\n")
    st = S.price_release_stat(led, res)
    assert st["n"] == 3 and abs(st["clv"] - 0.01) < 1e-9
    # game-clustered: residuals summed per game (g1: 0.01+0.03 = 0.04, g2: -0.04); sqrt(2/1 * 0.0032)/3
    assert abs(st["se"] - round((2 * 0.0032) ** 0.5 / 3, 4)) < 1e-9
    assert S.price_release_stat(tmp_path / "none.csv", res) == {"n": 0, "clv": None, "se": None}


def test_held_price_bet_is_still_logged_as_price_at_no_stake(tmp_path):
    import pandas as pd
    from nflmodel import ledger as L, sheet as S
    b = {"market": "Spread", "side": "home", "pick": "BBB -3", "odds": -110, "ev": 0.02, "stake": 0.01, "tier": "price",
         "best": "fanduel", "beats_sharp": "fanduel", "sharp_ev": 0.015,
         "books": [{"book": "fanduel", "mine": True, "line": -3.0, "odds": -110.0, "odds_net": -110.0, "ev": 0.02, "ev_line": 0.015, "stake": 0.01, "p_push": 0.0}]}
    g = {"id": "2026_20_AAA_BBB", "week": 20, "away": "AAA", "home": "BBB", "anchor": "pinnacle", "roof": "outdoors",
         "market": {"spread": 3.0, "total": 44.0}, "model": {"margin": 3.5, "total": 44.0}, "bets": [b], "derivs": []}
    S.price_hold([g], {"n": 143, "clv": -0.0009, "se": 0.0059})
    path = tmp_path / "ledger.csv"
    assert L.record([g], 2026, {"2026_20_AAA_BBB": pd.Timestamp("2099-01-01", tz="UTC")}, path) == 1
    r = pd.read_csv(path).iloc[0]
    assert (r["tier"], r["book"], float(r["stake"])) == ("price", "fanduel", 0.0)


def test_price_rule_is_college_only():
    from cfbmodel import config as CC
    from nflmodel import config as NC
    assert CC.PRICE_STAKE_RULE == "clv_release" and getattr(NC, "PRICE_STAKE_RULE", None) is None


def test_bucket_bet_kalshi_ceiling_uses_the_bucket_chance_b3():
    """Review item B3 (Dec 18, 2026, option A): on a bucket-staked bet the Kalshi ceiling comes from the chance the
    stake is sized from (the sharp line's chance at the quote plus the bucket's lift), not the Pinnacle-only chance
    bets.with_post_at used before the bucket stakes existed."""
    from nflmodel import odds as O
    openers = {"rows": [{"threshold": 2, "win_pct": 0.545, "roi": 0.04, "holdout": {"n": 615, "win_pct": 0.546, "roi": 0.041}}]}
    g = _game(); SH.annotate(g, "nfl")
    b = g["bets"][0]
    pin = lambda ev_line, net: (ev_line + 1) / float(O.american_to_decimal(net))
    old = O.kalshi_post_at(pin(-0.027, 105.4), 0.0)["post_at"]
    b["books"] = [{"book": "kalshi", "line": -3.5, "odds": 113, "odds_net": 105.4, "ev": 0.02, "ev_line": -0.027, "stake": 0.0, "post_at": old},
                  {"book": "fanduel", "line": -3.0, "odds": -112, "odds_net": -112, "ev": 0.08, "ev_line": -0.02, "stake": 0.0}]
    SH.bucket_stakes([g], openers, None, 0.25, 0.03)
    assert b["bucket_stake"] > 0
    k = b["books"][0]
    want = O.kalshi_post_at(pin(-0.027, 105.4) + b["bucket_lift"], 0.0)["post_at"]
    assert k["post_basis"] == "bucket" and abs(k["post_at"] - want) <= 1 and k["post_at"] > old
    assert k["post_match"] is not None and k["post_match"] <= k["post_at"]
    assert "post_basis" not in b["books"][1]
    # a bet with no bucket stake keeps the ceiling bets.with_post_at gave it
    g2 = _game(market={"spread": 4.0, "total": 54.0}); SH.annotate(g2, "nfl")
    b2 = g2["bets"][0]
    b2["books"] = [{"book": "kalshi", "line": -3.5, "odds": 113, "odds_net": 105.4, "ev": 0.02, "ev_line": -0.027, "stake": 0.0, "post_at": old}]
    SH.bucket_stakes([g2], {"rows": [{"threshold": 2, "win_pct": 0.545, "roi": 0.04, "holdout": {"n": 615, "win_pct": 0.546, "roi": 0.041, "close_win_pct": 0.518}}]}, None, 0.25, 0.03)
    assert b2["bucket_stake"] == 0 and b2["books"][0]["post_at"] == old and "post_basis" not in b2["books"][0]


def test_a_held_bucket_bet_goes_back_to_the_plain_kalshi_ceiling_l20():
    """Outstanding tracker L20 (finding F01): a hold that takes the bucket stake away also takes the bucket's ceiling."""
    from nflmodel import bets as B
    openers = {"rows": [{"threshold": 2, "win_pct": 0.545, "roi": 0.04, "holdout": {"n": 615, "win_pct": 0.546, "roi": 0.041}}]}
    def build():
        g = _game(); SH.annotate(g, "nfl")
        g["bets"][0]["books"] = [
            {"book": "kalshi", "line": -3.5, "odds": 113, "odds_net": 105.4, "ev": 0.02, "ev_line": -0.027, "stake": 0.0, "prob": 0.475, "p_post": 0.474, "p_push": 0.0},
            {"book": "fanduel", "line": -3.0, "odds": -112, "odds_net": -112, "ev": 0.08, "ev_line": -0.02, "stake": 0.0, "prob": 0.5, "p_post": 0.5, "p_push": 0.05}]
        B.with_post_at({0: g["bets"][0]["books"]})
        return g
    kal = lambda g: next(q for q in g["bets"][0]["books"] if q["book"] == "kalshi")
    keys = ("post_at", "take_at", "post_match")
    plain = {k: kal(build()).get(k) for k in keys}
    g = build()
    SH.bucket_stakes([g], openers, None, 0.25, 0.03)
    assert kal(g)["post_basis"] == "bucket" and kal(g)["post_at"] > plain["post_at"]
    assert SH.plain_post_at([g]) == 0 and kal(g)["post_basis"] == "bucket"      # still staked: keeps the bucket's
    SH.opener_hold([g], {"Spread": {"n": 45, "clv": -0.02, "se": 0.02}, "Total": {"n": 6, "clv": -0.1, "se": 0.1}})
    assert SH.plain_post_at([g]) == 1
    assert {k: kal(g).get(k) for k in keys} == plain and "post_basis" not in kal(g)
    assert SH.plain_post_at([g]) == 0


def test_untiered_derivatives_carry_no_stake_l20():
    """Outstanding tracker L20 (finding F02)."""
    from nflmodel import ledger
    side = lambda tier: {"market": "1H Total", "side": "over", "tier": tier, "stake": 0.0177, "deriv": True, "books": [{"book": "draftkings", "stake": 0.0177}]}
    none, price = side(None), side("price")
    was = ledger.flagged(none)
    assert SH.model_no_stake([{"bets": [], "derivs": [none, price]}]) == 1
    assert none["stake"] == 0 and none["books"][0]["stake"] == 0 and not none.get("tracked") and ledger.flagged(none) == was
    assert price["stake"] == 0.0177


# I1 (Dec 19, 2026; Ryan's call, NFL only): opener bets tracked at no stake until their market's CLV
# at his books is above zero by 1 SE on 50+ graded bets (sheet.opener_hold).
def _opener_games():
    def bet(market, side, tier, bucket=0.0, stake=0.0):
        return {"market": market, "side": side, "tier": tier, "stake": stake, "bucket_stake": bucket,
                "books": [{"book": "draftkings", "mine": True, "stake": stake}]}
    return [{"id": "2026_16_AAA_BBB", "bets": [bet("Spread", "home", "opener", bucket=0.017),
                                               bet("Total", "under", "opener", stake=0.004),
                                               bet("Spread", "away", "price", stake=0.01)]}]


def test_opener_hold_unstakes_openers_while_clv_is_not_above_zero_by_one_se():
    from nflmodel import sheet as S
    g = _opener_games()
    rule = S.opener_hold(g, {"Spread": {"n": 45, "clv": -0.0193, "se": 0.0216}, "Total": {"n": 6, "clv": -0.11, "se": 0.09}})
    assert rule["Spread"]["state"] == "tracked" and rule["Total"]["state"] == "tracked" and rule["since"] == "2026-12-19"
    sp, tot, price = g[0]["bets"]
    for b in (sp, tot):
        assert b["opener_hold"] and b["tracked"] and b["tier"] == "opener"
        assert b["stake"] == 0 and b["bucket_stake"] == 0 and all(q["stake"] == 0 for q in b["books"])
    assert price["stake"] == 0.01 and not price.get("opener_hold")          # other tiers untouched


def test_opener_hold_releases_each_market_on_its_own():
    from nflmodel import sheet as S
    g = _opener_games()
    rule = S.opener_hold(g, {"Spread": {"n": 60, "clv": 0.012, "se": 0.009}, "Total": {"n": 60, "clv": 0.005, "se": 0.009}})
    assert rule["Spread"]["state"] == "staked" and rule["Total"]["state"] == "tracked"
    sp, tot, _ = g[0]["bets"]
    assert sp["bucket_stake"] == 0.017 and not sp.get("opener_hold")
    assert tot["stake"] == 0 and tot["opener_hold"]
    # too few bets, no SE, or no record at all: held (never released blind)
    for stats in ({"Spread": {"n": 49, "clv": 0.05, "se": 0.01}}, {"Spread": {"n": 60, "clv": 0.05, "se": None}}, None):
        g2 = _opener_games()
        assert S.opener_hold(g2, stats)["Spread"]["state"] == "tracked" and g2[0]["bets"][0]["bucket_stake"] == 0


def test_opener_release_stat_reads_his_books_one_market_clustered_by_game(tmp_path):
    from nflmodel import sheet as S
    led = tmp_path / "ledger.csv"
    res = tmp_path / "ledger_results.csv"
    led.write_text("row_id,game_id,tier,market,book\n"
                   "a,g1,opener,Spread,fanduel\nb,g1,opener,Spread,kalshi\nc,g2,opener,Spread,draftkings\n"
                   "d,g3,opener,Spread,betmgm\ne,g4,opener,Spread,consensus\nf,g5,opener,Total,fanduel\ng,g6,price,Spread,fanduel\n")
    res.write_text("row_id,clv\na,0.02\nb,0.04\nc,-0.03\nd,0.5\ne,0.5\nf,0.5\ng,0.5\n")
    st = S.opener_release_stat(led, res, "Spread")
    assert st["n"] == 3 and abs(st["clv"] - 0.01) < 1e-9
    assert abs(st["se"] - round((2 * 0.0032) ** 0.5 / 3, 4)) < 1e-9
    assert S.opener_release_stat(led, res, "Total") == {"n": 1, "clv": 0.5, "se": None, "fresh": None}
    assert S.opener_release_stat(tmp_path / "none.csv", res, "Spread") == {"n": 0, "clv": None, "se": None}


def test_held_opener_is_still_logged_as_opener_at_no_stake(tmp_path):
    import pandas as pd
    from nflmodel import ledger as L, sheet as S
    b = {"market": "Spread", "side": "home", "pick": "BBB -3", "odds": -110, "ev": 0.02, "stake": 0.0, "tier": "opener",
         "best": "fanduel", "bucket_stake": 0.017, "bucket_book": "fanduel",
         "books": [{"book": "fanduel", "mine": True, "line": -3.0, "odds": -110.0, "odds_net": -110.0, "ev": 0.02, "ev_line": 0.0, "stake": 0.0, "p_push": 0.0}]}
    g = {"id": "2026_16_AAA_BBB", "week": 16, "away": "AAA", "home": "BBB", "anchor": "pinnacle", "roof": "outdoors",
         "market": {"spread": 3.0, "total": 44.0}, "model": {"margin": 5.5, "total": 44.0}, "bets": [b], "derivs": []}
    S.opener_hold([g], None)
    path = tmp_path / "ledger.csv"
    assert L.record([g], 2026, {"2026_16_AAA_BBB": pd.Timestamp("2099-01-01", tz="UTC")}, path) == 1
    r = pd.read_csv(path).iloc[0]
    assert (r["tier"], float(r["stake"])) == ("opener", 0.0)


def test_opener_rule_is_nfl_only():
    from nflmodel import config as NC
    from cfbmodel import config as CC
    assert NC.OPENER_STAKE_RULE == "clv_release"
    assert getattr(CC, "OPENER_STAKE_RULE", None) is None


def _blocked(tier, own, ev_line=0.0088, odds=-106, market="Total", side="under", **kw):
    """One wind or opener bet whose best book already carries a small stake (second review F43)."""
    return {"tier": tier, "stake": 0.0, "odds": -110, "market": market, "side": side, "best": "fanduel", "opener_gap": 3.5, "move": 0.0,
            "books": [{"book": "fanduel", "stake": own, "ev": 0.0128, "ev_line": ev_line, "odds": odds, "odds_net": odds, "p_push": 0.0, "mine": True},
                      {"book": "draftkings", "stake": 0.0, "ev": -0.04, "ev_line": -0.0452, "odds": -105, "odds_net": -105, "p_push": 0.0, "mine": True}], **kw}


WIND_592 = {"eras": [{"win_pct": 0.592}]}


def test_a_small_stake_no_longer_blocks_the_bucket_stake():
    # Under 48.5, GB at CHI, Dec 23, 2026 12:04 UTC: 0.23% staked, the wind bucket's own stake is 1.61%
    b = _blocked("wind", 0.0023)
    assert SH.bucket_stakes([{"bets": [b]}], None, WIND_592, 0.25, 0.03) == 1
    assert b["bucket_stake"] == pytest.approx(0.0161, abs=1e-4) and b["bucket_book"] == "fanduel"
    assert b["stake"] == 0 and all(q["stake"] == 0 for q in b["books"])      # never the sum
    assert SH.taken_stake(b) == b["bucket_stake"]
    from nflmodel import ledger as L
    t = L._claim(b, b["books"][0])
    assert t["claim_basis"] == "bucket" and t["claim_ev"] > 0.05              # recorded on the bucket's claim, as any bucket bet


def test_the_larger_stake_stands_when_it_is_the_sides_own():
    b = _blocked("wind", 0.025)
    assert SH.bucket_stakes([{"bets": [b]}], None, WIND_592, 0.25, 0.03) == 0
    assert b["bucket_stake"] == 0 and b["bucket_book"] is None and b["books"][0]["stake"] == 0.025 and SH.taken_stake(b) == 0.025
    # no measured rate: the side's own stake is left alone
    b = _blocked("wind", 0.0023)
    assert SH.bucket_stakes([{"bets": [b]}], None, None, 0.25, 0.03) == 0 and SH.taken_stake(b) == 0.0023


def test_the_larger_stake_rule_covers_openers_and_the_nfl_hold_still_wins():
    openers = {"rows": [{"threshold": 2, "win_pct": 0.56, "holdout": {"n": 300, "win_pct": 0.56, "close_win_pct": 0.54}}]}
    b = _blocked("opener", 0.0016, market="Spread", side="home")
    assert SH.bucket_stakes([{"bets": [b]}], openers, None, 0.25, 0.03) == 1 and SH.taken_stake(b) > 0.0016
    SH.opener_hold([{"bets": [b]}], None)                                     # NFL openers: held at no stake whatever was sized
    assert SH.taken_stake(b) == 0 and b["tracked"]
    # price bets are not touched
    b = _blocked("price", 0.0048); b["beats_sharp"] = "fanduel"
    assert SH.bucket_stakes([{"bets": [b]}], openers, WIND_592, 0.25, 0.03) == 0 and SH.taken_stake(b) == 0.0048
