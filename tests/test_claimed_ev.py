"""Fix H6 (Dec 14, 2026): the Live record's Claimed EV is the edge that made a side a bet: a price
bet's `ev_line` against Pinnacle, an opener or wind bet's bucket edge, the model's EV otherwise.
New rows carry `claim_ev` / `claim_basis`; older price rows are rebuilt from clv - disc at read
time; the ledger file only gains two empty trailing columns, as text."""
import pandas as pd
import pytest

from nflmodel import ledger as L, odds as O, sheet as SH

KO = {"2026_15_AAA_BBB": pd.Timestamp("2099-01-01", tz="UTC")}


def _g(*bets):
    return {"id": "2026_15_AAA_BBB", "week": 15, "away": "AAA", "home": "BBB", "anchor": "pinnacle", "roof": "outdoors",
            "market": {"spread": 3.0, "total": 44.0}, "model": {"margin": 3.5, "total": 44.0}, "bets": list(bets), "derivs": []}


def _q(book, ev, ev_line, stake=0.0, odds=-110.0, mine=True):
    return {"book": book, "mine": mine, "line": -3.0, "odds": odds, "odds_net": odds, "ev": ev, "ev_line": ev_line,
            "stake": stake, "p_push": 0.0}


def test_price_bet_claims_its_price_edge_not_the_model_ev():
    b = {"market": "Spread", "side": "home", "pick": "BBB -3", "odds": -110, "ev": 0.0015, "stake": 0.01, "tier": "price",
         "best": "fanduel", "beats_sharp": "draftkings",
         "books": [_q("fanduel", 0.004, 0.005), _q("draftkings", 0.0015, 0.018, 0.01)]}
    t = L._taken(b, _g(b))
    assert (t["book"], t["ev"], t["claim_ev"], t["claim_basis"]) == ("draftkings", 0.0015, 0.018, "price")


def test_other_only_side_claims_betmgm_price_edge():
    b = {"market": "Spread", "side": "home", "pick": "BBB -3", "odds": -110, "ev": -0.02, "stake": 0.0, "tier": None,
         "other_only": True, "best": "draftkings", "other_beats": {"book": "betmgm", "ev_line": 0.03},
         "books": [_q("draftkings", -0.02, -0.01), _q("betmgm", 0.05, 0.03, mine=False)]}
    t = L._taken(b, _g(b))
    assert (t["claim_ev"], t["claim_basis"]) == (0.03, "price")


def test_wind_bet_claims_the_bucket_edge_at_the_logged_book():
    q = _q("fanduel", -0.03, -0.035)
    b = {"market": "Total", "side": "under", "pick": "Under 44", "odds": -110, "ev": -0.03, "stake": 0.0, "tier": "wind",
         "best": "fanduel", "books": [q]}
    SH.bucket_stakes([_g(b)], None, {"eras": []}, 0.25, 0.03)        # no wind rate: no lift, no claim
    assert b["bucket_lift"] is None and L._taken(b, _g(b))["claim_basis"] == "model"
    b["bucket_lift"], b["bucket_book"], b["bucket_stake"] = 0.06, "fanduel", 0.005
    t = L._taken(b, _g(b))
    dec = float(O.american_to_decimal(-110))
    p = (-0.035 + 1) / dec + 0.06
    assert t["claim_basis"] == "bucket" and t["claim_ev"] == pytest.approx(p * dec - 1, abs=1e-4)
    assert t["claim_ev"] == SH.bucket_ev(q, 0.06) and t["claim_ev"] > 0 > t["ev"]


def test_opener_bet_the_model_sized_claims_the_model_ev():
    b = {"market": "Spread", "side": "home", "pick": "BBB -3", "odds": -110, "ev": 0.04, "stake": 0.01, "tier": "opener",
         "best": "draftkings", "bucket_lift": 0.05, "books": [_q("draftkings", 0.04, -0.01, 0.01)]}
    t = L._taken(b, _g(b))
    assert (t["claim_ev"], t["claim_basis"]) == (0.04, "model")


def test_new_columns_widen_an_old_file_as_text(tmp_path):
    path = tmp_path / "ledger.csv"
    old = L.COLS[:-2]
    first = ",".join(old) + "\n" + ",".join(["2026_14_X_Y|Spread|home", "2026-12-01 10:00", "2026", "14", "2026_14_X_Y", "1",
                                             "2026-12-06T18:00Z", "Spread", "home", "Y -3", "price", "draftkings", "-3.0",
                                             "-110.0", "-110.0", "0.0015", "0.01", "pinnacle", "3.0", "44.0", "3.5", "44.0"]) + "\n"
    path.write_text(first)
    b = {"market": "Spread", "side": "home", "pick": "BBB -3", "odds": -110, "ev": 0.0015, "stake": 0.01, "tier": "price",
         "best": "draftkings", "beats_sharp": "draftkings", "books": [_q("draftkings", 0.0015, 0.018, 0.01)]}
    assert L.record([_g(b)], 2026, KO, path) == 1
    lines = path.read_text().splitlines()
    assert lines[0] == ",".join(L.COLS)
    assert lines[1] == first.splitlines()[1] + ",,"                    # the old row's text is untouched
    r = pd.read_csv(path).iloc[1]
    assert (r["claim_ev"], r["claim_basis"]) == (0.018, "price")
    assert not L.widen_header(path, L.COLS)                              # already wide: no change


def _summary(tmp_path, led_rows, res_rows, disc_rows):
    lp, rp = tmp_path / "ledger.csv", tmp_path / "ledger_results.csv"
    pd.DataFrame(led_rows, columns=L.COLS).to_csv(lp, index=False)
    pd.DataFrame(res_rows, columns=L.RES_COLS).to_csv(rp, index=False)
    pd.DataFrame(disc_rows, columns=L.DISC_COLS).to_csv(L.discovery_path(lp), index=False)
    return L.summary(lp, rp)


def _row(rid, tier, ev, claim=None, basis=None):
    return {"row_id": rid, "flagged_at": "2026-12-01 10:00", "season": 2026, "week": 14, "game_id": rid.split("|")[0],
            "data_id": rid.split("|")[0], "kickoff": "2026-12-06T18:00Z", "market": "Spread", "side": "home", "pick": "Y -3", "tier": tier,
            "book": "draftkings", "line": -3.0, "odds": -110.0, "odds_net": -110.0, "ev": ev, "stake": 0.01, "anchor": "pinnacle",
            "anchor_spread": 3.0, "anchor_total": 44.0, "model_margin": 3.5, "model_total": 44.0, "claim_ev": claim, "claim_basis": basis}


def _res(rid, clv):
    return {"row_id": rid, "graded_at": "2026-12-07 10:00", "home_score": 24, "away_score": 17, "result": "W", "units": 0.91,
            "close_line": 3.5, "close_prob": 0.53, "clv": clv, "close_book": "pinnacle", "close_novig": 0.53}


def test_summary_rebuilds_old_price_claims_and_keeps_kinds_on_their_own_basis(tmp_path):
    s = _summary(tmp_path,
                 [_row("A|Spread|home", "price", 0.001), _row("B|Spread|home", "price", 0.002, 0.02, "price"),
                  _row("C|Spread|home", "opener", 0.03), _row("D|Spread|home", "wind", -0.03, 0.04, "bucket"),
                  _row("E|Spread|home", "model", 0.01, 0.01, "model")],
                 [_res("A|Spread|home", 0.02), _res("C|Spread|home", 0.0)],
                 [{"row_id": "A|Spread|home", "at": "x", "ref": "pinnacle", "flag_prob": 0.53, "disc": 0.004},
                  {"row_id": "C|Spread|home", "at": "x", "ref": "pinnacle", "flag_prob": 0.5, "disc": 0.01}])
    t = s["by_tier"]
    assert t["price"]["claimed_ev"] == pytest.approx(0.018) and t["price"]["claimed_n"] == 2 and t["price"]["claimed_basis"] == "price"
    assert t["price"]["model_ev"] == pytest.approx(0.0015)
    assert t["opener"]["claimed_ev"] is None and t["opener"]["model_ev"] == 0.03       # an old opener row has no bucket claim
    assert t["wind"]["claimed_ev"] == 0.04 and t["model"]["claimed_ev"] == 0.01
    a = next(r for r in s["rows"] if r["row_id"] == "A|Spread|home")
    assert (a["claim"], a["claim_basis"], a["claim_derived"]) == (pytest.approx(0.016), "price", True)
    assert s["all"]["claimed_basis"] == "mixed"


def test_best_bets_record_keeps_the_model_ev():
    x = pd.DataFrame({"ev": [0.01, 0.03], "result": ["W", "L"], "units": [0.9, -1.0], "stake": [0.01, 0.01], "clv": [0.0, 0.01]})
    r = L._rec(x)
    assert (r["claimed_ev"], r["claimed_basis"]) == (0.02, "model")


def test_bucket_stakes_writes_the_lift_the_ledger_claims_on():
    q = _q("draftkings", -0.03, -0.02)
    b = {"market": "Total", "side": "under", "pick": "Under 44", "odds": -110, "ev": -0.03, "stake": 0.0, "tier": "wind",
         "best": "draftkings", "books": [q]}
    assert SH.bucket_stakes([_g(b)], None, {"eras": [{"win_pct": 0.60}]}, 0.25, 0.03) == 1
    assert b["bucket_lift"] == pytest.approx((0.60 + SH.BREAKEVEN) / 2 - 0.5, abs=1e-4) and b["bucket_book"] == "draftkings"
    t = L._taken(b, _g(b))
    assert t["claim_basis"] == "bucket" and t["claim_ev"] == SH.bucket_ev(q, b["bucket_lift"]) > 0
