"""sheet.deriv_hold / price_release_stat(markets=): derivatives tracked at no stake until their own
CLV at Ryan's books is above zero by 1 SE on 50+ graded bets (Ryan, Dec 17, 2026)."""
import pandas as pd

from nflmodel import sheet as S


def games():
    d = {"market": "Team total", "side": "home_over", "tier": "price", "stake": 0.012, "bucket_stake": 0.0,
         "books": [{"book": "fanduel", "stake": 0.012}, {"book": "draftkings", "stake": 0.0}]}
    main = {"market": "Spread", "side": "home", "tier": "price", "stake": 0.01, "books": [{"book": "fanduel", "stake": 0.01}]}
    other = {"market": "1H Total", "side": "over", "tier": None, "stake": 0.0, "books": []}
    return [{"bets": [main], "derivs": [d, other]}]


def test_held_until_released():
    g = games()
    r = S.deriv_hold(g, {"n": 10, "clv": 0.03, "se": 0.01})          # under 50 bets: held
    d, other, main = g[0]["derivs"][0], g[0]["derivs"][1], g[0]["bets"][0]
    assert r["state"] == "tracked"
    assert d["stake"] == 0 and d["price_hold"] and d["deriv_hold"] and d["tracked"] and d["tier"] == "price"
    assert all(q["stake"] == 0 for q in d["books"])
    assert main["stake"] == 0.01 and "price_hold" not in main            # main markets untouched
    assert "deriv_hold" not in other                                       # no tier, nothing to hold


def test_released_leaves_stakes():
    g = games()
    r = S.deriv_hold(g, {"n": 60, "clv": 0.02, "se": 0.01})
    assert r["state"] == "staked" and g[0]["derivs"][0]["stake"] == 0.012
    assert S.deriv_hold(games(), {"n": 60, "clv": 0.005, "se": 0.01})["state"] == "tracked"   # under 1 SE
    assert S.deriv_hold(games(), None)["state"] == "tracked"


def test_release_stat_reads_derivative_rows_only(tmp_path):
    led = pd.DataFrame([
        {"row_id": f"g{i}|{m}|s", "game_id": f"g{i}", "market": m, "tier": "price", "anchor": "pinnacle", "book": "fanduel"}
        for i in range(4) for m in ("Spread", "Team total")])
    res = pd.DataFrame({"row_id": led["row_id"], "clv": [0.10 if "Spread" in r else -0.02 for r in led["row_id"]]})
    led.to_csv(tmp_path / "ledger.csv", index=False)
    res.to_csv(tmp_path / "ledger_results.csv", index=False)
    all_ = S.price_release_stat(tmp_path / "ledger.csv", tmp_path / "ledger_results.csv")
    der = S.price_release_stat(tmp_path / "ledger.csv", tmp_path / "ledger_results.csv", markets=S.DERIV_MARKETS)
    assert all_["n"] == 8 and der["n"] == 4 and der["clv"] == -0.02
    g = games()
    assert S.apply_deriv_rule(g, tmp_path)["state"] == "tracked" and g[0]["derivs"][0]["deriv_hold"]
