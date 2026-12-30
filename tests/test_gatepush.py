"""The release-gate push and the digest's gate lines (nflmodel/gatepush.py, second review F21)."""
import json
from pathlib import Path

from nflmodel import gatepush as G, sheet as S

ROOT = Path(__file__).resolve().parents[1]
STAT = {"n": 160, "clv": 0.009, "se": 0.006}
LOW = {"n": 160, "clv": 0.002, "se": 0.006}


def _cfb(stat, muted=None):
    """A college board's meta, written by the real rule."""
    return {"meta": {"price_rule": S.price_hold([], stat), "deriv_rule": S.deriv_hold([], None), "muted_tiers": muted or {}}}


def _nfl(spread, total=None):
    return {"meta": {"opener_rule": S.opener_hold([], {"Spread": spread, "Total": total}), "deriv_rule": S.deriv_hold([], None), "muted_tiers": {}}}


def test_no_change_sends_nothing():
    assert G.message(G.changes(_cfb(LOW), _cfb({**LOW, "n": 161})), "cfb") == ""


def test_a_forced_flip_sends_one_push_each_way():
    up = G.message(G.changes(_cfb(LOW), _cfb(STAT)), "cfb")
    assert up.splitlines()[0] == "College: price bets gate opened"
    assert "+0.9% ± 0.6% on 160 graded bets" in up and "carry a stake again" in up
    down = G.message(G.changes(_cfb(STAT), _cfb(LOW)), "cfb")
    assert down.splitlines()[0] == "College: price bets gate shut" and "tracked at no stake" in down


def test_openers_are_judged_per_market_and_a_released_total_still_has_no_stake():
    ch = G.changes(_nfl(LOW, LOW), _nfl(LOW, STAT))
    assert [h for h, _ in ch] == ["opener totals gate opened"]
    assert "still carry no stake" in ch[0][1] and "carry a stake again" not in ch[0][1]
    two = G.message(G.changes(_nfl(LOW, LOW), _nfl(STAT, STAT)), "nfl")
    assert two.splitlines()[0] == "NFL: 2 stake gates changed" and "Opener spreads gate opened" in two


def test_an_unreadable_record_is_called_a_fault():
    ch = G.changes(_nfl(STAT), _nfl(None))
    assert ch[0][0] == "opener spreads gate shut" and "fault, not a result" in ch[0][1]


def test_a_rule_only_one_board_carries_is_not_a_change():
    bare = {"meta": {}}
    assert G.changes(bare, _cfb(STAT)) == [] and G.changes(_cfb(STAT), bare) == [] and G.changes({}, {}) == []


def test_the_stake_guard_turning_on_and_off_is_reported():
    m = {"wind": "closing line value -3.0% ± 1.0% over 60 graded bets"}
    on, off = G.changes(_cfb(LOW), _cfb(LOW, m)), G.changes(_cfb(LOW, m), _cfb(LOW))
    assert on[0][0] == "wind bets stake turned off" and "-3.0%" in on[0][1] and off[0][0] == "wind bets stake guard lifted"


def test_status_lists_every_gate_with_its_distance():
    s = G.status(_nfl({"n": 62, "clv": -0.0067, "se": 0.0171}, {"n": 10, "clv": -0.0716, "se": 0.054}), "nfl")
    assert s == ["NFL opener spreads: held at no stake, closing line value -0.7% ± 1.7% on 62 graded bets; needs an average above +1.7%",
                 "NFL opener totals: held at no stake, closing line value -7.2% ± 5.4% on 10 graded bets; needs 40 more graded bets and an average above +5.4%",
                 "NFL team totals and first halves: held at no stake, no graded bets with a closing line value; needs 50 more graded bets"]
    assert G.status(_cfb(STAT), "cfb")[0] == "College price bets: open, closing line value +0.9% ± 0.6% on 160 graded bets"


def test_every_rule_in_the_built_boards_is_read():
    """A new `<name>_rule` in meta must be added to gates(), or it would open and shut unannounced."""
    known = {"price_rule", "opener_rule", "deriv_rule"}
    for p in G.PATHS.values():
        m = json.loads(p.read_text())["meta"]
        assert {k for k, v in m.items() if k.endswith("_rule") and isinstance(v, dict)} <= known
        assert G.gates({"meta": m})


def test_command_writes_only_on_a_change(tmp_path):
    b, a, out = tmp_path / "b.json", tmp_path / "a.json", tmp_path / "push.txt"
    b.write_text(json.dumps(_cfb(LOW))), a.write_text(json.dumps(_cfb(LOW)))
    assert G.main(["--league", "cfb", "--before", str(b), "--after", str(a), "--push", str(out)]) == 0 and not out.exists()
    a.write_text(json.dumps(_cfb(STAT)))
    G.main(["--league", "cfb", "--before", str(b), "--after", str(a), "--push", str(out)])
    assert out.read_text().startswith("College: price bets gate opened\n")
    assert G.main(["--league", "cfb", "--before", str(tmp_path / "none.json"), "--push", str(out)]) == 0


def test_both_board_builds_run_it_after_the_board_is_pushed():
    for wf, lg in (("update.yml", "nfl"), ("update-cfb.yml", "cfb")):
        t = (ROOT / ".github/workflows" / wf).read_text()
        assert t.index("name: Commit the result") < t.index(f"nflmodel.gatepush --league {lg} --before")


def _ledger(tmp_path, clv, n=50, stake="0.01", at="2027-09-10 12:00", tier="price", market="Moneyline", anchor="pinnacle"):
    import pandas as pd
    ids = [f"2027_02_A{i}_B{i}|{market}|home" for i in range(n)]
    pd.DataFrame({"row_id": ids, "game_id": [i.split("|")[0] for i in ids], "season": "2027", "week": "2", "kickoff": "2027-09-11T17:00Z", "flagged_at": at,
                  "market": market, "tier": tier, "book": "draftkings", "stake": stake, "anchor": anchor}).to_csv(tmp_path / "ledger.csv", index=False)
    pd.DataFrame({"row_id": ids, "clv": [clv + (0.01 if i % 2 else -0.01) for i in range(n)]}).to_csv(tmp_path / "ledger_results.csv", index=False)
    return tmp_path


def test_the_reversal_condition_is_raised_below_zero_on_50_staked_bets(tmp_path):
    assert "NEEDS RYAN" in G.review("cfb", _ledger(tmp_path, -0.005))[0]
    assert "NEEDS RYAN" not in G.review("cfb", _ledger(tmp_path, 0.005))[0]
    assert "NEEDS RYAN" not in G.review("cfb", _ledger(tmp_path, -0.005, n=48))[0]
    assert "NEEDS RYAN" in G.review("nfl", _ledger(tmp_path, -0.005, tier="opener", market="Spread"))[0]


def test_held_bets_and_bets_from_before_the_decision_are_not_counted(tmp_path):
    assert G.review("cfb", _ledger(tmp_path, -0.005, stake="0.0")) == []
    assert G.review("cfb", _ledger(tmp_path, -0.005, at="2026-12-01 12:00")) == []


def test_a_record_that_cant_be_read_says_so(tmp_path):
    assert "couldn't be counted" in G.review("cfb", tmp_path / "none")[0]
