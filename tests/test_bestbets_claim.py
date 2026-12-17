"""Best Bets record Claimed EV (Master tracker M6, Dec 17, 2026): card entries save the edge that
made the bet (ledger._claim, the Live record's rule from fix H6); older entries keep empty fields."""
import datetime as dt

import pandas as pd

from nflmodel import bestbets as B, ledger as L

OLD_HEADER = ["row_id", "at", "season", "week", "game_id", "data_id", "kickoff", "market", "side", "pick", "tier",
              "book", "line", "odds", "odds_net", "ev", "stake", "anchor_spread", "anchor_total", "on_card"]


def _game(tier="price", stake=0.01):
    q = {"book": "draftkings", "line": 3.5, "odds": -110, "odds_net": -110, "ev": 0.01, "ev_line": 0.031, "stake": stake}
    b = {"market": "Spread", "side": "home", "pick": "HOU +3.5", "tier": tier, "odds": -110, "ev": 0.01,
         "stake": stake, "book": "draftkings", "books": [q]}
    return {"id": "2026_16_KC_HOU", "week": 16, "market": {"spread": -3.5, "total": 44.5}, "model": {"margin": 0, "total": 44},
            "bets": [b], "anchor": "pinnacle"}


def test_record_saves_claim_and_widens_old_file(tmp_path, monkeypatch):
    path = tmp_path / "bestbets.csv"
    path.write_text(",".join(OLD_HEADER) + "\n" + "2026_15_A_B|Spread|home,2026-12-10 12:00,2026,15,2026_15_A_B,2026_15_A_B,"
                    "2026-12-14T18:00Z,Spread,home,B +3,opener,fanduel,3,-105,-105,0.03,0.01,-3,44,1\n")
    g = _game()
    monkeypatch.setattr(L, "sheet_bets", lambda game: game["bets"])
    monkeypatch.setattr(L, "_taken", lambda b, game: {**{k: b["books"][0][k] for k in ("book", "line", "odds", "odds_net", "ev")},
                                                       **L._claim(b, b["books"][0])})
    now = dt.datetime(2026, 12, 17, 20, tzinfo=dt.timezone.utc)
    B.record([g], 2026, {g["id"]: pd.Timestamp("2026-12-21T18:00Z")}, path, "nfl", now)
    lines = path.read_text().splitlines()
    assert lines[0].split(",") == B.COLS
    assert lines[1].endswith(",1,,")                          # the old row gains empty claim fields, nothing else
    df = B._read(path)
    new = df[df["game_id"] == g["id"]].iloc[0]
    assert new["claim_basis"] == "price" and abs(float(new["claim_ev"]) - 0.031) < 1e-9


def test_entry_without_claim_gets_one_refresh(tmp_path, monkeypatch):
    path = tmp_path / "bestbets.csv"
    g = _game()
    monkeypatch.setattr(L, "sheet_bets", lambda game: game["bets"])
    monkeypatch.setattr(L, "_taken", lambda b, game: {**{k: b["books"][0][k] for k in ("book", "line", "odds", "odds_net", "ev")},
                                                       **L._claim(b, b["books"][0])})
    ko = {g["id"]: pd.Timestamp("2026-12-21T18:00Z")}
    now = dt.datetime(2026, 12, 17, 20, tzinfo=dt.timezone.utc)
    pd.DataFrame([{**{c: None for c in OLD_HEADER}, "row_id": f"{g['id']}|Spread|home", "at": "2026-12-17 19:00", "season": 2026,
                   "week": 16, "game_id": g["id"], "data_id": g["id"], "kickoff": "2026-12-21T18:00Z", "market": "Spread",
                   "side": "home", "pick": "HOU +3.5", "tier": "price", "book": "draftkings", "line": 3.5, "odds": -110,
                   "odds_net": -110, "ev": 0.01, "stake": 0.01, "on_card": 1}], columns=OLD_HEADER).to_csv(path, index=False)
    assert B.record([g], 2026, ko, path, "nfl", now) == 1     # same quote, but no claim yet: one new entry
    assert B.record([g], 2026, ko, path, "nfl", now) == 0     # then nothing until book, line, price or stake change


def test_summary_rows_carry_claim_or_none(tmp_path):
    path, res = tmp_path / "bestbets.csv", tmp_path / "bestbets_results.csv"
    rows = [{**{c: None for c in B.COLS}, "row_id": f"g{i}|Spread|home", "at": "2026-12-10 12:00", "season": 2026, "week": 15,
             "game_id": f"g{i}", "data_id": f"g{i}", "kickoff": "2026-12-14T18:00Z", "market": "Spread", "side": "home",
             "pick": "X", "tier": "price", "book": "fanduel", "line": 3, "odds": -110, "odds_net": -110, "ev": 0.02,
             "stake": 0.01, "on_card": 1, "claim_ev": c, "claim_basis": bas} for i, (c, bas) in enumerate([(0.04, "price"), (None, None)])]
    pd.DataFrame(rows, columns=B.COLS).to_csv(path, index=False)
    s = B.summary(path, res, dt.datetime(2026, 12, 17, tzinfo=dt.timezone.utc))
    by = {r["row_id"]: r for r in s["rows"]}
    assert by["g0|Spread|home"]["claim_ev"] == 0.04 and by["g0|Spread|home"]["claim_basis"] == "price"
    assert by["g1|Spread|home"]["claim_ev"] is None and by["g1|Spread|home"]["claim_basis"] is None
    assert s["all"]["claimed_ev"] == 0.02                    # the tiles keep the model's EV, as before


def test_card_needs_a_stake():
    """Master tracker M45 (Dec 17, 2026): only a tiered bet that carries a stake is on the card."""
    staked, tracked = _game(stake=0.01)["bets"][0], _game(stake=0.0)["bets"][0]
    assert B.on_card(staked, "cfb") and not B.on_card(tracked, "cfb")
    model = {**staked, "tier": "model"}
    assert B.on_card(model, "cfb") and not B.on_card(model, "nfl")
