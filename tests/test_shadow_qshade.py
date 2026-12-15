"""Fix H14 (Dec 14, 2026): the shadow log carries the NFL Questionable shade (play_chance and the
shaded stats), so the live row nfl-questionable-shade has a usable shadow column."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import shadow_columns as S  # noqa: E402


def test_extract_logs_the_questionable_shade(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    payload = {"meta": {"season": 2026}, "slate": {"weeks": [], "games": [{"id": "g", "kickoff": "2030-01-01T18:00Z"}]},
               "players": {"players": [
                   {"game": "g", "id": "wr", "proj": {"rec_yds": 60.0}, "play_chance": 0.8, "proj_ev": {"rec_yds": 54.2}},
                   {"game": "g", "id": "rb", "proj": {"rush_yds": 50.0}}]}}
    data_f = S.LEAGUE_DOCS["nfl"][0]
    (docs / data_f).parent.mkdir(parents=True, exist_ok=True)
    (docs / data_f).write_text(json.dumps(payload))
    monkeypatch.setattr(S, "ROOT", tmp_path)
    out = S.extract("nfl", now=0)
    assert out["player|g|wr|play_chance"] == 0.8 and out["player|g|wr|ev_rec_yds"] == 54.2
    assert out["player|g|wr|rec_yds"] == 60.0
    assert not any(k.startswith("player|g|rb|ev_") or k == "player|g|rb|play_chance" for k in out)
