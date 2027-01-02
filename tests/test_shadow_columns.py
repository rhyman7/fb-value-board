"""Shadow columns (fix D1): which columns each board gets, the merge's re-basing, the reader's snapshots."""
import csv
import gzip
import io
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import shadow_columns as S  # noqa: E402
import shadow_read as SR  # noqa: E402


def _list():
    return {"applied": [
        {"id": "a", "flip": {"boards": ["nfl"], "edits": [{"file": "x", "find": "1", "to": "0"}]}},
        {"id": "b", "flip": {"boards": ["nfl", "cfb"], "edits": [{"file": "y", "find": "1", "to": "0"}]},
         "shadow": {"off": {"copy": {"p.json": "params/p_off.json"}, "copy_boards": ["nfl"], "edits": []},
                    "variants": [{"name": "2025-on", "boards": ["nfl"], "copy": {"p.json": "params/p25.json"}}]}},
        {"id": "c", "flip": {"skip": "no switch"}},
        {"id": "d", "flip": {"boards": ["nfl"], "needs": ["pff"], "edits": []}},
    ], "waiting": [
        {"id": "w", "status": "waiting", "flip": {"boards": ["cfb"], "edits": [{"file": "z", "find": "F", "to": "T"}]}},
    ]}


def test_columns_nfl():
    cols, notes = S.columns(_list(), "nfl", pff=False)
    names = [c["col"] for c in cols]
    assert names == ["a", "b", "b@2025-on", "all_off"]
    b = cols[1]
    assert b["copy"] == {"p.json": "params/p_off.json"} and b["dir"] == "off"
    assert cols[-1]["copy"] == {"p.json": "params/p_off.json"} and len(cols[-1]["flips"]) == 2
    assert any("c: no column" in n for n in notes) and any("d: skipped" in n for n in notes)


def test_columns_cfb_waiting_on_and_copy_scoped():
    cols, _ = S.columns(_list(), "cfb", pff=True)
    by = {c["col"]: c for c in cols}
    assert by["w"]["dir"] == "on"
    assert by["b"]["copy"] == {}                      # the NFL file copy is NFL-only
    assert len(by["all_off"]["flips"]) == 1           # waiting rows stay off in all_off
    assert "b@2025-on" not in by


def _part(path, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(S.FIELDS)
    for col, k, v in rows:
        kind, rest = k.split("|", 1)
        key, qty = rest.rsplit("|", 1)
        w.writerow(["2026-12-04T13:31:00Z", col, kind, key, qty, "" if v is None else v])
    path.write_bytes(gzip.compress(buf.getvalue().encode()))


def _meta(path, shard, cols):
    path.write_text(json.dumps({"board": "nfl", "season": 2026, "week": 14, "built": "2026-12-04T13:31:00Z",
                                "shard": shard, "sha": "abc", "pff": True, "columns": cols,
                                "status": [[c, "OK", ""] for c in cols], "notes": [], "live_numbers": 2,
                                "match_published": 1.0}))


def test_merge_keeps_each_column_on_its_own_shard_baseline(tmp_path):
    parts, log = tmp_path / "parts", tmp_path / "log"
    parts.mkdir()
    log.mkdir()
    g1, g2 = "game|G1|proj_margin", "game|G2|proj_margin"
    ko = "game|G1|kickoff", "game|G2|kickoff"
    t = pd.Timestamp("2026-12-06T18:00:00Z").timestamp()
    _part(parts / "nfl_1of2.csv.gz", [("live", ko[0], t), ("live", ko[1], t), ("live", g1, 3.0), ("live", g2, -1.0),
                                       ("a", g1, 2.5)])
    _meta(parts / "nfl_1of2.json", "1/2", ["a"])
    # shard 2's runner rounds G2 differently (-1.01); its column moved only G1
    _part(parts / "nfl_2of2.csv.gz", [("live", ko[0], t), ("live", ko[1], t), ("live", g1, 3.0), ("live", g2, -1.01),
                                       ("b", g1, 4.0)])
    _meta(parts / "nfl_2of2.json", "2/2", ["b"])
    S.merge(parts, log)
    d = pd.read_csv(log / "nfl" / "2026_w14.csv.gz")
    got = {(r.col, r.key, r.qty): r.value for r in d.itertuples()}
    assert got[("live", "G2", "proj_margin")] == -1.0 and got[("live@2", "G2", "proj_margin")] == -1.01
    assert ("b", "G2", "proj_margin") not in got                    # no drift logged as an effect
    assert got[("shard", "b", "shard")] == 2.0
    b = SR.load(log, "nfl", "b", kind="game", qty="proj_margin").set_index("key")
    assert b.loc["G2", "live"] == -1.01 and b.loc["G2", "shadow"] == -1.01
    assert b.loc["G1", "live"] == 3.0 and b.loc["G1", "shadow"] == 4.0
    a_ = SR.load(log, "nfl", "a", kind="game", qty="proj_margin").set_index("key")
    assert a_.loc["G2", "live"] == -1.0 and a_.loc["G1", "shadow"] == 2.5
    rc = pd.read_csv(log / "runs_columns.csv")
    assert set(rc["col"]) == {"a", "b"}


def test_reader_snapshots(tmp_path):
    log = tmp_path / "log"
    (log / "nfl").mkdir(parents=True)
    ko = pd.Timestamp("2026-12-06T18:00:00Z")          # Sunday 1 PM ET
    rows = []
    for built, v in (("2026-12-04T13:31:00Z", 1.0), ("2026-12-05T13:31:00Z", 2.0), ("2026-12-06T13:31:00Z", 3.0),
                     ("2026-12-06T19:00:00Z", 9.0)):
        rows += [[built, "live", "game", "G", "kickoff", ko.timestamp()], [built, "live", "game", "G", "proj_margin", v],
                 [built, "a", "game", "G", "proj_margin", v + 0.5]]
    pd.DataFrame(rows, columns=S.FIELDS).to_csv(log / "nfl" / "2026_w14.csv.gz", index=False, compression="gzip")
    last = SR.load(log, "nfl", "a", kind="game", qty="proj_margin", snap="last")
    assert list(last["live"]) == [3.0] and list(last["shadow"]) == [3.5]   # the build after kickoff is ignored
    fri = SR.load(log, "nfl", "a", kind="game", qty="proj_margin", snap="friday")
    assert list(fri["live"]) == [1.0]                                       # Friday Dec 4 build
    sat = SR.load(log, "nfl", "a", kind="game", qty="proj_margin", snap="hours:24")
    assert list(sat["live"]) == [2.0]


def test_reader_flags_drift_from_the_shard_control(tmp_path):
    """A number the shard's noop@<k> control changed in a build is drift, not the column's effect (Dec 7, 2026)."""
    log = tmp_path / "log"
    (log / "nfl").mkdir(parents=True)
    ko = pd.Timestamp("2026-12-13T18:00:00Z")
    b = "2026-12-11T13:31:00Z"
    rows = [[b, "live", "game", g, "kickoff", ko.timestamp()] for g in ("G", "H")]
    rows += [[b, "live", "game", "G", "proj_total", 44.0], [b, "live", "game", "H", "proj_total", 47.0],
             [b, "a", "game", "G", "proj_total", 44.5], [b, "a", "game", "H", "proj_total", 47.6],
             [b, "shard", "meta", "a", "shard", 2.0], [b, "live@2", "game", "H", "proj_total", 47.0],
             [b, "noop@2", "game", "H", "proj_total", 47.6], [b, "noop@1", "game", "G", "proj_total", 44.5]]
    pd.DataFrame(rows, columns=S.FIELDS).to_csv(log / "nfl" / "2026_w15.csv.gz", index=False, compression="gzip")
    got = SR.load(log, "nfl", "a", kind="game", qty="proj_total").set_index("key")
    assert not got.loc["G", "drift"]          # noop@1 is shard 1's control, not this column's shard
    assert got.loc["H", "drift"]              # shard 2's control moved H the same way: drift


def test_run_adds_a_control_column_per_shard():
    import inspect
    src = inspect.getsource(S.run)
    assert 'f"noop@{i}"' in src and '"dir": "control"' in src


# fix G2 (Dec 15, 2026): all_off holds only the rows January judges; combo holds a named set

def _list_g2(combo=None):
    d = _list()
    d["applied"].append({"id": "ol", "kept": "fix", "flip": {"boards": ["nfl"], "edits": [{"file": "o", "find": "1", "to": "0"}]}})
    d["fitted"] = [{"id": "f", "flip": {"boards": ["nfl"], "edits": [{"file": "f", "find": "1", "to": "0"}]}}]
    if combo is not None:
        d["recheck"] = {"combo": {"rows": combo}}
    return d


def test_all_off_leaves_out_fitted_values_and_data_fixes():
    cols, _ = S.columns(_list_g2(), "nfl", pff=False)
    by = {c["col"]: c for c in cols}
    assert "f" in by and "ol" in by                      # each still gets its own column
    files = [e["file"] for fl in by["all_off"]["flips"] for e in fl.get("edits", [])]
    assert files == ["x"]                                # a's edit; b's shadow.off has none; not o or f
    assert len(by["all_off"]["flips"]) == 2 and "combo" not in by


def test_combo_stacks_only_the_named_rows():
    cols, _ = S.columns(_list_g2(["a", "b"]), "nfl", pff=False)
    by = {c["col"]: c for c in cols}
    assert [c["col"] for c in cols][-2:] == ["all_off", "combo"]
    assert len(by["combo"]["flips"]) == 2 and by["combo"]["copy"] == {"p.json": "params/p_off.json"}
    cols, _ = S.columns(_list_g2(["a"]), "cfb", pff=True)  # a is NFL-only: no combo column on the college board
    assert "combo" not in {c["col"] for c in cols}


def test_reach_check_rejects_a_combo_row_january_doesnt_judge():
    import whats_live_reach as R
    bad = R.static_problems({"applied": [{"id": "ol", "kept": "fix", "flip": {"skip": "x"}}],
                             "recheck": {"combo": {"rows": ["ol", "nope"]}}})
    assert any("ol, which the January recheck doesn't judge" in b for b in bad)
    assert any("nope, which isn't a live row" in b for b in bad)


def test_live_combo_rows_are_judged_rows():
    data = json.loads((Path(__file__).resolve().parent.parent / "data" / "whats_live.json").read_text())
    rows = {e["id"]: e for e in data["applied"]}
    for rid in S.combo_rows(data):
        assert rid in rows and S.judged(dict(rows[rid], _sec="applied")), rid


def test_merge_leaves_out_a_game_that_kicked_off_before_the_run_ended(tmp_path):
    """Second review F6 (Dec 23, 2026): the builds drop a game's market at its kickoff, so a run still going
    then leaves the game out and the reader uses the run before it."""
    log = tmp_path / "log"
    log.mkdir()
    early, late = pd.Timestamp("2026-12-27T18:00:00Z").timestamp(), pd.Timestamp("2026-12-27T21:05:00Z").timestamp()
    for i, (built, secs, v) in enumerate((("2026-12-27T14:20:00Z", 2400, 1.0), ("2026-12-27T17:05:00Z", 3400, 2.0))):
        parts = tmp_path / f"parts{i}"
        parts.mkdir()
        _part(parts / "nfl_1of1.csv.gz", [("live", "game|G1|kickoff", early), ("live", "game|G2|kickoff", late),
                                           ("live", "game|G1|proj_margin", v), ("live", "game|G2|proj_margin", v),
                                           ("live", "prop|G1|p1|rec|4.5|main|p_over", 0.5), ("live", "corr|nfl:a|rho", 0.1),
                                           ("a", "game|G1|proj_margin", v + 9), ("a", "game|G2|proj_margin", v + 0.5)])
        _meta(parts / "nfl_1of1.json", "1/1", ["a"])
        m = json.loads((parts / "nfl_1of1.json").read_text())
        (parts / "nfl_1of1.json").write_text(json.dumps({**m, "built": built, "seconds": secs}))
        S.merge(parts, log)
    d = pd.read_csv(log / "nfl" / "2026_w14.csv.gz")
    second = d[d["built"] == "2026-12-27T17:05:00Z"]            # ended 18:01:40, after G1 kicked off
    assert not second["key"].str.startswith("G1").any() and (second["kind"] == "corr").any()
    got = SR.load(log, "nfl", "a", kind="game", qty="proj_margin").set_index("key")
    assert got.loc["G1", "live"] == 1.0 and got.loc["G1", "shadow"] == 10.0     # the 14:20 run
    assert got.loc["G2", "live"] == 2.0 and got.loc["G2", "shadow"] == 2.5      # the 17:05 run
    assert "G1" in pd.read_csv(log / "runs.csv")["notes"].iloc[-1]
    assert SR.age_line(got.reset_index()) == ("build age at kickoff: median 3.8 h over 2 games; 0 under 1.5 h, "
                                              "2 under 6 h, 0 12 h or more")


def test_extract_prices_college_receivers_with_their_reception_share(tmp_path, monkeypatch):
    """Outstanding tracker L18: the log must price a college receiver as the college Props page does."""
    import numpy as np
    from nflmodel import cfbpropboard as CB, parlays, propmarket as PM, props as P
    pl = {"id": "1", "name": "A B", "pos": "WR", "team": "X", "opp": "Y", "game": "2026_20_X_Y", "week": 20, "status": None,
          "proj": {"receptions": 5.0, "rec_yds": 65.0, "rec_td": 0.4, "rush_td": 0.0}, "td_any": 0.3,
          "why": {"rec_share": 0.28, "car_share": 0.0, "att_share": 0.0, "games": 8.0}}
    pay = {"meta": {"season": 2026, "week": 20}, "players": {"players": [pl]},
           "slate": {"weeks": [20], "games": [{"id": "2026_20_X_Y", "kickoff": "2027-01-09T20:00:00Z"}]}}
    d = tmp_path / "docs" / "cfb" / "props"
    d.mkdir(parents=True)
    (tmp_path / "docs" / "cfb" / "data.json").write_text(json.dumps(pay))
    (d / "2026_w20.json").write_text(json.dumps({"props": [{"g": "2026_20_X_Y", "id": "1", "s": "rec_yds", "L": 75.5, "alt": False}]}))
    monkeypatch.setattr(S, "ROOT", tmp_path)
    got = S.extract("cfb", now=0.0)["prop|2026_20_X_Y|1|rec_yds|75.5|main|p_over"]
    model = P.PropModel.load(parlays.prop_params_path("cfb"))
    page = model.probs(PM.board_players(CB.with_target_share(pay)), "rec_yds", "WR", np.array([75.5]))[0][0]
    bare = model.probs(PM.board_players(pay), "rec_yds", "WR", np.array([75.5]))[0][0]
    assert abs(got - page) < 1e-4 and abs(got - bare) > 0.05
