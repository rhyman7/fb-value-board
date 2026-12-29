"""The college Props section's builder (nflmodel/cfbpropboard.py)."""
import pandas as pd

from nflmodel import cfbpropboard as CB


def test_target_share_from_reception_share():
    pay = {"players": {"players": [{"id": "1", "why": {"rec_share": 0.24, "rec_share_hist": 0.2}},
                                   {"id": "2", "why": {"tgt_share": 0.1, "rec_share": 0.3}},
                                   {"id": "3", "why": None}]}}
    out = CB.with_target_share(pay)
    w = [p["why"] for p in out["players"]["players"]]
    assert w[0]["tgt_share"] == 0.24 and w[0]["tgt_share_hist"] == 0.2
    assert w[1]["tgt_share"] == 0.1                      # a real target share is kept
    assert "tgt_share" not in (pay["players"]["players"][0]["why"])   # the original is untouched


def test_grade_over_push_void():
    acts = {"2026_10_A_B": {"7": {"rec_yds": 60.0, "rush_td": 0.0, "rec_td": 1.0}}}
    full = {"2026_10_A_B"}
    r = {"game_id": "2026_10_A_B", "player_id": "7", "stat": "rec_yds", "line": 59.5}
    assert CB._grade(r, acts, full) == (60.0, "win")
    assert CB._grade({**r, "line": 60.0}, acts, full) == (60.0, "push")
    assert CB._grade({**r, "stat": "anytime_td", "line": 0.5}, acts, full) == (1.0, "win")
    assert CB._grade({**r, "player_id": "8"}, acts, full) == (None, "void")          # didn't play
    assert CB._grade({**r, "player_id": "8"}, acts, set()) == (None, None)            # not fully graded yet
    assert CB._grade({**r, "game_id": "2026_10_C_D"}, acts, full) == (None, None)     # not played


def test_lines_fair_chances():
    rows = []
    for b, o, u in (("draftkings", -110, -110), ("fanduel", -120, 100)):
        rows += [dict(snapshot="t", event_id="e", commence="2026-11-07T20:00:00Z", book=b, market="player_reception_yds",
                      player="A B", side="over", line=50.5, price=o, stat="rec_yds", alt=False, nn="a b"),
                 dict(snapshot="t", event_id="e", commence="2026-11-07T20:00:00Z", book=b, market="player_reception_yds",
                      player="A B", side="under", line=50.5, price=u, stat="rec_yds", alt=False, nn="a b")]
    rows.append(dict(snapshot="t", event_id="e", commence="2026-11-07T20:00:00Z", book="fanduel", market="player_reception_yds_alternate",
                     player="A B", side="over", line=29.5, price=-400, stat="rec_yds", alt=True, nn="a b"))
    x = CB._lines(pd.DataFrame(rows), {"e": "2026_10_A_B"}).set_index("line")
    assert 0.5 < x.loc[50.5, "fair_over"] < 0.53
    assert x.loc[50.5, "game_id"] == "2026_10_A_B"
    assert 0.5 < x.loc[29.5, "fair_over"] < 0.8 and '"fanduel":[-400,null]' in x.loc[29.5, "books"]


def test_parlays_college_legs_use_reception_share(monkeypatch):
    """parlays.cfb_prop_legs reads players through with_target_share."""
    from nflmodel import parlays as PL, propmarket as PM
    seen = {}

    def fake(payload):
        seen["why"] = payload["players"]["players"][0]["why"]
        return pd.DataFrame()
    monkeypatch.setattr(PM, "board_players", fake)
    pay = {"players": {"players": [{"id": "1", "why": {"rec_share": 0.3}}]}, "slate": {"games": []}}
    assert PL.cfb_prop_legs(pay, None, {}, None) == []
    assert seen["why"]["tgt_share"] == 0.3


def test_upcoming_games_show_latest_prices_record_stays_first_seen(monkeypatch, tmp_path):
    """Open item S8 (Dec 16, 2026): an upcoming game's rows come from its newest snapshot; a played
    game keeps its first-seen row; the week's summary is built from the log only."""
    base = dict(season=2026, week=20, event_id="e", player_id="7", player="A B", team="A", pos="WR",
                stat="rec_yds", market="player_reception_yds", alt=False, proj=50.0, p_push=0.0)
    first_up = dict(base, logged="2026-12-15 06:10", snapshot="s1", game_id="2026_20_A_B", commence="2026-12-20T20:00:00Z",
                    line=50.5, p_over=0.5, p_under=0.5, fair_over=0.40, books='{"fanduel":[150,-180]}')
    played = dict(base, logged="2026-12-14 06:10", snapshot="s0", game_id="2026_20_C_D", event_id="f", commence="2026-12-14T20:00:00Z",
                  line=40.5, p_over=0.6, p_under=0.4, fair_over=0.5, books='{"fanduel":[-110,-110]}')
    log = pd.DataFrame([first_up, played])[CB.LOG_COLS]
    latest = pd.DataFrame([dict(first_up, logged="2026-12-16 21:00", line=50.5, p_over=0.45, p_under=0.55, fair_over=0.48,
                                books='{"fanduel":[110,-140]}'),
                           dict(first_up, logged="2026-12-16 21:00", line=55.5, p_over=0.4, p_under=0.6, fair_over=0.42,
                                books='{"fanduel":[130,-160]}')])[CB.LOG_COLS]
    monkeypatch.setattr(CB, "read_log", lambda: log)
    monkeypatch.setattr(CB, "latest", lambda payload, model, now: (latest, "2026-12-16 21:00"))
    monkeypatch.setattr(CB, "_closing", lambda season, now: ({}, {}))
    monkeypatch.setattr(CB, "_actuals", lambda season, week: ({}, set()))
    import datetime as dt, json
    CB.build(now=dt.datetime(2026, 12, 16, 23, tzinfo=dt.timezone.utc), out_dir=tmp_path, payload={}, model=object())
    w = json.loads((tmp_path / "2026_w20.json").read_text())
    assert w["view"] == "latest_upcoming" and w["priced_at"] == "2026-12-16 21:00"
    assert w["times"] == "UTC"
    up = {p["L"]: p for p in w["props"] if p["g"] == "2026_20_A_B"}
    assert set(up) == {50.5, 55.5} and up[50.5]["bk"] == {"fanduel": [110, -140]} and up[50.5]["fo"] == 0.48
    old = [p for p in w["props"] if p["g"] == "2026_20_C_D"]
    assert len(old) == 1 and old[0]["bk"] == {"fanduel": [-110, -110]}
    assert w["summary"]["props"] == 2                    # the summary counts the log's rows, not the shown ones
    # without payload and model the page is first-seen only, as before
    CB.build(now=dt.datetime(2026, 12, 16, 23, tzinfo=dt.timezone.utc), out_dir=tmp_path)
    w = json.loads((tmp_path / "2026_w20.json").read_text())
    assert "view" not in w and [p["bk"] for p in w["props"] if p["g"] == "2026_20_A_B"] == [{"fanduel": [150, -180]}]
