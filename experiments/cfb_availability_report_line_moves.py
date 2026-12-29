"""Do college lines still move after an availability report? (read-only check, Dec 29, 2026)

    PFF_DATA_DIR=<pff-data clone> python experiments/cfb_availability_report_line_moves.py

Plan (saved before any line move around a report was computed): Project doc
claude/plan-cfb-availability-report-line-moves-check-2026-12-29.md. Not a model test: it can keep
nothing. No board, model, stake, record or task change; no Odds API credits. PFF rows are read to
flag starters and never written: the output holds counts and averages only.

DEFINITIONS (fixed)
  Games        regular season, conference championships and playoff games in
               data/cfb/availability/2026/conf_log.csv. Bowls left out (nflmodel.bowls).
  Report time  publish_date + posted_time in the conference office's zone (Eastern: ACC, MAC;
               Central: SEC, Big Ten, Big 12, American, CFP), as UTC. If missing, or the report was
               first logged before it, the first-logged time.
  Starter      before the game's PFF week, season snaps on his side of the ball >= half of his
               team's highest snap total on that side. Matched by team and normalised name.
  Newly Out    "Out", not exempt, in this report and not Out in the same game's previous report.
               With no previous report for the game: not Out in the team's last report for its
               previous game, and he had snaps in the team's most recent PFF week before this one.
  Event        one team, one game, one report with 1+ newly-Out starters. Both teams -> dropped.
  Line         home spread, mean of DraftKings and FanDuel. Before = last snapshot at or before the
               report time. After = first snapshot after it, within 3 hours. Close = last snapshot
               before kickoff.
  Signed move  points the spread moved against the team with the newly-Out starter.

MEASURES (SE clustered by game)
  1 After -> Close (judged)    2 Before -> After    3 Before -> Close
RULE  goes on only if measure 1 > 0 by 2 SE on 40+ events with an After snapshot. Under 40 = too
  small to judge. Anything else stops.

Writes experiments/out/cfb_availability_report_line_moves.json.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from cfbmodel import pff_data  # noqa: E402
from nflmodel import bowls  # noqa: E402

SEASON = 2026
OUT = HERE / "out" / "cfb_availability_report_line_moves.json"
ZONE = {"ACC": "America/New_York", "MAC": "America/New_York"}
CENTRAL = "America/Chicago"
ORDER = {"Initial": 0, "Update 1": 1, "Update 2": 2, "Game Day": 3}
MY_BOOKS = ("draftkings", "fanduel")
AFTER_MAX_H, MIN_EVENTS = 3.0, 40
OFF_POS = {"QB", "RB", "WR", "TE", "OL", "OT", "OG", "C", "G", "T", "HB", "FB"}


def norm(name) -> str:
    n = re.sub(r'"[^"]*"', " ", str(name))
    n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"[^a-z ]", "", n)
    return " ".join(w for w in n.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def mean_se(v, g):
    v = np.asarray(v, float)
    if not len(v):
        return None, None, 0, 0
    mu = v.mean()
    s = pd.Series(v - mu).groupby(np.asarray(g)).sum()
    return round(float(mu), 4), round(float(np.sqrt((s ** 2).sum()) / len(v)), 4), int(len(v)), int(len(s))


# ---------------------------------------------------------------------------------------------- reports
def load_reports(acct: dict) -> pd.DataFrame:
    c = pd.read_csv(ROOT / "data" / "cfb" / "availability" / str(SEASON) / "conf_log.csv")
    c = c[c.report_type.isin(ORDER)].copy()
    c["seen_t"] = pd.to_datetime(c.seen, utc=True)
    acct["log_rows"] = len(c)
    acct["team_games_in_log"] = int(c[["team", "game_date"]].drop_duplicates().shape[0])
    acct["team_reports_in_log"] = int(c[["team", "game_date", "report_type"]].drop_duplicates().shape[0])

    def utc(r):
        try:
            t = pd.Timestamp(f"{r.publish_date} {r.posted_time}").tz_localize(ZoneInfo(ZONE.get(r.conf, CENTRAL)))
            return t.tz_convert("UTC")
        except Exception:
            return pd.NaT
    rep = c.groupby(["team", "game_date", "report_type"], as_index=False).agg(
        conf=("conf", "first"), publish_date=("publish_date", "first"), posted_time=("posted_time", "first"), seen_t=("seen_t", "min"))
    rep["posted_utc"] = [utc(r) for r in rep.itertuples()]
    late = rep.posted_utc.isna() | (rep.seen_t < rep.posted_utc)
    acct["reports_using_first_logged_time"] = int(late.sum())
    rep["t"] = rep.posted_utc.where(~late, rep.seen_t)
    rep["ord"] = rep.report_type.map(ORDER)
    c = c.merge(rep[["team", "game_date", "report_type", "t", "ord"]], on=["team", "game_date", "report_type"])
    c["nname"] = c.player.map(norm)
    c["is_out"] = (c.status == "Out") & (c.exempt != "Exempt")
    return c


# ---------------------------------------------------------------------------------------------- games and lines
def load_games() -> pd.DataFrame:
    g = pd.read_csv(ROOT / "data" / "cfb" / "cache" / f"games_{SEASON}.csv")
    g["kick"] = pd.to_datetime(g.kickoff, utc=True)
    g["game_id"] = g.game_id.astype(str)
    g["et_date"] = g.kick.dt.tz_convert("America/New_York").dt.date
    return g[["game_id", "kick", "et_date", "home_team", "away_team"]]


def load_lines() -> pd.DataFrame:
    parts = [pd.read_csv(f) for f in sorted((ROOT / "data" / "market").glob(f"cfb_{SEASON}-*.csv"))]
    m = pd.concat(parts, ignore_index=True)
    m = m[m.market.isin(["spreads", "totals"]) & m.book.isin(MY_BOOKS + ("pinnacle",))].copy()
    m["snap"] = pd.to_datetime(m.snapshot, utc=True)
    m["commence_t"] = pd.to_datetime(m.commence, utc=True)
    m = m[m.snap < m.commence_t]
    teams = pd.read_csv(ROOT / "data" / "cfb" / "cache" / f"teams_{SEASON}.csv")
    nm = dict(zip(teams.name, teams.school))
    m["home_school"], m["away_school"] = m.home_name.map(nm), m.away_name.map(nm)
    sp = m[(m.market == "spreads") & (m.side == "home")]
    tot = m[(m.market == "totals")].drop_duplicates(["snap", "event_id", "book"])
    keep = ["snap", "event_id", "commence_t", "home_school", "away_school", "book", "line"]
    return sp[keep].assign(kind="spread"), tot[keep].assign(kind="total")


def series(lines: pd.DataFrame, books) -> dict:
    """event_id -> DataFrame(snap, line): the mean line over the given books at each snapshot."""
    x = lines[lines.book.isin(books)].groupby(["event_id", "snap"]).line.mean().reset_index()
    return {e: d.sort_values("snap")[["snap", "line"]].reset_index(drop=True) for e, d in x.groupby("event_id")}


def three(s: pd.DataFrame | None, t, kick):
    """before, after, close lines and minutes from t to the After snapshot."""
    if s is None or not len(s):
        return None
    s = s[s.snap < kick]
    b, a = s[s.snap <= t], s[(s.snap > t) & (s.snap <= t + pd.Timedelta(hours=AFTER_MAX_H))]
    if not len(s):
        return None
    return {"before": float(b.line.iloc[-1]) if len(b) else None, "after": float(a.line.iloc[0]) if len(a) else None,
            "after_min": float((a.snap.iloc[0] - t).total_seconds() / 60) if len(a) else None,
            "close": float(s.line.iloc[-1]), "close_after_t": bool(s.snap.iloc[-1] > t)}


# ---------------------------------------------------------------------------------------------- starters (PFF, private)
def starters(rep: pd.DataFrame, acct: dict) -> pd.DataFrame:
    """One row per (team, game_date, nname): starter flag, side, played the team's last PFF week."""
    off = pff_data.load("offense_summary", [SEASON])[["week", "franchise_id", "player", "position", "snap_counts_total"]]
    off = off.rename(columns={"snap_counts_total": "snaps"}).assign(side="off")
    de = pff_data.load("defense_summary", [SEASON])[["week", "franchise_id", "player", "position", "snap_counts_defense"]]
    de = de.rename(columns={"snap_counts_defense": "snaps"}).assign(side="def")
    pw = pd.concat([off, de], ignore_index=True)
    pw["nname"] = pw.player.map(norm)
    pw["snaps"] = pd.to_numeric(pw.snaps, errors="coerce").fillna(0)
    pg = pff_data.load("games", [SEASON])[["week", "start", "home_franchise_id", "away_franchise_id"]]
    pg["start_t"] = pd.to_datetime(pg.start, utc=True)
    # franchise for each report team: the one sharing the most player names
    rn = rep[["team", "nname"]].drop_duplicates()
    ov = pw[["franchise_id", "nname"]].drop_duplicates().merge(rn, on="nname").groupby(["team", "franchise_id"]).size().rename("n").reset_index()
    best = ov.sort_values("n", ascending=False).drop_duplicates("team")
    best = best[best.n >= 5]
    fr = dict(zip(best.team, best.franchise_id))
    acct["report_teams"] = int(rn.team.nunique())
    acct["report_teams_matched_to_snap_history"] = len(fr)
    long = pd.concat([pg.rename(columns={"home_franchise_id": "franchise_id"})[["week", "start_t", "franchise_id"]],
                      pg.rename(columns={"away_franchise_id": "franchise_id"})[["week", "start_t", "franchise_id"]]])
    rows = []
    for (team, gd), d in rep.groupby(["team", "game_date"]):
        f = fr.get(team)
        if f is None:
            continue
        day = pd.Timestamp(gd, tz="UTC")
        w = long[(long.franchise_id == f) & ((long.start_t - day).abs() <= pd.Timedelta(hours=40))]
        if not len(w):
            continue
        wk = int(w.week.iloc[0])
        mine = pw[(pw.franchise_id == f) & (pw.week < wk)]
        if not len(mine):
            continue
        tot = mine.groupby(["side", "nname"]).snaps.sum().reset_index()
        tot["top"] = tot.groupby("side").snaps.transform("max")
        tot = tot.sort_values("snaps", ascending=False).drop_duplicates("nname")
        last_wk = mine.week.max()
        played_last = set(mine[(mine.week == last_wk) & (mine.snaps > 0)].nname)
        for r in tot.itertuples():
            rows.append((team, gd, r.nname, r.side, bool(r.snaps >= 0.5 * r.top and r.top > 0), r.nname in played_last))
    return pd.DataFrame(rows, columns=["team", "game_date", "nname", "side", "starter", "played_last"])


# ---------------------------------------------------------------------------------------------- main
def main():
    acct: dict = {}
    rep = load_reports(acct)
    games = load_games()
    sp, tot = load_lines()

    # team-game -> ESPN game (bowl check, kickoff, home/away)
    tg = rep[["team", "game_date", "conf"]].drop_duplicates(["team", "game_date"]).copy()
    recs = []
    for r in tg.itertuples():
        d = pd.Timestamp(r.game_date).date()
        g = games[((games.home_team == r.team) | (games.away_team == r.team)) & (games.et_date.map(lambda x: abs((x - d).days) <= 1))]
        recs.append((r.team, r.game_date, g.game_id.iloc[0] if len(g) else None, g.kick.iloc[0] if len(g) else pd.NaT,
                     (g.home_team.iloc[0] == r.team) if len(g) else None,
                     (g.away_team.iloc[0] if g.home_team.iloc[0] == r.team else g.home_team.iloc[0]) if len(g) else None))
    tg = pd.DataFrame(recs, columns=["team", "game_date", "game_id", "kick", "is_home", "opp"])
    acct["team_games_matched_to_schedule"] = int(tg.game_id.notna().sum())
    tg = tg[tg.game_id.notna()].copy()
    tg["bowl"] = bowls.is_bowl(tg.game_id).to_numpy()
    acct["team_games_bowls_left_out"] = int(tg.bowl.sum())
    tg = tg[~tg.bowl]
    # -> market event
    ev = sp.drop_duplicates("event_id")[["event_id", "commence_t", "home_school", "away_school"]]
    eid = []
    for r in tg.itertuples():
        e = ev[((ev.home_school == r.team) | (ev.away_school == r.team)) & ((ev.commence_t - r.kick).abs() <= pd.Timedelta(hours=6))]
        eid.append((e.event_id.iloc[0], bool(e.home_school.iloc[0] == r.team)) if len(e) else (None, None))
    tg["event_id"], tg["mkt_home"] = [x[0] for x in eid], [x[1] for x in eid]
    acct["team_games_matched_to_market_log"] = int(tg.event_id.notna().sum())
    tg = tg[tg.event_id.notna()]
    rep = rep.merge(tg[["team", "game_date", "game_id", "kick", "event_id", "mkt_home", "opp"]], on=["team", "game_date"])
    acct["team_reports_kept"] = int(rep[["team", "game_date", "report_type"]].drop_duplicates().shape[0])

    st = starters(rep, acct)
    listed = rep[rep.exempt != "Exempt"][["team", "game_date", "nname"]].drop_duplicates()
    m = listed.merge(st, on=["team", "game_date", "nname"], how="left")
    acct["listed_players (team-game)"] = len(m)
    acct["listed_players_matched_to_snap_history"] = int(m.starter.notna().sum())
    acct["listed_players_who_are_starters"] = int((m.starter == True).sum())  # noqa: E712
    rep = rep.merge(st, on=["team", "game_date", "nname"], how="left")

    # newly Out, report by report
    reports = rep[["team", "game_date", "report_type", "ord", "t", "game_id", "kick", "event_id", "mkt_home", "opp", "conf"]].drop_duplicates(
        ["team", "game_date", "report_type"]).sort_values(["team", "kick", "ord"]).reset_index(drop=True)
    outs = {k: set(d.nname) for k, d in rep[rep.is_out].groupby(["team", "game_date", "report_type"])}
    new_rows = []
    prev_key = {}
    for team, d in reports.groupby("team", sort=False):
        prev_game_last = None
        for gd, dd in d.groupby("game_date", sort=False):
            prev = None
            for r in dd.itertuples():
                key = (team, gd, r.report_type)
                if prev is not None:
                    prev_key[key] = (prev, False)
                elif prev_game_last is not None:
                    prev_key[key] = (prev_game_last, True)
                prev = key
            prev_game_last = prev
    for r in reports.itertuples():
        key = (r.team, r.game_date, r.report_type)
        if key not in prev_key:
            continue
        pk, cross = prev_key[key]
        new = outs.get(key, set()) - outs.get(pk, set())
        if not new:
            continue
        s = rep[(rep.team == r.team) & (rep.game_date == r.game_date) & (rep.report_type == r.report_type) & rep.nname.isin(new)]
        s = s[s.starter == True]  # noqa: E712
        if cross:
            s = s[s.played_last == True]  # noqa: E712
        for q in s.itertuples():
            new_rows.append((r.team, r.game_date, r.report_type, q.nname, q.side, str(q.pos).upper() == "QB"))
    new = pd.DataFrame(new_rows, columns=["team", "game_date", "report_type", "nname", "side", "qb"]).drop_duplicates()
    acct["newly_out_starters"] = len(new)
    acct["newly_out_starters_by_report"] = new.report_type.value_counts().to_dict()
    acct["newly_out_quarterbacks"] = int(new.qb.sum())
    flag = new.groupby(["team", "game_date", "report_type"]).agg(n_new=("nname", "size"), any_qb=("qb", "max"),
                                                                 any_off=("side", lambda s: bool((s == "off").any()))).reset_index()
    reports = reports.merge(flag, on=["team", "game_date", "report_type"], how="left")
    reports["n_new"] = reports.n_new.fillna(0)
    reports["has_prev"] = [(r.team, r.game_date, r.report_type) in prev_key for r in reports.itertuples()]
    acct["team_reports_with_a_previous_report"] = int(reports.has_prev.sum())
    # the other team's count in the same report slot
    other = reports[["team", "game_date", "report_type", "n_new"]].rename(columns={"team": "opp", "n_new": "opp_new"})
    reports = reports.merge(other, on=["opp", "game_date", "report_type"], how="left")
    reports["opp_new"] = reports.opp_new.fillna(0)
    cand = reports[reports.has_prev & (reports.n_new > 0)]
    acct["team_reports_with_newly_out_starter"] = len(cand)
    both = cand.opp_new > 0
    acct["dropped_both_teams_in_same_report"] = int(both.sum())
    events = cand[~both].copy()
    control = reports[reports.has_prev & (reports.n_new == 0) & (reports.opp_new == 0)].copy()

    S = {"mine": series(sp, MY_BOOKS), "pinnacle": series(sp, ("pinnacle",))}
    T = {"mine": series(tot, MY_BOOKS)}

    def moves(frame, src, total=False):
        rows = []
        for r in frame.itertuples():
            x = three((T if total else S)[src].get(r.event_id), r.t, r.kick)
            if x is None or x["before"] is None or not x["close_after_t"]:
                rows.append({"game": r.game_id, "why": "no before or no close"})
                continue
            sign = (-1.0 if total else (1.0 if r.mkt_home else -1.0))
            row = {"game": r.game_id, "why": None, "report_type": r.report_type, "qb": bool(getattr(r, "any_qb", False) or False),
                   "bc": sign * (x["close"] - x["before"]), "has_after": x["after"] is not None, "after_min": x["after_min"]}
            if x["after"] is not None:
                row["ba"], row["ac"] = sign * (x["after"] - x["before"]), sign * (x["close"] - x["after"])
            rows.append(row)
        return pd.DataFrame(rows, columns=["game", "why", "report_type", "qb", "bc", "has_after", "after_min", "ba", "ac"])

    def summarise(d):
        o = {"reports": int(len(d))}
        if d.why.notna().any() or not len(d):
            o["dropped_no_before_or_close"] = int(d.why.notna().sum())
        d = d[d.why.isna()]
        o["with_before_and_close"] = int(len(d))
        if not len(d):
            return o
        a = d[d.has_after == True]  # noqa: E712
        o["with_after_within_3h"] = int(len(a))
        o["dropped_no_after_within_3h"] = int(len(d) - len(a))
        for nm, col, fr in (("m1_after_to_close", "ac", a), ("m2_before_to_after", "ba", a), ("m3_before_to_close_same_events", "bc", a),
                            ("before_to_close_all", "bc", d)):
            mu, se, n, g = mean_se(fr[col], fr.game) if len(fr) else (None, None, 0, 0)
            o[nm] = {"mean": mu, "se": se, "n": n, "games": g}
        if len(a):
            o["after_minutes_median"] = round(float(a.after_min.median()), 1)
            o["share_moved_by_after"] = round(float((a.ba != 0).mean()), 3)
            o["share_moved_after_to_close"] = round(float((a.ac != 0).mean()), 3)
            o["share_after_to_close_toward_news"] = round(float((a.ac > 0).mean()), 3)
            o["share_after_to_close_away_from_news"] = round(float((a.ac < 0).mean()), 3)
        return o

    e_mine = moves(events, "mine")
    res = {"plan": "claude/plan-cfb-availability-report-line-moves-check-2026-12-29.md", "accounting": acct,
           "events_draftkings_fanduel": summarise(e_mine)}
    ok = e_mine[e_mine.why.isna()]
    res["by_report_type"] = {k: summarise(d) for k, d in ok.groupby("report_type")} if len(ok) else {}
    res["quarterbacks"] = summarise(ok[ok.qb]) if len(ok) else {}
    res["events_pinnacle"] = summarise(moves(events, "pinnacle"))
    res["control_no_newly_out_starter"] = summarise(moves(control, "mine"))
    res["totals_offensive_starters_toward_under"] = summarise(moves(events[events.any_off == True], "mine", total=True))  # noqa: E712
    m1 = res["events_draftkings_fanduel"].get("m1_after_to_close", {"n": 0, "mean": None, "se": None})
    if m1["n"] < MIN_EVENTS:
        verdict = "too small to judge"
    elif m1["mean"] > 2 * m1["se"]:
        verdict = "goes on"
    else:
        verdict = "stops"
    res["verdict"] = {"measure_1": m1, "min_events": MIN_EVENTS, "result": verdict}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
