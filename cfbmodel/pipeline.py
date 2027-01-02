"""Run the college board end to end and write docs/cfb/ (data.json and index.html)."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from nflmodel import backtest as NBT, bestbets, derivs, fetchguard, ledger, market, sheet
from nflmodel.pipeline import _clean, haircut_factor

from . import archive, backtest, bets, board, config as C, cfbd, data, designations as DES, espn, extra, model, players, players_data, starters as QBS, teams as T, weather
from . import pff_returning as PFFRET
from .ratings import CFBRatingEngine

def close_by_id(close: dict) -> dict:
    """market.closing_quotes keyed the way the ledger keys a game (`data_id`, the ESPN id as a
    whole-number string). The matched market rows carry the id as a float once any row is
    unmatched, so str() gave "401856733.0" and no college bet ever found its closing quote
    (no closing line value on the college board until Nov 11, 2026)."""
    out = {}
    for k, v in (close or {}).items():
        try:
            out[str(int(float(k)))] = v
        except (TypeError, ValueError):
            out[str(k)] = v
    return out


PLAYER_PERIODS = {"tuning": (2017, 2019), "holdout": (C.HOLDOUT_FROM, 2100)}


def carry_players(prev: dict, stop: Exception) -> tuple[dict, str]:
    """The last build's player board and the time it was built, for a build whose player download
    failed (after fetchguard's retries). The time survives a run of failed builds: it is the last
    build that had fresh player data. With no earlier player board to keep, the build still stops."""
    board = (prev or {}).get("players")
    if not board or not board.get("players"):
        raise stop
    meta = (prev or {}).get("meta") or {}
    as_of = meta.get("players_as_of") or meta.get("generated")
    print(f"  {stop}: keeping the player board from {as_of}; game lines update as usual")
    return board, as_of


def upcoming_weeks(games: pd.DataFrame, season: int) -> tuple[list[int], list[int]]:
    """The next two unplayed regular-season weeks, and the unplayed postseason weeks in ESPN's
    numbering (bowls and the playoff are week 1 of season type 3). Before H1 (Dec 13, 2026) the
    postseason's week 1 was asked for as regular-season week 1, which has no unplayed games."""
    up = games[~games.played & (games.season == season)]
    post = up["postseason"] == 1
    return (sorted(int(w) for w in up.loc[~post, "week"].unique())[:2],
            sorted(int(w) for w in up.loc[post, "week"].unique()))


def lines_for(fetch, up_weeks: list[int], post_weeks: list[int]) -> pd.DataFrame:
    """One source's lines for the upcoming regular-season weeks and the postseason
    (fetch(weeks, postseason=...): espn.current_lines or cfbd.current_lines)."""
    parts = [fetch(up_weeks)] if up_weeks else []
    if post_weeks:
        parts.append(fetch(post_weeks, postseason=True))
    parts = [p for p in parts if p is not None and len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def run(refresh: bool = True, with_backtest: bool = True, verbose: bool = True, live: bool = True) -> dict:
    say = print if verbose else (lambda *a, **k: None)
    try:                     # fix H1: relabel the bowls' week-1 records to week 20, once (Ryan chose option A, Dec 13, 2026)
        from . import relabel_postseason
        relabel_postseason.college(verbose=verbose)
    except Exception as exc:
        print(f"  H1 relabel skipped ({type(exc).__name__}: {exc}); it runs again next build")
    say("Loading college data ...")
    games, tg, qb = data.load_all(refresh=refresh, verbose=verbose)
    season = int(games[games.played].season.max())
    if refresh and dt.date.today().month in (12, 1):   # the college postseason list (bowls never count; nflmodel/bowls.py)
        from nflmodel import bowls
        say(f"  college postseason list: {bowls.refresh(season)} games added or changed")
    up_weeks, post_weeks = upcoming_weeks(games, season)
    n_espn = n_cfbd = 0
    if live and (up_weeks or post_weeks):
        espn_lines = lines_for(espn.current_lines, up_weeks, post_weeks)
        games, n_espn = espn.apply(games, espn_lines)
        say(f"  ESPN lines for {n_espn} upcoming games")
        if cfbd.enabled():       # second source, only with the CFBD_API_KEY secret: games ESPN did not price
            try:
                have = set(espn_lines.loc[espn_lines.spread_line.notna(), "game_id"]) if len(espn_lines) else set()
                games, n_cfbd = cfbd.apply(games, lines_for(lambda w, **k: cfbd.current_lines(season, w, **k), up_weeks, post_weeks), have)
                say(f"  CFBD lines for {n_cfbd} more upcoming games")
            except Exception as exc:
                print(f"  CFBD lines skipped ({type(exc).__name__}: {exc})")
        games = weather.fill_wind(games, verbose=verbose)
    else:
        games["wind_source"] = np.where(games["played"], "recorded", "")
    games.loc[~games.played & (games.wind_source != "forecast"), "wind"] = np.nan   # a typical day unless forecast

    say("Rating teams week by week ...")
    inputs = extra.load_inputs(games, refresh_current=refresh, verbose=verbose)   # defenders missing, coaching changes, rated extras
    engine = CFBRatingEngine(tg, qb, games=games, extra=inputs["rated"])
    teams = T.load_teams(season, refresh=refresh)
    abbr = teams["abbr"].to_dict()
    # injury designations (Covers.com, docs/cfb/designations.json): upcoming games only
    des_all = DES.listed(DES.load(), abbr)
    des_all = DES.drop_played(des_all, DES.played_from_qbs(qb, games), verbose=verbose)   # quarterbacks played through
    des_out = DES.outs(des_all, abbr)
    if len(des_out):
        say(f"  injury designations: {len(des_out)} players out or doubtful")
    # this week's starting quarterbacks (the CFB dashboard's daily check), then injuries on top
    if live:
        QBS.fetch(verbose=verbose)
    qb_picks = QBS.resolve(QBS.load(), games, qb, verbose=verbose)
    games = QBS.apply(games, qb_picks, engine, verbose=verbose)
    games = DES.apply_qbs(games, qb, des_out, engine, verbose=verbose)
    frame, info = model.walk_forward(PFFRET.add(model.build_frame(games, engine, inputs=inputs), verbose=verbose))

    prev_path = C.DOCS / "data.json"
    prev = json.loads(prev_path.read_text()) if prev_path.exists() else {}
    names = teams["name"].to_dict()
    colors = {r.abbr: [r.color, r.alt] for r in teams.itertuples()}

    say("Fitting key numbers ...")
    dist = bets.fit_distribution(games[games.fbs_game == 1], season)
    half = data.load_half_scores(refresh=refresh, verbose=verbose)     # half-time scores, for the first-half curve (nflmodel/derivs.py)
    hdist = derivs.fit_half(games[games.fbs_game == 1], half, season, lookback=8, margins=bets.MARGINS, totals=bets.TOTALS, snap=bets.half,
                            sd_bounds=((5.0, 16.0), (5.0, 16.0)))

    # ---- backtest and opening lines --------------------------------------------------------
    opening = prev.get("openers")
    bt = prev.get("backtest")
    if with_backtest:
        say("Backtesting (walk-forward) ...")
        graded, dists = backtest.grade_all(games, frame[frame.season < season + 1])
        bt = backtest.summarize(frame, graded, dists)
        bt["wind_unders"] = backtest.wind_report(frame)
        blind = games.assign(home_qb_id=np.nan, away_qb_id=np.nan, wind=np.nan)
        early_frame, _ = model.walk_forward(PFFRET.add(model.build_frame(blind, engine)))
        opening = backtest.opening_report(games, early_frame, dists)
        graded.round(4).to_csv(C.DATA / "backtest_bets.csv", index=False)

    w_early = float(opening["weight"]) if opening and opening.get("weight") is not None else float(info[season]["w_margin"])
    # the edge haircut (nflmodel/backtest.edge_haircut, same graded table layout): stakes only
    haircut = NBT.edge_haircut(graded, season) if with_backtest else (prev.get("meta") or {}).get("haircut")
    h_factor = haircut_factor(haircut, verbose)
    if C.EDGE_HAIRCUT and getattr(C, "HAIRCUT_CAP", None) is not None and h_factor > C.HAIRCUT_CAP:
        say(f"  edge haircut {h_factor:.2f} capped at {C.HAIRCUT_CAP:.2f} (cfbmodel/config.HAIRCUT_CAP: Pinnacle regrade)")
        h_factor = float(C.HAIRCUT_CAP)
    now = pd.Timestamp.now(tz="UTC")
    frame["early_line"] = (~frame.played) & ((pd.to_datetime(frame.kickoff, utc=True) - now).dt.days >= C.EARLY_DAYS)
    e = frame["early_line"] & frame.spread_line.notna()
    frame.loc[e, "w_margin"] = w_early
    frame.loc[e, "proj_margin"] = frame.loc[e, "spread_line"] + w_early * (frame.loc[e, "model_margin"] - frame.loc[e, "spread_line"])
    frame.loc[frame["early_line"], ["stack_base", "stack_c_line"]] = np.nan   # early lines keep the opener weight

    say("Building game pages ...")
    stats = board.season_stats(games, tg, season, refresh=refresh)
    builder = board.MatchupBuilder(games, qb, stats, engine, info[season], season, abbr)
    records = board.season_records(games, season)
    cur = frame[frame.season == season]
    quotes = market.quotes_for(cur[~cur.played], "cfb", names={v: k for k, v in names.items()})
    try:                                          # DraftKings and FanDuel alternate ladders, for the Parlays page
        alt_quotes = market.alt_quotes(cur[~cur.played], "cfb", names={v: k for k, v in names.items()})
    except Exception as exc:
        print(f"  alternate ladders skipped ({exc})")
        alt_quotes = {}
    slate = board.build_slate(cur, dist, engine, builder, records, abbr, names, quotes=quotes, haircut=h_factor, hdist=hdist)
    # The player projections take the game's margin and total from the frame. Give them the numbers
    # the board shows: Pinnacle's line where it quotes the game, with the stacked margin at that line
    # (Dec 3, 2026: before this, players used the consensus-line number and could disagree with the
    # game card on the side, as in Texas Tech-Utah).
    try:
        from nflmodel.slate import with_market as anchor_to_market
        idx = frame.index[(frame.season == season) & ~frame.played]
        anchored = anchor_to_market(frame.loc[idx], quotes["latest"])
        frame.loc[idx, ["proj_margin", "proj_total"]] = anchored[["proj_margin", "proj_total"]].to_numpy()
    except Exception as exc:  # noqa: BLE001
        print(f"  players keep the consensus-line margin ({exc})")
    upcoming = frame[~frame.played & frame.spread_line.notna() & (frame.season == season)]
    order_now = int(upcoming.order.min()) if len(upcoming) else int(frame.order.max()) + 1
    r = engine.ratings_at(order_now)

    say("Projecting players ...")
    pboard, pg, pinfo, ptable, players_as_of = None, None, None, None, None
    try:
        def load_players():
            return players_data.load_player_games(refresh_current=refresh, verbose=verbose)
        # retried; stops the build if this season's box scores have loaded before (nflmodel/fetchguard.py)
        had_players = (C.CACHE / f"player_games_{data.current_season()}.csv").exists()
        pg, pinfo = fetchguard.guarded(load_players, "college player data", worked_before=had_players) if refresh else load_players()
        des_all = DES.drop_played(des_all, DES.played_from_box(pg, pinfo, games), verbose=verbose)  # everyone else
        des_out = DES.outs(des_all, abbr)
        ptable = players.build(games, frame, pg, pinfo, des_out, qb_picks)
        pproj = players.walk_forward(ptable, first_test=season, fit_expected=players.FIT_EXPECTED)   # fix C9, Dec 5, 2026
        keys = {g["game_id"]: g["id"] for g in slate["games"]}
        pboard = players.board(pproj, ptable, pinfo, keys, abbr, des_all)
        try:                                      # every-game floors (nflmodel/floors.py): display only
            from nflmodel import floors
            say(f"  every-game floors for {floors.attach_cfb(pboard, season, pg, pinfo, games, keys, abbr)} players")
        except Exception as exc:
            print(f"  every-game floors skipped ({exc})")
        try:                                      # Typical, the model's 50/50 yardage (nflmodel/typical.py): display only
            from nflmodel import typical
            say(f"  typical numbers for {typical.attach(pboard, 'cfb')} players")
        except Exception as exc:
            print(f"  typical numbers skipped ({exc})")
        if with_backtest:
            say("Backtesting player projections ...")
            pall = players.walk_forward(ptable, first_test=C.FIRST_TEST_SEASON)
            s = players.backtest_summary(pall, ptable, PLAYER_PERIODS)
            pboard["backtest"] = {"from": C.HOLDOUT_FROM, "rows": s["holdout"]["rows"], "tuning": s["tuning"]["rows"],
                                  "starter_right": s["holdout"]["starter_right"]}
        elif prev.get("players") and prev["players"].get("backtest"):
            pboard["backtest"] = prev["players"]["backtest"]
    except fetchguard.BuildStop as stop:
        # College game numbers do not use player data, so a failed player download must not hold the
        # lines (Ryan, Dec 2, 2026): keep the last build's player board, dated, and carry on.
        pboard, players_as_of = carry_players(prev, stop)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"  player projections skipped ({exc})")

    # Fix G3 (Dec 11, 2026): late college finals from ESPN's scoreboard, for grading only. The
    # model above used `games` as cfbfastR has it; the records below grade from `graded_games`.
    graded_games, espn_halves, espn_note = games, {}, {}
    try:
        from . import espnfinal
        graded_games, espn_halves = espnfinal.fill(games)
        newly = graded_games["played"] & ~games["played"]
        espn_note = {"espn_finals": sorted(int(x) for x in graded_games.loc[newly, "game_id"])}
        bad = espnfinal.check(games)
        if bad:
            espn_note["espn_mismatch"] = bad
            print(f"::warning title=College finals (ESPN vs cfbfastR)::{len(bad)} game(s) graded from ESPN now have a "
                  f"different cfbfastR final: {bad}. Their records were graded on ESPN's score; regrade them only with Ryan's OK.")
    except Exception as exc:
        print(f"  ESPN finals skipped ({exc})")
        graded_games, espn_halves = games, {}

    out = {
        "meta": {
            "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "season": season, "week": min(int(order_now % 100), C.POSTSEASON_WEEK),   # F16: later rounds are still week 20
            "games_through": pd.Timestamp(graded_games[graded_games.played].kickoff.max()).tz_convert("America/New_York").strftime("%b %-d, %Y"),
            **espn_note,
            "seasons_of_data": f"{C.FIRST_SEASON}-{season}",
            "kelly_fraction": C.KELLY_FRACTION, "max_stake": C.MAX_STAKE, "max_game_stake": C.MAX_GAME_STAKE, "colors": colors,
            "haircut": haircut, "haircut_on": bool(C.EDGE_HAIRCUT), "haircut_factor": h_factor,
            "my_books": list(ledger.my_books()),   # the books that may make a bet now (ledger.my_books; F19)
            "kalshi_until": ledger.KALSHI_UNTIL,    # None while Kalshi is one of them
            "haircut_note": ("its edge against consensus lines did not hold against Pinnacle's real 2024-2025 numbers (Model record, method)"
                             if getattr(C, "HAIRCUT_CAP", None) is not None and h_factor <= C.HAIRCUT_CAP < ((haircut or {}).get("factor") or 0) else None),
            "blend": {"margin": info[season]["w_margin"], "total": info[season]["w_total"], "lookback": C.BLEND_LOOKBACK,
                      "early": round(w_early, 3), "early_days": C.EARLY_DAYS,
                      "stacked": bool(info[season].get("stacked")), "stack_half_life": C.STACK_HALF_LIFE},
            "coefs": {"margin": info[season]["margin_coefs"], "total": info[season]["total_coefs"]},
            "lines_from": lines_from(n_espn, n_cfbd),
            "sources": ["cfbfastR play-by-play, schedules, box scores and lines (sportsdataverse)",
                        "ESPN scoreboard (current lines and prices)",
                        *(["CollegeFootballData.com (current lines for games ESPN has not priced)"] if n_cfbd else []),
                        "Open-Meteo (wind forecasts)"],
            "teams": int(len(teams)), "half": derivs.half_summary(hdist),
            # set only when this build could not download player data and kept the last build's player board
            "players_as_of": players_as_of,
        },
        "slate": slate,
        "ratings": board.ratings_table(engine, r, info[season], games, frame[frame.season == season], season, teams),
        "key_numbers": backtest.key_number_report(games, dist, season + 1),
        "backtest": bt, "openers": opening, "players": pboard,
    }
    des_checked = None
    try:
        des_checked = json.loads(DES.PATH.read_text()).get("checked") if DES.PATH.exists() else None
    except Exception:
        pass
    out["meta"]["inputs"] = sheet.inputs_stamp(out["meta"]["generated"], market=slate.get("market_as_of"), designations=des_checked)
    sheet.bucket_stakes(slate["games"], opening, None, C.KELLY_FRACTION, C.MAX_STAKE)
    slate["moves"] = sheet.line_moves(slate["games"], "cfb", opening)   # the Line movement section at build time
    try:                                          # F24: the records read the schedule's kickoffs and the snapshot times
        ledger.set_clock({str(int(g.game_id)): g.kickoff for g in games[games.season == season].itertuples()},
                         market.snapshot_times("cfb"))
    except Exception as exc:
        print(f"::warning title=Record clock (college)::not set, records use the saved kickoffs ({exc})")
    try:                                          # kinds of bet the live ledger says lose to the close carry no stake (sheet.clv_guard)
        out["meta"]["muted_tiers"] = sheet.clv_guard(slate["games"], ledger.summary(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv"))
    except Exception as exc:
        print(f"  CLV guard skipped ({exc})")
        out["meta"]["muted_tiers"] = {}
    if getattr(C, "PRICE_STAKE_RULE", None) == "clv_release":   # H-D3: price bets tracked at no stake until their CLV is above zero by 1 SE
        try:
            stat = sheet.price_release_stat(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv")
        except Exception as exc:                  # can't read the record: hold (no stake), never release blind
            print(f"::warning title=Price stake rule (college)::record unreadable, price bets held at no stake ({exc})")
            stat = None
        out["meta"]["price_rule"] = sheet.price_hold(slate["games"], stat)
    out["meta"]["deriv_rule"] = sheet.apply_deriv_rule(slate["games"], C.DATA)   # derivatives tracked at no stake until their CLV > 0 by 1 SE (Dec 17, 2026)
    out["meta"]["max_week_stake"] = C.MAX_WEEK_STAKE
    sheet.no_book_no_stake(slate["games"])         # a side no sportsbook quotes cannot be bet: no stake
    sheet.model_no_stake(slate["games"])        # no stake outside the price, opener and wind tiers; the model tier is still recorded
    sheet.plain_post_at(slate["games"])          # a held bet shows the plain Kalshi ceiling, not its bucket's (L20)
    sheet.cap_games(slate["games"], C.MAX_GAME_STAKE)   # the game cap on the final stakes, bucket stakes included (H8b)
    out["meta"]["week_cap"] = sheet.cap_week(slate["games"], C.MAX_WEEK_STAKE)   # after the bucket stakes, before the ledger
    sheet.bet_to(slate["games"], "cfb")   # I3 (Dec 19, 2026): how far line and price can move; display only, after the caps
    try:                                          # the ledger (nflmodel/ledger.py): flagged bets at their first price, graded
        cur = games[games.season == season]
        kick = {str(int(g.game_id)): pd.Timestamp(g.kickoff) for g in cur.itertuples()}
        n_new = ledger.record(slate["games"], season, {g["id"]: kick[str(g["game_id"])] for g in slate["games"] if str(g["game_id"]) in kick},
                              C.DATA / "ledger.csv")
        try:                                      # Pinnacle since flagged (ledger.pin_moves): display only
            when = ledger.open_rows(C.DATA / "ledger.csv")
            if when:
                now_t = pd.Timestamp.now(tz="UTC")
                nm = {v: k for k, v in names.items()}
                flag = market.quotes_at(cur, "cfb", when, names=nm)
                now_q = market.quotes_at(cur, "cfb", {k: (v[0], now_t) for k, v in when.items()}, names=nm)
                if flag is not None and now_q is not None:
                    ledger.pin_moves(slate["games"], C.DATA / "ledger.csv", flag, now_q, lambda df: bets.curves(df, dist, "line"))
        except Exception as exc:
            print(f"  Pinnacle since flagged skipped ({exc})")
        gcur = graded_games[graded_games.season == season]     # cfbfastR finals plus any late ESPN finals (fix G3)
        done = gcur[gcur.played]
        close = market.closing_quotes(done, "cfb", {g.game_id: pd.Timestamp(g.kickoff) for g in done.itertuples()}, names={v: k for k, v in names.items()})
        scores = {str(int(g.game_id)): (g.home_score, g.away_score) for g in done.itertuples()}
        halves = {str(int(h.game_id)): (h.home_h1, h.away_h1) for h in half.itertuples()} if len(half) else {}
        halves.update({k: v for k, v in espn_halves.items() if k not in halves})
        try:                                      # review item I5 (Dec 19, 2026): one-time close_at fill
            filled = ledger.fill_close_at_once(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv", close_by_id(close),
                                               C.DATA / "close_at_fill.json")
            if filled:
                print(f"  I5 close_at fill (college): {filled}")
        except Exception as exc:
            print(f"::warning title=close_at fill (college)::not done, will retry next build: {exc}")
        n_graded = ledger.grade(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv", scores, close_by_id(close),
                                lambda df: bets.curves(df, dist, "line"), halves=halves)
        try:                                      # Pinnacle moved our way (ledger.fill_discovery): display only
            need = ledger.discovery_needed(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv")
            flag = market.quotes_at(done, "cfb", need, names={v: k for k, v in names.items()}) if need else {}
            if flag is None:                      # no stored market snapshots to read flag-time quotes from
                print("::warning title=Discovery ledger (college)::not written: no stored market quotes to read Pinnacle's flag-time prices from")
            else:
                pin = market.closing_quotes(done, "cfb", {g.game_id: pd.Timestamp(g.kickoff) for g in done.itertuples()},
                                            names={v: k for k, v in names.items()}, fallback=())
                ledger.fill_discovery(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv", flag, close_by_id(pin),
                                      lambda df: bets.curves(df, dist, "line"))
        except Exception as exc:
            # Logged loudly, not swallowed (fix A9, Dec 4, 2026): a GitHub warning on the run's summary
            # page plus the traceback. The rest of the ledger still builds.
            import traceback
            print(f"::warning title=Discovery ledger (college)::not written: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        out["ledger"] = ledger.summary(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv")
        say(f"  ledger: {n_new} bets flagged, {n_graded} graded")
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"  ledger skipped ({exc})")
        out["ledger"] = prev.get("ledger")
    try:                                          # the Best Bets record (nflmodel/bestbets.py): the card as it stood at kickoff
        kk = {g["id"]: kick[str(g["game_id"])] for g in slate["games"] if str(g["game_id"]) in kick}
        bestbets.record(slate["games"], season, kk, C.DATA / "bestbets.csv", "cfb")
        n_bb = bestbets.grade(C.DATA / "bestbets.csv", C.DATA / "bestbets_results.csv", scores, close_by_id(close),
                              lambda df: bets.curves(df, dist, "line"), halves=halves)
        try:                                      # I11 (Dec 19, 2026): the same bets at their first card entry; reported only
            bestbets.grade_first(C.DATA / "bestbets.csv", C.DATA / "bestbets_first_results.csv", scores, close_by_id(close),
                                 lambda df: bets.curves(df, dist, "line"), halves=halves)
        except Exception as exc:
            print(f"  best bets at first appearance skipped ({exc})")
        out["best_record"] = bestbets.summary(C.DATA / "bestbets.csv", C.DATA / "bestbets_results.csv", first_path=C.DATA / "bestbets_first_results.csv")
        say(f"  best bets record: {n_bb} graded")
    except Exception as exc:
        print(f"  best bets record skipped ({exc})")
        out["best_record"] = prev.get("best_record")
    try:                                          # the Recommended list (nflmodel/recommended.py): picks under fixed rules, published before kickoff
        from nflmodel import recommended
        kk = {g["id"]: kick[str(g["game_id"])] for g in slate["games"] if str(g["game_id"]) in kick}
        say("  recommended: " + recommended.update_games(slate["games"], "cfb", season, kk, scores, close_by_id(close),
                                                          lambda df: bets.curves(df, dist, "line"), built=out["meta"].get("generated")))
    except Exception as exc:
        print(f"  recommended list skipped ({exc})")
    try:                                          # every forecast shown before kickoff (nflmodel/forecastlog.py); data/ only, not shown
        from nflmodel import forecastlog
        inp = forecastlog.frame_inputs(slate["games"], frame, model.MARGIN_FEATS + model.TOTAL_FEATS + ["home_qb_delta", "away_qb_delta"],
                                       slate_key="game_id")
        say(f"  forecast log: {forecastlog.record(slate['games'], 'cfb', season, out['meta'].get('generated'), inputs=inp)} rows")
    except Exception as exc:
        print(f"  forecast log skipped ({exc})")
    out = _clean(out)
    C.DOCS.mkdir(parents=True, exist_ok=True)
    (C.DOCS / "data.json").write_text(json.dumps(out, separators=(",", ":")))
    try:
        week_now = min(int(order_now % 100), C.POSTSEASON_WEEK)
        have_past = any(int(f.stem.split("_w")[1]) < week_now for f in archive.ARCH.glob(f"{season}_w*.json"))
        done = graded_games[graded_games.played & (graded_games.season == season)]   # incl. late ESPN finals (fix G3)
        close = market.closing_quotes(done, "cfb", {g.game_id: pd.Timestamp(g.kickoff) for g in done.itertuples()},
                                      names={v: k for k, v in names.items()})
        archive.update(out, graded_games, pg, verbose=verbose, close=close,
                       curve=lambda df: bets.curves(df, dist, "line"), info=pinfo)
        if not have_past or with_backtest:
            backfill(out, frame, games, dist, engine, abbr, names, season, ptable, pg, verbose)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"  archive skipped ({exc})")
    build_page(out)
    try:                                          # the Parlays page's college legs (docs/parlays/cfb.json)
        from nflmodel import parlays
        parlays.write("cfb", alt=alt_quotes)
        parlays.copy_page()
    except Exception as exc:
        print(f"  parlays skipped ({exc})")
    try:                                          # the matchup dashboards' feed (docs/feed/cfb.json)
        from nflmodel import dashfeed
        dashfeed.write("cfb", out)
    except Exception as exc:
        print(f"  dashboard feed skipped ({exc})")
    try:                                          # the Today page's feed (docs/feed/today_cfb.json; review item N3)
        from nflmodel import todayfeed
        todayfeed.write("cfb", out, C.DATA / "bestbets.csv")
    except Exception as exc:
        print(f"::warning title=Today page feed (college)::not written: {type(exc).__name__}: {exc}")
    try:                                          # the college report's TD scorer tracker (docs/feed/td_tracker_cfb.json)
        from . import tdtracker
        tdtracker.write(out.get("meta", {}).get("season"))
    except Exception as exc:
        print(f"  TD tracker skipped ({exc})")
    say(f"Wrote {C.DOCS / 'data.json'} and {C.DOCS / 'index.html'}")
    return out


def lines_from(n_espn: int, n_cfbd: int = 0) -> str:
    """The meta line saying where the upcoming games' lines came from."""
    parts = ([f"ESPN for {n_espn} games"] if n_espn else []) + ([f"CFBD for {n_cfbd} games"] if n_cfbd else [])
    return ", ".join(parts) + ", cfbfastR consensus otherwise" if parts else "cfbfastR consensus (an average across books)"


def backfill(out, frame, games, dist, engine, abbr, names, season, ptable, pg, verbose=True):
    """Past weeks of this season, from the walk-forward replay, for weeks the board did not see."""
    done = frame[(frame.season == season) & frame.played & frame.spread_line.notna() & frame.total_line.notna()].copy()
    if done.empty:
        return
    done["early_line"] = False
    ents = []
    for wk, x in done.groupby("week"):
        ents += board.entries(x, dist, engine, None, lambda g: board.season_records(games, season, before=g.kickoff), abbr, names, {})
    pb = {"players": [], "teams": []}
    if ptable is not None:
        try:
            pproj = players.walk_forward(ptable, first_test=season)
            keys = {g["game_id"]: g["id"] for g in ents}
            info = players_data.load_player_games(verbose=False)[1]
            pb = players.board(pproj, ptable, info, keys, abbr)
        except Exception as exc:
            print(f"  backfill players skipped ({exc})")
    n = archive.snapshot(out, games, root=archive.ARCH, backfilled=True, slate=ents, players=pb)
    g = archive.grade(games, pg)
    archive.write_index()
    if verbose:
        print(f"  backfill: {n} past games from the replay, {g} graded")


def build_page(payload: dict | None = None) -> None:
    template = C.SITE / "cfb-template.html"
    if not template.exists():
        return
    if payload is None:
        payload = json.loads((C.DOCS / "data.json").read_text())
    blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    (C.DOCS / "index.html").write_text(template.read_text().replace("/*__DATA__*/null", blob))
