"""Run everything end to end and write the dashboard data."""
from __future__ import annotations

import datetime as dt
import json
import time

import numpy as np
import pandas as pd

from . import archive, backtest, bestbets, bets, config as C, data, derivs, extra, fetchguard, injuries, ledger, market, matchup, model, overrides, players, players_data, sheet, slate, weather
from .features_ext import PRODUCTION_METRICS, ExtRatingEngine


def _clean(o):
    """Make numpy / pandas values JSON-safe."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


PlayerDataError = fetchguard.BuildStop        # the name used before fetchguard.py (Dec 1, 2026)
PLAYER_DATA_TRIES = fetchguard.TRIES
PLAYER_DATA_WAIT = fetchguard.WAIT


def fetch_player_data(load, tries: int | None = None, wait: float | None = None, sleep=None, say=print,
                      worked_before: bool = True):
    """The season's player downloads through fetchguard.guarded: retried, and a BuildStop if a source
    that has loaded before this season still fails."""
    return fetchguard.guarded(load, "player data", worked_before, tries, wait, sleep, say)


def boosted_first() -> int:
    """First season the boosted player projections (players_ml.walk_forward) cover on a board
    build: the holdout start on every build, backtest or not (fix T4, Dec 15, 2026). DvP and the
    Questionable multiplier are fitted on 2019-25 rows of that frame, so a quick build must see
    the same boosted rows as the Tuesday backtest build."""
    return C.HOLDOUT_FROM


def run(refresh: bool = True, with_backtest: bool = True, verbose: bool = True) -> dict:
    say = print if verbose else (lambda *a, **k: None)
    say("Loading data ...")
    games, tg, qb, stats = data.load_all(refresh=refresh, verbose=verbose, with_stats=True)
    ov = overrides.load()                         # hand-entered starters and outs for upcoming games
    games = overrides.apply_starters(games, ov, verbose=verbose)
    openers = data.load_openers(refresh=refresh)
    team_extra, qb_extra = extra.load_extra(refresh_current=refresh, verbose=verbose)
    games = weather.fill_wind(games, verbose=verbose)
    inj = injuries.load_injuries(games, refresh_current=refresh, verbose=verbose, overrides=ov)
    season = int(games[games.played].season.max())

    say("Rating teams week by week ...")
    qb_prior = None
    try:                                          # PFF-grade quarterback prior (pff_qb.py); -0.13 without PFF data
        from . import pff_qb
        qb_prior = pff_qb.load(qb, sorted(games.season.unique()))
    except Exception as exc:  # noqa: BLE001
        say(f"  PFF quarterback prior skipped ({exc})")
    say(f"  quarterback prior: {'PFF grades' if qb_prior is not None else 'flat ' + str(C.QB_REPLACEMENT)}")
    engine = ExtRatingEngine(tg, qb, team_extra, qb_extra, extra_metrics=PRODUCTION_METRICS, games=games,
                             qb_prior_model=qb_prior)
    base = model.build_frame(games, engine, injuries=inj)
    frame, info = model.walk_forward(base)
    wf_input = base                               # the frame the game model is fitted on (shadow.py refits it)
    role_t = None                                 # the role table, for the Friday weight (bettime.py)

    prev_path = C.DOCS / "data.json"
    prev = json.loads(prev_path.read_text()) if prev_path.exists() else {}

    say("Projecting players ...")
    pg, pinfo, ptable, pproj = None, None, None, None

    def load_players():
        return (players_data.load_player_games(refresh_current=refresh, verbose=verbose),
                players.load_availability(refresh_current=refresh, verbose=verbose))
    # A live build stops if this season's player data can't be downloaded (fetchguard.py): the game
    # model's role inputs and the Players table both come from it. Before the season's first box
    # scores exist (no saved copy yet) the build carries on without players, as it always has.
    had_players = (C.CACHE / f"player_games_{players_data.current_season()}.csv").exists()
    try:
        (pg, pinfo), avail = fetch_player_data(load_players, worked_before=had_players) if refresh else load_players()
        rush = injuries.load_pass_rush(games, refresh_current=refresh, verbose=verbose)
        R = None
        try:                                      # the role signals for the game model (game_roles.py)
            from . import game_roles, roles
            say("Role signals for the game model ...")
            R = roles.load_guarded(games, verbose=False) if refresh else roles.load_all(games, refresh_current=False, verbose=False)
            rows = players.player_rows(players.team_games(frame, pg), pg, avail, pinfo)
            rows = overrides.apply_out(rows, ov) if ov is not None else rows
            role_t = game_roles.team_features(rows, R, avail)
            wf_input = game_roles.attach(base, role_t)
            frame, info = model.walk_forward(wf_input)
        except fetchguard.BuildStop:
            raise                                 # role data that has worked this season: stop, keep the last board
        except Exception as exc:
            print(f"  role signals skipped ({exc}); game model runs without them")
        ptable = players.build(frame, pg, pinfo, avail, inj, rush, games=games, overrides=ov)
        pproj = players.walk_forward(ptable, first_test=season)
        upcoming_ids = set(frame.loc[~frame.played & frame.spread_line.notna() & (frame.season == season), "game_id"])
        # the New projections (players_ml.py), which replace the current ones for the stats and
        # positions in players_ml.ADOPT: trained on every earlier season's walk-forward
        # projections, so the full walk-forward runs every time. The boosted step also runs
        # walk-forward over the holdout seasons on every build (fix T4, Dec 15, 2026: before, only
        # backtest runs did), because DvP and the Questionable multiplier below are fitted on those
        # seasons' rows: every build now fits them on the projections the board shows, and a quick
        # build gives the same player board as a backtest build from the same inputs.
        pall, new, ml = None, None, None
        try:
            say("New projections (role inputs, boosted model) ...")
            from . import players_ml, roles
            R = R if R is not None else roles.load_all(games, refresh_current=refresh, verbose=False)
            pall = players.walk_forward(ptable, first_test=C.FIRST_TEST_SEASON)
            boosted = players_ml.walk_forward(players_ml.add_features(pall, R), first=boosted_first())
            ml = players_ml.questionable(boosted, first=C.FIRST_TEST_SEASON, snaps=R.get("snaps"))
            new = ml[ml["season"] == season]
            if C.RUSH_TD_BOOSTED_DOWN:           # waiting, switched off [whats_live: nfl-rush-td-boosted-carries-down]
                pproj = players_ml.rush_td_from_boosted(pproj, boosted)
                new = players_ml.rush_td_from_boosted(new, boosted)
            print("  PFF route inputs:", "on" if players_ml.feats_for(ml) != players_ml.FEATS else "off (no private PFF data; as before Nov 5, 2026)")
        except Exception as exc:
            print(f"  new projections skipped ({exc})")
        try:                                      # WOPR standing (woprstanding.py): WR/TE receiving yards, provisional [whats_live: nfl-wopr-standing]
            from . import woprstanding
            if new is not None:                   # wide receivers show the New projections, tight ends the current ones
                new, n_wr = woprstanding.apply(new, ptable, season, groups=("WR",))
                pproj, n_te = woprstanding.apply(pproj, ptable, season, groups=("TE",))
            else:
                pproj, n_wr = woprstanding.apply(pproj, ptable, season)
                n_te = 0
            say(f"  WOPR standing applied to {n_wr + n_te} receiver projections")
        except Exception as exc:
            print(f"  WOPR standing skipped ({exc})")
        try:                                      # defense against each position (dvp.py), the last multiplier
            from . import dvp
            from .players_ml import ADOPT
            pall = pall if pall is not None else players.walk_forward(ptable, first_test=C.FIRST_TEST_SEASON)
            shown_new = {(g, st) for st, gs in ADOPT.items() for g in gs} if new is not None else set()
            rt = dvp.ratings(pall)
            pproj = dvp.apply(pproj, rt, dvp.fit(pall, rt, range(C.FIRST_TEST_SEASON, season)), pairs=dvp.APPLY - shown_new)
            if new is not None and ml is not None:
                rt_ml = dvp.ratings(ml)
                new = dvp.apply(new, rt_ml, dvp.fit(ml, rt_ml, range(C.HOLDOUT_FROM, season)), pairs=dvp.APPLY & shown_new)
            say(f"  defense vs position applied ({len(dvp.APPLY)} position-stats)")
        except Exception as exc:
            print(f"  defense vs position skipped ({exc})")
        try:                                      # expected kneel-downs for the starters (kneels.py): the rush-attempts prop only
            from . import kneels
            # fitted on the table's starts, applied to the projections' starters (att_share 1 for the
            # projected starter; the table's own att_share is blank before kickoff: fix H13)
            pproj = kneels.project(kneels.attach(ptable, pg), proj=pproj.drop(columns=["kneels_proj"], errors="ignore"))
            n_kn = int((pproj["kneels_proj"] > 0).sum())
            say(f"  expected kneel-downs for {n_kn} projected starters")
        except Exception as exc:
            print(f"  expected kneel-downs skipped ({exc})")
        player_board = players.board(pproj, pinfo, upcoming_ids, new=new, table=ptable)
        try:                                      # Questionable players' expected line, display only (qshade.py)
            from . import qshade
            rep = {}
            if new is not None and "report_lvl" in new and "practice_lvl" in new:
                rep = {(g, i): (r, v) for g, i, r, v in zip(new["game_id"], new["player_id"], new["report_lvl"], new["practice_lvl"])}
            say(f"  Questionable display shade for {qshade.apply(player_board['players'], rep)} players")
        except Exception as exc:
            print(f"  Questionable display shade skipped ({exc})")
        try:                                      # every-game floors (floors.py): display only
            from . import floors
            say(f"  every-game floors for {floors.attach_nfl(player_board, season, pg, pinfo, games, pproj, C.CACHE)} players")
        except Exception as exc:
            print(f"  every-game floors skipped ({exc})")
        try:                                      # Typical, the model's 50/50 yardage (typical.py): display only
            from . import typical
            say(f"  typical numbers for {typical.attach(player_board, 'nfl')} players")
        except Exception as exc:
            print(f"  typical numbers skipped ({exc})")
        if with_backtest:
            say("Backtesting player projections ...")
            pall = pall if pall is not None else players.walk_forward(ptable, first_test=C.FIRST_TEST_SEASON)
            if ml is not None:
                from .players_ml import ADOPT
                key = ["game_id", "player_id"]
                at = pd.MultiIndex.from_frame(pall[key])
                for st, groups in ADOPT.items():   # the New projections where they replace the current ones
                    x = ml[(ml["season"] >= C.HOLDOUT_FROM) & ml["group"].isin(groups)].drop_duplicates(key)
                    v = pd.Series(x[st + "_proj"].to_numpy(), index=pd.MultiIndex.from_frame(x[key])).reindex(at).to_numpy()
                    pall[st + "_proj"] = np.where(np.isnan(v), pall[st + "_proj"], v)
            player_board["backtest"] = players.backtest_summary(pall, ptable, C.HOLDOUT_FROM)
        elif prev.get("players") and prev["players"].get("backtest"):
            player_board["backtest"] = prev["players"]["backtest"]
    except fetchguard.BuildStop:
        raise
    except Exception as exc:                      # the game board must not fail because of the player board
        print(f"  player projections skipped ({exc})")
        player_board = None

    try:                                          # shadow test of the defensive inputs: logged, never shown
        from . import shadow
        shadow.run(wf_input, frame, games, tg, ptable, pproj, season,
                   refresh=refresh, verbose=verbose)
    except Exception as exc:
        print(f"  shadow test skipped ({exc})")
    try:                                          # second shadow spread version: pass catchers out (Oct 29, 2026)
        from . import shadow
        shadow.run_passcatchers(wf_input, frame, games, season, verbose=verbose)
    except Exception as exc:
        print(f"  pass-catchers shadow skipped ({exc})")

    say("Fitting key numbers ...")
    dist = bets.fit_distribution(games, season)
    half = data.load_half_scores(verbose=verbose)                 # half-time scores, for the first-half curve (derivs.py)
    hdist = derivs.fit_half(games, half, season)
    upcoming = frame[~frame.played & frame.spread_line.notna()]
    order_now = int(upcoming.order.min()) if len(upcoming) else int(frame.order.max()) + 1
    r = engine.ratings_at(order_now)
    builder = matchup.MatchupBuilder(games, qb, stats, engine, info[season], season)

    # ---- early lines: games several days out are priced with the opening-line weight
    opening = None
    if with_backtest:
        say("Backtesting (walk-forward, about a minute) ...")
        graded, dists = backtest.grade_all(games, frame)
        if len(openers):
            say("Testing against opening lines ...")
            # An opener is posted before late quarterback news, so re-run the model
            # assuming each team starts whoever started the week before.
            # The game-day wind is hidden too: it is the recorded wind, which nobody has when the
            # opener is posted (the college report already hid it; outside review F-07, Dec 3, 2026).
            # It does not enter the margin model, so the spread rows are unchanged; the totals rows move.
            blind = games.assign(home_qb_id=np.nan, away_qb_id=np.nan, wind=np.nan)
            # ... and with no injury information, which mostly arrives after openers are posted.
            early, _ = model.walk_forward(model.build_frame(blind, engine))
            opening = backtest.opening_report(games, early, openers, dists)
    else:
        opening = prev.get("openers")
    w_early = float(opening["weight"]) if opening and opening.get("weight") is not None else float(info[season]["w_margin"])
    # the edge haircut: the share of claimed edge that has shown up in the graded bets of the
    # last eight seasons; stakes are sized from it (config.EDGE_HAIRCUT), EV and probabilities are not
    # measured on the moneylines as priced before version C (config.NFL_WIN_ADJ), so C leaves stakes alone
    haircut = backtest.edge_haircut(backtest.pre_win_adj(graded, frame, dists), season) if with_backtest else (prev.get("meta") or {}).get("haircut")
    h_factor = haircut_factor(haircut, verbose)
    h_capped = bool(C.EDGE_HAIRCUT and getattr(C, "HAIRCUT_CAP", None) is not None and h_factor > C.HAIRCUT_CAP)
    if h_capped:
        if verbose:
            print(f"  edge haircut {h_factor:.2f} capped at {C.HAIRCUT_CAP:.2f} (nflmodel/config.HAIRCUT_CAP)")
        h_factor = float(C.HAIRCUT_CAP)
    today = pd.Timestamp(dt.datetime.now(dt.timezone.utc).date())
    frame = frame.copy()
    frame["early"] = (~frame.played) & ((frame.gameday - today).dt.days >= C.EARLY_DAYS)
    e = frame["early"] & frame.spread_line.notna()
    if C.FINAL_WEEK_MARKET and "final_week" in frame:
        e &= ~frame["final_week"].fillna(False).astype(bool)   # the final week stays at the market (config.FINAL_WEEK_MARKET)
    frame.loc[e, "w_margin"] = w_early
    frame.loc[e, "proj_margin"] = frame.loc[e, "spread_line"] + w_early * (frame.loc[e, "model_margin"] - frame.loc[e, "spread_line"])
    # ---- current-line games: the weight the model earns with Friday information (bettime.py, config.FRIDAY_WEIGHT)
    friday = None
    if C.FRIDAY_WEIGHT:
        fprev = ((prev.get("meta") or {}).get("blend") or {}).get("friday")
        friday = fprev if (fprev and fprev.get("season") == season and not with_backtest) else None
        if friday is None:
            try:
                from . import bettime
                friday = {**bettime.friday_weight(games, engine, wf_input, season, roles=role_t), "season": season}
                say(f"  Friday weight {friday['weight']:.3f} (game-day {info[season]['w_margin']:.3f}), seasons {friday['seasons']}")
            except Exception as exc:  # noqa: BLE001
                print(f"  Friday weight skipped ({exc}); current-line games keep the game-day weight")
                friday = fprev if fprev and fprev.get("season") == season else None
    if friday is not None:
        c = (~frame.played) & ~frame["early"] & frame.spread_line.notna()
        if C.FINAL_WEEK_MARKET and "final_week" in frame:
            c &= ~frame["final_week"].fillna(False).astype(bool)
        wf_ = float(friday["weight"])
        frame.loc[c, "w_margin"] = wf_
        frame.loc[c, "proj_margin"] = frame.loc[c, "spread_line"] + wf_ * (frame.loc[c, "model_margin"] - frame.loc[c, "spread_line"])

    out = {
        "meta": {
            "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "season": season, "week": int(order_now % 100),
            "games_through": games[games.played].gameday.max().strftime("%b %-d, %Y"),
            "seasons_of_data": f"{C.FIRST_SEASON}-{season}",
            "kelly_fraction": C.KELLY_FRACTION, "max_stake": C.MAX_STAKE, "max_game_stake": C.MAX_GAME_STAKE,
            "haircut": haircut, "haircut_on": bool(C.EDGE_HAIRCUT), "haircut_factor": h_factor,
            "my_books": list(ledger.my_books()),   # the books that may make a bet now (ledger.my_books; F19)
            "kalshi_until": ledger.KALSHI_UNTIL,    # None while Kalshi is one of them
            "haircut_note": ("the share of its claimed edge that showed up in the last eight seasons' graded bets is too small to tell from zero"
                             if h_capped else None),
            "colors": {k: list(v) for k, v in C.TEAM_COLORS.items()},
            "blend": {"margin": info[season]["w_margin"], "total": info[season]["w_total"], "lookback": C.BLEND_LOOKBACK,
                      "early": round(w_early, 3), "early_days": C.EARLY_DAYS, "friday": friday},
            "coefs": {"margin": info[season]["margin_coefs"], "total": info[season]["total_coefs"]},
            "sources": ["nflverse play-by-play", "nflverse games file (schedule, results, closing lines)", "nfelo games file (opening lines)",
                        "The Odds API (DraftKings and FanDuel player props)"],
            "half": derivs.half_summary(hdist),
        },
        "slate": slate.build(frame[frame.season == season], dist, engine, builder, slate.season_records(games, season), openers,
                             quotes=market.quotes_for(frame[(frame.season == season) & ~frame.played], "nfl"), haircut=h_factor, hdist=hdist),
        "ratings": slate.ratings_table(engine, r, info[season]["margin_coefs"], games, frame, season),
        "key_numbers": backtest.key_number_report(games, dist, season),
    }
    out["openers"] = opening
    out["players"] = player_board
    try:                                          # Questionable starting quarterbacks: a flag, no number changes (qshade.py)
        from . import qshade
        rep = {}
        if new is not None and "report_lvl" in new and "practice_lvl" in new:
            nq = new[new["group"] == "QB"]
            rep = {(g, i): (r, v) for g, i, r, v in zip(nq["game_id"], nq["player_id"], nq["report_lvl"], nq["practice_lvl"])}
        names = pinfo["name"].to_dict() if pinfo is not None and "name" in pinfo else {}
        say(f"  Questionable starting quarterbacks flagged: {qshade.qb_flags(out['slate']['games'], rep, names)}")
    except Exception as exc:
        print(f"  Questionable quarterback flag skipped ({exc})")
        rep, names = {}, {}
    if with_backtest:
        out["backtest"] = backtest.summarize(frame, graded)
        out["backtest"]["wind_unders"] = backtest.wind_report(frame)
        graded.round(4).to_csv(C.DATA / "backtest_bets.csv", index=False)
    else:
        out["backtest"] = prev.get("backtest")
    # when each input was last read, for the bet sheet's "data as of" line
    out["meta"]["inputs"] = sheet.inputs_stamp(out["meta"]["generated"], market=out["slate"].get("market_as_of"),
                                              injuries=injuries.as_of(season))
    sheet.bucket_stakes(out["slate"]["games"], opening, (out.get("backtest") or {}).get("wind_unders"), C.KELLY_FRACTION, C.MAX_STAKE)
    out["slate"]["moves"] = sheet.line_moves(out["slate"]["games"], "nfl", opening)   # the Line movement section at build time
    try:                                          # the two-team price the page's teaser marks start from (nflmodel/teaserprices.py); none on file: -120
        from . import teaserprices
        out["slate"]["teaser_price"] = teaserprices.board_price()
    except Exception as exc:
        print(f"  teaser price skipped ({exc})")
    try:                                          # F24: the records read the schedule's kickoffs and the snapshot times
        ledger.set_clock({g.game_id: archive.kickoff(g.gameday, g.gametime) for g in games[games.season == season].itertuples()},
                         market.snapshot_times("nfl"))
    except Exception as exc:
        print(f"::warning title=Record clock::not set, records use the saved kickoffs ({exc})")
    try:                                          # kinds of bet the live ledger says lose to the close carry no stake (sheet.clv_guard)
        out["meta"]["muted_tiers"] = sheet.clv_guard(out["slate"]["games"], ledger.summary(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv"))
    except Exception as exc:
        print(f"  CLV guard skipped ({exc})")
        out["meta"]["muted_tiers"] = {}
    if getattr(C, "OPENER_STAKE_RULE", None) == "clv_release":   # I1 (Dec 19, 2026): opener bets tracked at no stake until their CLV > 0 by 1 SE
        out["meta"]["opener_rule"] = sheet.apply_opener_rule(out["slate"]["games"], C.DATA)
    out["meta"]["deriv_rule"] = sheet.apply_deriv_rule(out["slate"]["games"], C.DATA)   # derivatives tracked at no stake until their CLV > 0 by 1 SE (Dec 17, 2026)
    out["meta"]["max_week_stake"] = C.MAX_WEEK_STAKE
    sheet.no_book_no_stake(out["slate"]["games"])         # a side no sportsbook quotes cannot be bet: no stake
    sheet.model_no_stake(out["slate"]["games"])        # no stake outside the price, opener and wind tiers; the model tier is still recorded
    sheet.plain_post_at(out["slate"]["games"])          # a held bet shows the plain Kalshi ceiling, not its bucket's (L20)
    sheet.cap_games(out["slate"]["games"], C.MAX_GAME_STAKE)   # the game cap on the final stakes, bucket stakes included (H8b)
    out["meta"]["week_cap"] = sheet.cap_week(out["slate"]["games"], C.MAX_WEEK_STAKE)   # after the bucket stakes, before the ledger
    sheet.bet_to(out["slate"]["games"], "nfl")   # I3 (Dec 19, 2026): how far line and price can move; display only, after the caps
    # the ledger: every flagged bet at the price it was first flagged, graded against the close
    try:
        cur = games[games.season == season]
        kick = {g.game_id: archive.kickoff(g.gameday, g.gametime) for g in cur.itertuples()}
        n_new = ledger.record(out["slate"]["games"], season, kick, C.DATA / "ledger.csv")
        try:                                      # Pinnacle since flagged (ledger.pin_moves): display only
            when = ledger.open_rows(C.DATA / "ledger.csv")
            if when:
                now_t = pd.Timestamp.now(tz="UTC")
                flag = market.quotes_at(cur, "nfl", when)
                now_q = market.quotes_at(cur, "nfl", {k: (v[0], now_t) for k, v in when.items()})
                if flag is not None and now_q is not None:
                    ledger.pin_moves(out["slate"]["games"], C.DATA / "ledger.csv", flag, now_q, lambda df: bets.curves(df, dist, "line"))
        except Exception as exc:
            print(f"  Pinnacle since flagged skipped ({exc})")
        done = cur[cur.played]
        close = market.closing_quotes(done, "nfl", {g: kick[g] for g in done.game_id})
        scores = {g.game_id: (g.home_score, g.away_score) for g in done.itertuples()}
        halves = {h.game_id: (h.home_h1, h.away_h1) for h in half.itertuples()} if len(half) else {}
        try:                                      # review item I5 (Dec 19, 2026): one-time close_at fill
            filled = ledger.fill_close_at_once(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv", close, C.DATA / "close_at_fill.json")
            if filled:
                print(f"  I5 close_at fill (NFL): {filled}")
        except Exception as exc:
            print(f"::warning title=close_at fill (NFL)::not done, will retry next build: {exc}")
        n_graded = ledger.grade(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv", scores, close, lambda df: bets.curves(df, dist, "line"), halves=halves)
        try:                                      # Pinnacle moved our way (ledger.fill_discovery): display only
            need = ledger.discovery_needed(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv")
            flag = market.quotes_at(done, "nfl", need) if need else {}
            if flag is None:                      # no stored market snapshots to read flag-time quotes from
                print("::warning title=Discovery ledger (NFL)::not written: no stored market quotes to read Pinnacle's flag-time prices from")
            else:
                pin = market.closing_quotes(done, "nfl", {g: kick[g] for g in done.game_id}, fallback=())
                ledger.fill_discovery(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv", flag, pin, lambda df: bets.curves(df, dist, "line"))
        except Exception as exc:
            # Logged loudly, not swallowed (fix A9, Dec 4, 2026): a GitHub warning on the run's summary
            # page plus the traceback. The rest of the ledger still builds.
            import traceback
            print(f"::warning title=Discovery ledger (NFL)::not written: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        out["ledger"] = ledger.summary(C.DATA / "ledger.csv", C.DATA / "ledger_results.csv")
        say(f"  ledger: {n_new} bets flagged, {n_graded} graded")
    except Exception as exc:
        print(f"  ledger skipped ({exc})")
        out["ledger"] = prev.get("ledger")
    # the Best Bets record: only the bets on each week's Best bets card, as it stood at kickoff
    try:
        bestbets.record(out["slate"]["games"], season, kick, C.DATA / "bestbets.csv", "nfl")
        n_bb = bestbets.grade(C.DATA / "bestbets.csv", C.DATA / "bestbets_results.csv", scores, close, lambda df: bets.curves(df, dist, "line"), halves=halves)
        try:                                      # I11 (Dec 19, 2026): the same bets at their first card entry; reported only
            bestbets.grade_first(C.DATA / "bestbets.csv", C.DATA / "bestbets_first_results.csv", scores, close, lambda df: bets.curves(df, dist, "line"), halves=halves)
        except Exception as exc:
            print(f"  best bets at first appearance skipped ({exc})")
        out["best_record"] = bestbets.summary(C.DATA / "bestbets.csv", C.DATA / "bestbets_results.csv", first_path=C.DATA / "bestbets_first_results.csv")
        say(f"  best bets record: {n_bb} graded")
    except Exception as exc:
        print(f"  best bets record skipped ({exc})")
        out["best_record"] = prev.get("best_record")
    try:                                          # the Recommended list (nflmodel/recommended.py): picks under fixed rules, published before kickoff
        from . import recommended
        say("  recommended: " + recommended.update_games(out["slate"]["games"], "nfl", season, kick, scores, close,
                                                          lambda df: bets.curves(df, dist, "line"), built=out["meta"].get("generated")))
    except Exception as exc:
        print(f"  recommended list skipped ({exc})")
    try:                                          # the Wong underdog teaser's live record (nflmodel/teaserlog.py); data/ only, not shown
        from . import teaserlog
        teaserlog.update(out["slate"]["games"], season, kick, scores, schedule=games)
    except Exception as exc:
        print(f"  teaser log skipped ({exc})")
    try:                                          # teams missing 2+ usual linemen, a paper record (nflmodel/olwatch.py); data/ only, not shown
        from . import olwatch
        olwatch.update(out["slate"]["games"], season, kick, scores)
    except Exception as exc:
        print(f"  offensive-line watch skipped ({exc})")
    try:                                          # every forecast shown before kickoff (nflmodel/forecastlog.py); data/ only, not shown
        from . import forecastlog
        n_fc = forecastlog.record(out["slate"]["games"], "nfl", season, out["meta"].get("generated"),
                                  forecastlog.qb_status(out["slate"]["games"], rep, names),
                                  inputs=forecastlog.frame_inputs(out["slate"]["games"], frame,
                                                                  model.MARGIN_FEATS + model.TOTAL_FEATS + ["home_qb_delta", "away_qb_delta"]))
        say(f"  forecast log: {n_fc} rows")
    except Exception as exc:
        print(f"  forecast log skipped ({exc})")

    out = _clean(out)
    C.DOCS.mkdir(exist_ok=True)
    (C.DOCS / "data.json").write_text(json.dumps(out, separators=(",", ":")))
    try:                                          # the Props section's player outlook, from these projections
        from . import propoutlook
        say(f"  props outlook: {propoutlook.write(out)} player-stats")
    except Exception as exc:
        print(f"  props outlook skipped ({exc})")
    try:                                          # keep each week's predictions, frozen at kickoff
        done = games[games.played & (games.season == season)]
        close = market.closing_quotes(done, "nfl", {g.game_id: archive.kickoff(g.gameday, g.gametime) for g in done.itertuples()})
        archive.update(out, games, pg, verbose=verbose, close=close, curve=lambda df: bets.curves(df, dist, "line"), info=pinfo)
    except Exception as exc:
        print(f"  archive skipped ({exc})")
    build_page(out)
    try:                                          # the Parlays page's legs (docs/parlays/), and the page itself
        from . import parlays
        parlays.write("nfl")
        parlays.copy_page()
    except Exception as exc:
        print(f"  parlays skipped ({exc})")
    try:                                          # the matchup dashboards' feed (docs/feed/nfl.json)
        from . import dashfeed
        dashfeed.write("nfl", out)
    except Exception as exc:
        print(f"  dashboard feed skipped ({exc})")
    try:                                          # the Today page's feed (docs/feed/today_nfl.json; review item N3)
        from . import todayfeed
        todayfeed.write("nfl", out, C.DATA / "bestbets.csv")
    except Exception as exc:
        print(f"::warning title=Today page feed (NFL)::not written: {type(exc).__name__}: {exc}")
    try:                                          # the report's TD scorer tracker (docs/feed/td_tracker_nfl.json)
        from . import tdtracker
        tdtracker.write(season)
    except Exception as exc:
        print(f"  TD tracker skipped ({exc})")
    say(f"Wrote {C.DOCS / 'data.json'} and {C.DOCS / 'index.html'}")
    return out


def haircut_factor(haircut: dict | None, verbose: bool = True) -> float:
    """The share of claimed edge the stakes are sized from. Fails closed: with the haircut
    switched on and no measured factor on hand (the first refresh after the switch, before a
    full backtest has run), no stake is sized rather than every stake at the full claimed edge."""
    if not C.EDGE_HAIRCUT:
        return 1.0
    if haircut and haircut.get("factor") is not None:
        return float(haircut["factor"])
    if verbose:
        print("  edge haircut not measured yet (run the full backtest): no stake is sized this run")
    return 0.0


def build_page(payload: dict | None = None) -> None:
    """Inline the data into the dashboard template so the page works anywhere,
    including opened straight from disk."""
    template = C.SITE / "template.html"
    if not template.exists():
        return
    if payload is None:
        payload = json.loads((C.DOCS / "data.json").read_text())
    blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    (C.DOCS / "index.html").write_text(template.read_text().replace("/*__DATA__*/null", blob))
