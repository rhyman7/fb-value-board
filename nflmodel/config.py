"""Paths and model settings in one place."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"          # downloaded files, not committed
CACHE = DATA / "cache"      # small per-season aggregates, committed
DOCS = ROOT / "docs"        # the published dashboard (GitHub Pages)
SITE = ROOT / "site"        # dashboard template

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
# Opening lines. nflverse only carries the closing number; the nfelo project
# publishes an opening and closing spread for most games since 2009.
OPENERS_URL = "https://raw.githubusercontent.com/greerreNFL/nfelo/main/output_data/nfelo_games.csv"
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
# Switch for holding the current season's EPA tables (team_games, qb_games, stat_games, team_extra,
# qb_extra) on their cached values: while True they are not re-downloaded. Used Nov 23-24, 2026 after
# nflverse republished its play-by-play with different EPA and success values for plays already on
# file; lifted on Ryan's call once the old-vs-revised comparison showed game projections moving 0.15
# points at most (Project doc claude/nflverse-epa-revision-check-2026-11-23.md). Normally False.
HOLD_PBP_VALUES = False

FIRST_SEASON = 2006         # first season of play-by-play pulled (burn-in for ratings)
FIRST_MODEL_SEASON = 2008   # first season whose games are used to train the game model
FIRST_TEST_SEASON = 2014    # first season scored in the walk-forward backtest
# Week 18 of the 17-game seasons (2021 on; the old Week 17 showed nothing): starters rested and teams with
# nothing to play for are news the ratings cannot see. On 2021-2025 Week 18 the raw model missed
# the margin by about a point more than the closing line (0.11 in weeks 1-17), and the best blend
# weight was 0 (FEATURES.md, "Referee crews and Week 18"). With this on, that week's spreads and
# moneylines are priced from the market alone and its model sides stay off the Bet sheet's model
# and opener tiers; totals are unchanged (the model was no worse there).
FINAL_WEEK_MARKET = True
HOLDOUT_FROM = 2019         # settings were chosen on seasons before this one
# I1 (Ryan, Dec 19, 2026; claude/fix-decisions.md): NFL opener bets (spreads and totals) carry no stake
# until that market's closing line value at his books is above zero by 1 SE on 50+ graded bets
# (sheet.opener_hold). At the decision: spreads -1.9% +- 2.2% over 45, totals -11.4% +- 8.8% over 6.
# None turns the rule off (openers staked from the bucket as before). NFL board only.
OPENER_STAKE_RULE = "clv_release"

# NFL win chance, version C of the Dec 3, 2026 log-odds test. Applied Dec 3, 2026 on Ryan's call (a
# trade-off), switched OFF Dec 4, 2026 (decision 0.2, fix D4): waiting [whats_live: nfl-win-chance-c],
# goes on only if its pre-set recheck on unseen 2026 games passes the keep rule. The board's own win chance (ties set
# aside) is refitted with the market's power no-vig chance in log-odds:
#     logit p = a + b * logit(fair_ml) + c * logit(board)
# Weights per season, each fitted on 2010 through the season before (regular season, final week
# left out), so the backtest stays walk-forward. Final-week games and games with no moneyline keep
# the board's number. Refit once a season, before Week 1 (experiments/nfl_ml_logodds_test.py:
# fit(..., ["fair", "cur"]) on 2010 to last season with NFL_WIN_ADJ off). Off = the board as before.
# Project docs: claude/nfl-moneyline-logodds-results-2026-12-03.md.
NFL_WIN_ADJ = False

# Posted-player level offset for skill-player props (fix E5, Dec 4, 2026; nflmodel/postedoffset.py).
# Passed tuning (version B2, 2024-25); waiting [whats_live: nfl-posted-offset], switched off. The shadow
# columns log it switched on for games from Dec 10, 2026 (week 14 on); it goes on only if that recheck passes the keep rule and
# Ryan says so. Only prop prices move. Project docs: claude/nfl-posted-player-offset-results-2026-12-04.md.
POSTED_OFFSET = False

# Target share without the 0.85 floor (Dec 2, 2026; experiments/vacated_usage_test.py, piece nfl_tgt, version
# A): a 12-of-13 trade-off, so it waits [whats_live: nfl-tgt-share-no-floor], switched off (decision 0.3; Ryan,
# Dec 9, 2026). True divides the active players' target shares by their actual total instead of max(total, 0.85),
# so a missing receiver's targets are all passed on. The shadow columns log it on for NFL games from Dec 10, 2026.
# Project doc claude/vacated-usage-test-results-2026-12-02.md.
TGT_SHARE_NO_FLOOR = False

# A position weight in the receiving touchdown share (Dec 28, 2026; experiments/pos_rec_td_share_test.py, version
# A): kept under the rule, 10 of 10, but the holdout and the prices were the seasons that produced the idea, so
# on Ryan's choice (Dec 28, 2026) it waits [whats_live: nfl-rec-td-position-weight], switched off. True multiplies
# each player's projected targets x red zone target rate by his position's weight before a team's passing
# touchdowns are split, so a back's target counts for less than a receiver's. Only receiving touchdowns and the
# anytime-TD chance move. The weights are the position's receiving TDs per unit of (targets x red zone target
# rate) over the same for RB, WR and TE together, active players' played games 2014-18; other positions 1.
# The shadow columns log it on. Project doc claude/position-rec-td-share-test-results-2026-12-28.md.
REC_TD_POS_WEIGHT = False
REC_TD_POS_WEIGHTS = {"RB": 0.6730556362146298, "WR": 1.094040343194985, "TE": 1.0450898656145924}

# Running backs' rushing touchdowns follow the board's own carries where it marks a back down (Dec 29, 2026;
# experiments/rush_td_boosted_carries_test.py, down piece, version A): kept under the rule, 10 of 10, each
# holdout and price gain at least 4 SE, but the holdout and the prices were the seasons that produced the idea
# and the boosted carries are jumpy (tracker W16), so on Ryan's choice (Dec 29, 2026) it waits
# [whats_live: nfl-rush-td-boosted-carries-down], switched off. True: for a running back whose boosted carries
# (players_ml) are under his plain-chain carries, rush_td_proj x (boosted / plain, held to 0.5-2; under 0.5
# plain carries unchanged), then every player on his team is scaled by one factor so the team's projected
# rushing touchdowns add up as before (players_ml.rush_td_from_boosted, called in pipeline.py). Only rushing
# touchdowns and the anytime-TD chance move. The up piece (backs marked up) was a trade-off and was closed.
# Project doc claude/rush-td-from-boosted-carries-test-results-2026-12-29.md.
RUSH_TD_BOOSTED_DOWN = False

# Carry share without the 0.85 floor (Dec 2, 2026; experiments/vacated_usage_test.py, piece nfl_car, version
# A): kept under the rule, 13 of 13, plus a no-harm check on receiving that passed (Dec 10, 2026;
# experiments/carries_no_floor_receiving_check.py). Live, provisional [whats_live: nfl-car-share-no-floor];
# applied on Ryan's go-ahead, Dec 10, 2026. True divides the active players' carry shares by their actual total
# instead of max(total, 0.85), so a missing back's carries are all passed on. The calibration and the boosted
# step are refitted on history built this way, so every RB moves a little (and WR receiving yards, within
# noise on the check). Project doc claude/apply-plan-nfl-carries-no-floor-2026-12-10.md.
CAR_SHARE_NO_FLOOR = True
# Backup-QB starter pick (Nov 6, 2026; fb-value-board PR #227; FEATURES.md "Backup-QB starter pick"): when last
# game's starter isn't active, the passes go to the active quarterback with the most recent pass attempts (decayed
# pass_att_sum), then the largest share. Live, provisional [whats_live: nfl-backup-qb-pick]; kept Nov 4-10 under
# the old rule. False gives back the rule before #227 exactly (the largest share alone). Switch added Dec 17,
# 2026 (item U12) so its shadow column logs and the January recheck can turn it off without a revert.
QB_PICK_VOLUME = True

WIN_ADJ_WEIGHTS = {   # season: [a, b (market), c (board)]
    2014: [-0.0273, 0.2508, 0.8197], 2015: [-0.0556, -0.3031, 1.3857], 2016: [-0.0636, -0.1696, 1.1831],
    2017: [-0.0558, -0.1433, 1.1673], 2018: [-0.0532, 0.0679, 0.9727], 2019: [-0.0389, -0.0204, 1.0477],
    2020: [-0.0547, 0.1166, 0.9040], 2021: [-0.0724, 0.1987, 0.8406], 2022: [-0.0803, 0.1778, 0.8470],
    2023: [-0.0680, 0.3056, 0.7213], 2024: [-0.0540, 0.3201, 0.6918], 2025: [-0.0553, 0.3354, 0.6942],
    2026: [-0.0552, 0.3557, 0.6673],
}

# Franchise moves: map old abbreviations to the current one.
TEAM_ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

# ---- Rating settings (chosen on 2014-2018, see README) ----------------------
HALF_LIFE_GAMES = 9.0       # a game this many team-games ago counts half as much
OFFSEASON_CARRY = 0.55      # extra multiplier applied to everything from a prior season
RIDGE = {                   # shrinkage toward league average (plays; games for points)
    "pass": 240.0, "rush": 320.0, "sr": 360.0, "pts": 8.0,
}
MARKET_HALF_LIFE = 4.0      # weeks; the market re-prices teams quickly
QB_PRIOR_DROPBACKS = 200.0  # shrinkage for quarterback ratings
QB_REPLACEMENT = -0.13      # prior EPA/dropback (vs league avg) for an unknown QB (was -0.07; Oct 2026, FEATURES.md)
QB_HALF_LIFE_DROPBACKS = 2800.0   # about 80 team-weeks: a starter is judged on more than one season
                                  # (was 700; QB-change games, FEATURES.md)

TOTAL_WEIGHT_CAP = 0.05     # ceiling on the model's weight for totals. Totals the board flagged as
                            # positive EV have lost in every version tested (-5% to -12%, FEATURES.md),
                            # so totals stay close to the market; the wind-under angle is the totals signal.
BLEND_LOOKBACK = 8          # seasons of history used to measure how much to trust the model
                            # over the market (its edge has shrunk, so old seasons mislead)

# Current-line games (not early lines, not the final week) priced at the weight the model earns with
# Friday information (nflmodel/bettime.py; Nov 19, 2026, Ryan's call, provisional [whats_live: nfl-friday-weight], January recheck).
# False prices them at the game-day weight (w_margin) as before.
FRIDAY_WEIGHT = True
EARLY_DAYS = 4              # a game this many days away (or more) is priced as an early line,
                            # using the weight the model has earned against opening spreads

# ---- Betting settings -------------------------------------------------------
KELLY_FRACTION = 0.25       # stake = this share of full Kelly
MAX_STAKE = 0.03            # cap on any single stake, as a share of bankroll
MAX_GAME_STAKE = 0.05       # cap on the stakes flagged in one game, all sides together, bucket stakes included (sheet.cap_games):
                            # when they add up to more, every stake in the game is scaled down by the same factor
MAX_WEEK_STAKE = 0.10       # cap on everything the bet sheet flags in one week (sheet.cap_week), scaled down the same way
EDGE_HAIRCUT = True         # size stakes from the model probability shrunk toward the market's by the share
                            # of claimed edge that has shown up in past results (backtest.edge_haircut: realized
                            # profit on claimed EV, last 8 seasons, clipped to [0, 1]); EV and probabilities shown
                            # are still the model's (FEATURES.md, "Edge tests, late October 2026")
HAIRCUT_CAP = 0.0           # ceiling on the measured haircut (Ryan, Dec 9, 2026), as on the college board
                            # (cfbmodel/config.HAIRCUT_CAP). The measured share is 0.10 +/- 0.27 (2018-2025, 2,346
                            # graded bets): not distinguishable from zero, and it moves with each refit. At 0 no stake
                            # is sized from the model's own edge, and the Parlays page's game legs and the Kalshi
                            # ceiling use the market's number. None lets the measured factor through.

TEAM_NAMES = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens", "BUF": "Buffalo Bills",
    "CAR": "Carolina Panthers", "CHI": "Chicago Bears", "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns",
    "DAL": "Dallas Cowboys", "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars", "KC": "Kansas City Chiefs",
    "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers", "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins",
    "MIN": "Minnesota Vikings", "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers", "SEA": "Seattle Seahawks",
    "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers", "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}

# Primary and secondary team colours (from the nflverse teams file), used only as
# small identity swatches next to team names.
TEAM_COLORS = {
    "ARI": ("#97233F", "#000000"), "ATL": ("#A71930", "#000000"), "BAL": ("#241773", "#9E7C0C"),
    "BUF": ("#00338D", "#C60C30"), "CAR": ("#0085CA", "#000000"), "CHI": ("#0B162A", "#E64100"),
    "CIN": ("#FB4F14", "#000000"), "CLE": ("#FF3C00", "#311D00"), "DAL": ("#002244", "#B0B7BC"),
    "DEN": ("#002244", "#FB4F14"), "DET": ("#0076B6", "#B0B7BC"), "GB": ("#203731", "#FFB612"),
    "HOU": ("#03202F", "#A71930"), "IND": ("#002C5F", "#A5ACAF"), "JAX": ("#006778", "#000000"),
    "KC": ("#E31837", "#FFB612"), "LA": ("#003594", "#FFD100"), "LAC": ("#007BC7", "#FFC20E"),
    "LV": ("#000000", "#A5ACAF"), "MIA": ("#008E97", "#F58220"), "MIN": ("#4F2683", "#FFC62F"),
    "NE": ("#002244", "#C60C30"), "NO": ("#D3BC8D", "#000000"), "NYG": ("#0B2265", "#A71930"),
    "NYJ": ("#003F2D", "#000000"), "PHI": ("#004C54", "#A5ACAF"), "PIT": ("#000000", "#FFB612"),
    "SEA": ("#002244", "#69BE28"), "SF": ("#AA0000", "#B3995D"), "TB": ("#A71930", "#322F2B"),
    "TEN": ("#4495D2", "#D50A0A"), "WAS": ("#5A1414", "#FFB612"),
}
