"""Paths and model settings for the college board."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "cfb"
RAW = DATA / "raw"          # downloaded files, not committed
CACHE = DATA / "cache"      # small per-season aggregates, committed
DOCS = ROOT / "docs" / "cfb"
SITE = ROOT / "site"

# cfbfastR data, published by the sportsdataverse project on GitHub. Free, no key.
BASE = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-cfb-data/main/cfb"
FILES = {
    "schedule": "schedules/parquet/cfb_schedule_{s}.parquet",
    "teams": "cfb_teams/parquet/cfb_teams_{s}.parquet",
    "lines": "cfb_matchup_line/parquet/cfb_matchup_line_{s}.parquet",
    "pbp": "pbp/parquet/play_by_play_{s}.parquet",
    "player_box": "player_box/parquet/player_box_{s}.parquet",
}

# The full schedule, including games not yet played (the parquet schedule has finished games only).
FULL_SCHEDULE = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-cfb-raw/main/cfb/schedules/csv/cfb_schedule_{s}.csv"

FIRST_SEASON = 2014         # first season of play-by-play pulled (burn-in for ratings)
FIRST_MODEL_SEASON = 2015   # first season with betting lines; first season the game model trains on
FIRST_TEST_SEASON = 2017    # first season scored walk-forward (two seasons of training before it)
HOLDOUT_FROM = 2021         # settings are chosen on 2017-2019; 2021 on is the check
SKIP_TUNING = (2020,)       # the shortened 2020 season is scored but is in neither set

POSTSEASON_WEEK = 20        # postseason games are ordered after the regular season


def board_week(week, postseason):
    """The week the boards, archive, Recommended and touchdown tracker use (H1, Dec 13, 2026):
    POSTSEASON_WEEK for bowls and playoff games (ESPN and cfbfastR number them week 1 of
    season type 3), the schedule's week otherwise. The games frame keeps the raw week, which
    the ESPN and CFBD postseason calls need. Works on scalars and arrays."""
    import numpy as np
    out = np.where(np.asarray(postseason).astype(float) == 1, POSTSEASON_WEEK, np.asarray(week))
    return int(out) if out.ndim == 0 else out
SEASON_LEN = 22             # weeks per season on the running clock used for decay

# Garbage time: a lead bigger than this in the quarter (the usual college cutoffs).
GARBAGE_LEAD = {1: 43, 2: 37, 3: 27, 4: 21}
EPA_CLIP = 5.0              # one freak play should not swing a game's rating

# ---- Rating settings (chosen on 2017-2019) ----------------------------------
HALF_LIFE_GAMES = 9.0
OFFSEASON_CARRY = 0.55
# NFL penalties times 0.05: college ratings need far less shrinkage (more teams, wider
# talent gaps; the game model and the market-implied ratings do the rest). Grid on 2017-2019.
RIDGE = {"pass": 12.0, "rush": 16.0, "sr": 18.0, "pts": 0.4, "snaps": 0.4}
MARKET_HALF_LIFE = 8.0     # weeks (NFL 4); 8 beat 2, 4 and 12 on 2017-2019
QB_PRIOR_DROPBACKS = 800.0  # college starters are judged on more dropbacks (NFL 200); QB-change games, 2017-2019
QB_REPLACEMENT = -0.35      # an unknown quarterback, EPA/dropback vs average (NFL -0.13): college backups are much worse
                            # (-0.30 until Nov 4, 2026; -0.35 under the keep rule, experiments/cfb_qb_test.py)
QB_HALF_LIFE_DROPBACKS = 1400.0

TOTAL_WEIGHT_CAP = 0.05
BLEND_LOOKBACK = 8
# Market-residual margin (Nov 19, 2026, Ryan's call on an 11-of-12 trade-off): the adjusted spread is
# the line plus a ridge fit of (result - line) on the margin inputs and the line itself, each training
# season weighted 0.5 ** (age / STACK_HALF_LIFE), in place of the one blend weight for games priced at the
# current line. SWITCHED OFF Dec 3, 2026 (Project doc claude/fix-decisions.md, decision 0.1; fix A3): it
# never reached the game cards (slate.with_market re-blended every game with a line until PR #516), the
# holdout gain was 1.1 SE after picking 1 of 4 versions, and 2026 had been read before it was applied. It
# waits (data/whats_live.json "waiting") and goes on only if a pre-set recheck on college games kicked off
# after Nov 19, 2026 passes the keep rule. True turns it back on; the code path (PR #516) is kept.
# CFB_FEATURES.md "Market-residual margin".
STACK_MARGIN = False
STACK_ALPHA = 500.0
STACK_HALF_LIFE = 4.0

# Carry projections that follow last game's carry share (Dec 2, 2026; experiments/cfb_carry_recency_test.py,
# version B): a 13-of-15 trade-off, so it waits [whats_live: cfb-carry-swing], switched off (decision 0.3; Ryan,
# Dec 9, 2026). True adds one column to the carries and rushing-yards calibration: raw projection x s, s = (last
# appearance's carry share this season - decayed carry share) / max(decayed share, 0.05), clipped to +-1.
# Project doc claude/cfb-carry-recency-test-results-2026-12-02.md.
CARRY_SWING = False
EARLY_DAYS = 4

KELLY_FRACTION = 0.25
MAX_STAKE = 0.03
MAX_GAME_STAKE = 0.05       # cap on one game's flagged stakes together (nflmodel/config.py)
MAX_WEEK_STAKE = 0.10       # cap on one week's flagged stakes together (nflmodel/config.py)
# H-D3 (Dec 13, 2026; Ryan's call): the college price tier ("Price beats Pinnacle") carries no stake
# until its closing line value at his books is above zero by 1 SE on 50+ graded bets (sheet.price_hold).
# 148 Pinnacle-anchored bets to Dec 5: CLV +0.06% +- 0.58%, flat -9.5% +- 7.3% (claude/fix-decisions.md).
# None turns the rule off (the tier is staked as before).
PRICE_STAKE_RULE = "clv_release"
EDGE_HAIRCUT = True         # stakes from the model probability shrunk toward the market's (nflmodel/config.py)
# Ceiling on the measured haircut (Nov 1, 2026). The backtest measures the share of claimed edge
# that showed up against consensus lines (0.52); graded against Pinnacle's real 2024-2025 numbers
# the college spread edge is not there (closing line value negative at every gap) and the totals
# edge is not proven (CFB_FEATURES.md, "Graded against Pinnacle: spreads and totals"). Stakes and
# the Parlays page's college game legs use the market's number until a season of the live ledger
# against Pinnacle says otherwise. None lets the measured factor through.
HAIRCUT_CAP = 0.0
POOL = "FCS"                # every non-FBS opponent is pooled into one team
