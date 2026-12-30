# College feature tests, October 2026

The college board uses the NFL board's method (see [FEATURES.md](FEATURES.md)) with
college data from cfbfastR. Each candidate was added to the model on its own and
scored walk-forward. A feature or setting earned a place only if it lowered the raw
model's average miss on the **tuning seasons (2017-2019, 2,206 FBS-vs-FBS games with
lines)**. The **holdout (2021 to week 7 of 2026, 4,143 games)** is the check, not the
selector. The shortened 2020 season is scored but is in neither set. 2015-2016 are
training only (the first season with lines is 2015, and the model needs two seasons
to fit on).

Reproduce with `python experiments/cfb_feature_test.py`, `python experiments/cfb_qb_test.py`
and `python experiments/cfb_backtest.py`.

## Rating settings

The NFL settings, then a grid on 2017-2019 (raw model margin miss, tuning / holdout):

| Setting | Tried | Chosen | Effect |
|---|---|---|---|
| Rating shrinkage (ridge) | NFL × 0.02 to 2 | **NFL × 0.05** | 12.61 at the NFL values → 12.45 (with the 8-week market half-life). College ratings need far less shrinkage: 135 teams with much wider gaps. |
| Market-implied ratings half-life | 2, 4, 8, 12 weeks | **8 weeks** (NFL 4) | −0.01 to −0.02 against 4 |
| Recency half-life | 5, 7, 9, 12 games | 9 (as NFL) | flat (within 0.01) |
| Prior-season carry | 0.4, 0.55, 0.7 | 0.55 (as NFL) | flat |
| Game-model ridge, margin / total | 2 to 5,000 | **150 / 600** (NFL 20) | −0.03 / −0.03 |

## Margin (spreads and moneylines)

Raw model with the NFL's feature set: 12.758 (tuning), 12.542 (holdout).
Current model: **12.374 / 12.354**. Closing line: 12.221 / 12.055.

Change in average miss; for kept features, the change from having them (negative is better):

| Candidate | What it measures | Tuning | Holdout | Kept |
|---|---|---|---|---|
| **Returning production** | share of last season's production back (difference) | **−0.148** | **−0.034** | **yes** |
| **Talent × early season** | 247 team talent gap, weighted to weeks 0-5 | **−0.071** | **−0.097** | **yes** |
| **QB gap × early season** | the quarterback gap, reweighted in weeks 0-5 | **−0.039** | **−0.010** | **yes** |
| **Talent** | 247 team talent gap, all season | **−0.022** | +0.015 | **yes** |
| Returning production × early | | +0.007 | +0.003 | no |
| Offensive / defensive returning production | split instead of overall | +0.019 / +0.032 | −0.000 / +0.001 | no |
| Returning starting QB | | −0.000 | −0.001 | no |
| Market-implied ratings × early | | +0.002 | −0.003 | no |
| Points, success rate × early | | +0.002 / +0.000 | −0.002 / −0.001 | no |
| Tempo (snaps per game) | | +0.003 | −0.001 | no |
| Travel distance | away team's trip | +0.011 | −0.011 | no |
| Elevation | home stadium | +0.011 | −0.003 | no |
| Conference game × home field | | −0.000 | −0.001 | no |

The college-only preseason numbers carry most of the improvement, as expected: early in
the season the play-by-play has seen two or three games and last season's ratings are
stale. Talent all season helps on the tuning seasons and hurts slightly since, but is
kept by the rule.

*Nov 4, 2026, under the keep rule (CONVENTIONS.md "Model tests"; FEATURES.md "Re-judging past
tests under the keep rule", "Applied"):* three more margin features and the unknown-quarterback
value −0.35 (below). `d_miss_defcov`, the share of the team's core coverage defenders (by box-score
production) who recorded no stat in the previous game; `d_dve`, drive value over expected, rated
like the other metrics; `d_mid`, a mid-season head-coaching change (`cfbmodel/extra.py`). Together,
on today's model: raw miss −0.022 ± 0.012 tuning / −0.017 ± 0.011 holdout, blended −0.009 ± 0.005 /
−0.007 ± 0.005; the holdout spread record (EV>0 sides, closing line) −0.6% → +0.1%.

## Totals

Raw model with the NFL's feature set: 13.508 (tuning), 12.648 (holdout). Current model:
**13.45 / 12.60**. Closing total: 13.174 / 12.433.

| Candidate | Tuning | Holdout | Kept |
|---|---|---|---|
| **Returning defensive production (sum)** | **−0.044** | +0.002 | **yes** |
| **Tempo (snaps per game)** | **−0.011** | **−0.028** | **yes** |
| **Wind above 10 mph** | **−0.010** | **−0.022** | **yes** |
| Wind (all) | +0.001 | −0.014 | no |
| Returning offensive / overall production | −0.002 / −0.002 | −0.005 / −0.003 | no |
| Talent | +0.003 | +0.002 | no |
| Returning starting QB | +0.001 | −0.000 | no |
| Cold (below 45°F) | +0.005 | −0.002 | no |
| Elevation | +0.009 | +0.001 | no |

As with the NFL board, the totals weight in the market blend is capped at 5%.

*Nov 4, 2026, under the keep rule:* returning offensive production (`s_off_rtprod`; the offense-only
version beat overall head-to-head) and line yards per rush (`s_lyd`, rated) joined the total. Raw
total miss −0.003 ± 0.010 tuning / −0.005 ± 0.004 holdout; the blended total, 95% market, moved
+0.0001 ± 0.0007 / +0.0000 ± 0.0004 (noise). Ryan's call: applied on the raw measure.

## Quarterback changes

Games where either team started a different quarterback from its previous game (573 in
2017-2019, 987 since 2021). College backups are much worse than NFL backups, so the
NFL setting undervalued a switch.

| Setting | Tuning, QB-change games | Holdout, QB-change games | Tuning, all | Holdout, all |
|---|---|---|---|---|
| NFL-style (unknown QB −0.10, prior 200 dropbacks) | 12.330 | 12.815 | 12.420 | 12.395 |
| Unknown QB at −0.20 | 12.244 | 12.687 | 12.381 | 12.368 |
| **Current: unknown QB −0.30, prior 800** | **12.235** | **12.641** | **12.374** | **12.355** |
| Unknown QB at −0.35 | 12.233 | 12.629 | 12.372 | 12.351 |
| QB half-life 700 dropbacks | 12.233 | 12.579 | 12.382 | 12.332 |
| QB half-life 2,800 | 12.237 | 12.681 | 12.372 | 12.369 |
| QB prior 400 / 1,600 | 12.254 / 12.222 | 12.633 / 12.652 | 12.384 / 12.368 | 12.350 / 12.360 |
| No quarterback features | 12.459 | 13.064 | 12.429 | 12.441 |
| Closing line | 12.140 | 12.608 | 12.221 | 12.056 |

−0.35 and the 700 half-life were barely better or worse on tuning and were not taken
(differences under 0.005 are noise). *Nov 4, 2026: −0.35 taken under the keep rule* (better on
QB-change and all games in both periods; on today's model raw −0.0017 / −0.0045, blended −0.0004 /
−0.0013). On QB-change games the model is now within 0.03
points of the closing line since 2021.

## Data fix found during testing

The lines file and the schedule disagree on which team is home for a few neutral-site
games (Army-Navy among them). Their spreads were being applied to the wrong side; the
build now flips the lines file's numbers onto the schedule's sides.

## Missing players

There is no public college injury report and no game-day inactive list, so absences can
only be read from box scores. For each team and game, the regulars by usage over its
earlier games this season (20%+ of the carries, quarterbacks excluded; 12%+ of the
catches; two or more appearances) are checked against the team's previous game. A regular
with no stat there is presumed still out, which is all a bettor can know before kickoff.
Run `python experiments/cfb_missing_test.py`.

| Added to the current model | Tuning | Holdout | Kept |
|---|---|---|---|
| Running backs missing from the last game (difference) | +0.001 | +0.000 | no |
| Running backs, change from the three games before | −0.005 | +0.000 | no |
| Pass catchers missing from the last game | −0.000 | +0.004 | no |
| Pass catchers, change | +0.001 | +0.002 | no |
| Both groups | +0.000 | +0.003 | no |
| Totals: running backs / pass catchers missing (sum) | −0.003 / −0.001 | +0.005 / +0.002 | no |
| *Ceiling: regulars missing from this game's own box score* | +0.005 / −0.012 (totals) | −0.000 / +0.006 | *not usable* |

**Nothing helps**, not even the ceiling row, which uses who actually played (known only
after the game). Skill-position absences that show up in box scores are already in the
market-implied ratings and the quarterback adjustment. Offensive line and defensive
absences cannot be seen at all: box scores do not list linemen, and defensive stats are
only complete from 2023.

## Where the edge lives

The walk-forward backtest split by segment, 2021 on (`python experiments/cfb_segments.py`,
full output with the 2017-2019 tuning seasons in `experiments/out/cfb_segments.md`). Miss is
the average absolute error of the raw model and of the closing line. The records bet the raw
model's side wherever it is 2+ or 3+ points off the spread or 3+ off the total, at −110 at
the line rounded to the half point; opener records use a run that assumes last week's
quarterbacks and a typical wind and leave out short-week games, as the board's opener report
does. P4 is the SEC, Big Ten, Big 12, ACC and Notre Dame, plus the Pac-12 through 2023; days
are Eastern.

**Spreads** (W-L, win rate, return per bet ± s.e., at -110)

| Segment | Games | Miss: model / close | vs close, 2+ | vs close, 3+ | vs opener, 2+ | vs opener, 3+ |
|---|---|---|---|---|---|---|
| Conference tier: P4 vs P4 | 1841 | 12.20 / 11.95 | 519-490 51.4% -1.8% ± 2.9% | 338-341 49.8% -4.9% ± 3.6% | 489-469 51.0% -2.5% ± 3.0% | 327-311 51.3% -2.1% ± 3.7% |
| Mixed (P4 vs G5) | 586 | 12.31 / 11.64 | 183-169 52.0% -0.7% ± 4.9% | 143-133 51.8% -1.1% ± 5.6% | 199-175 53.2% +1.6% ± 4.9% | 156-130 54.5% +4.1% ± 5.6% |
| G5 vs G5 | 1776 | 12.52 / 12.27 | 549-499 52.4% +0.0% ± 2.9% | 411-352 53.9% +2.8% ± 3.4% | 503-471 51.6% -1.4% ± 3.0% | 354-334 51.5% -1.7% ± 3.6% |
| Day of week: Saturday | 3586 | 12.49 / 12.17 | 1068-1001 51.6% -1.4% ± 2.1% | 761-720 51.4% -1.9% ± 2.4% | 1030-989 51.0% -2.6% ± 2.1% | 732-687 51.6% -1.5% ± 2.5% |
| Midweek (Tue-Fri) | 594 | 11.46 / 11.27 | 178-148 54.6% +4.1% ± 5.1% | 127-99 56.2% +7.0% ± 6.1% | 156-118 56.9% +8.5% ± 5.6% | 100-83 54.6% +4.2% ± 6.9% |
| Sunday/Monday | 23 | 13.56 / 12.52 | 5-9 35.7% -29.7% ± 23.7% | 4-7 36.4% -28.0% ± 26.6% | 5-8 38.5% -26.6% ± 26.8% | 5-5 50.0% -4.5% ± 31.8% |
| Week of season: Weeks 0-5 | 1568 | 12.58 / 11.88 | 476-494 49.1% -6.1% ± 3.0% | 355-380 48.3% -7.6% ± 3.4% | 470-498 48.6% -7.2% ± 3.0% | 368-360 50.5% -3.5% ± 3.5% |
| Weeks 6-10 | 1519 | 12.08 / 11.97 | 447-408 52.3% -0.2% ± 3.2% | 311-268 53.7% +2.5% ± 3.9% | 421-375 52.9% +1.0% ± 3.3% | 281-262 51.7% -1.2% ± 4.0% |
| Weeks 11+ | 1091 | 12.38 / 12.36 | 322-251 56.2% +7.2% ± 3.9% | 220-174 55.8% +6.5% ± 4.7% | 292-237 55.2% +5.2% ± 4.0% | 183-149 55.1% +5.1% ± 5.1% |
| Bowls | 25 | 12.87 / 12.90 | 6-5 54.5% +4.1% ± 30.1% | 6-4 60.0% +14.5% ± 31.2% | 8-5 61.5% +17.5% ± 26.8% | 5-4 55.6% +6.1% ± 33.5% |
| **All games** | **4203** | **12.35 / 12.04** | **1251-1158 51.9% -0.8% ± 1.9%** | **892-826 51.9% -0.9% ± 2.3%** | **1191-1115 51.6% -1.4% ± 2.0%** | **837-775 51.9% -0.9% ± 2.3%** |

**Totals** (W-L, win rate, return per bet ± s.e., at -110)

| Segment | Games | Miss: model / close | vs close, 3+ | vs opener, 3+ |
|---|---|---|---|---|
| Conference tier: P4 vs P4 | 1841 | 12.26 / 12.11 | 322-295 52.2% -0.4% ± 3.8% | 283-227 55.5% +5.9% ± 4.2% |
| Mixed (P4 vs G5) | 586 | 12.32 / 11.94 | 109-107 50.5% -3.6% ± 6.4% | 110-101 52.1% -0.5% ± 6.5% |
| G5 vs G5 | 1776 | 13.12 / 13.01 | 355-295 54.6% +4.2% ± 3.7% | 313-242 56.4% +7.6% ± 4.0% |
| Day of week: Saturday | 3586 | 12.63 / 12.49 | 681-592 53.5% +2.1% ± 2.6% | 620-488 56.0% +6.8% ± 2.8% |
| Midweek (Tue-Fri) | 594 | 12.69 / 12.42 | 99-99 50.0% -4.5% ± 6.7% | 82-77 51.6% -1.5% ± 7.6% |
| Sunday/Monday | 23 | 11.27 / 10.94 | 6-6 50.0% -4.5% ± 28.8% | 4-5 44.4% -15.2% ± 33.5% |
| Week of season: Weeks 0-5 | 1568 | 12.57 / 12.40 | 331-279 54.3% +3.5% ± 3.8% | 304-248 55.1% +5.1% ± 4.0% |
| Weeks 6-10 | 1519 | 12.88 / 12.70 | 251-253 49.8% -4.9% ± 4.2% | 214-194 52.5% +0.1% ± 4.7% |
| Weeks 11+ | 1091 | 12.37 / 12.25 | 195-160 54.9% +4.8% ± 5.0% | 181-123 59.5% +13.6% ± 5.4% |
| Bowls | 25 | 12.48 / 12.53 | 9-5 64.3% +22.7% ± 25.4% | 7-5 58.3% +11.4% ± 28.4% |
| **All games** | **4203** | **12.63 / 12.47** | **786-697 53.0% +1.2% ± 2.4%** | **706-570 55.3% +5.6% ± 2.6%** |

Reading: the only edge that holds up is the one the README reports, **totals against the
opener**, and it comes from the plain segments: Saturday games (56.0%, +6.8% ± 2.8%),
G5-vs-G5 (56.4%) and P4-vs-P4 (55.5%) games, and the start and end of the season (weeks
0-5 at 55.1%, weeks 11+ at 59.5%, +13.6% ± 5.4%); it is absent in midweek games (51.6% on 159
bets) and in P4-vs-G5 games, and weeks 6-10 are flat. Against the closing total the same
rule is +1.2% ± 2.4%, so most of that edge is the line moving the model's way, and it could
not be checked on 2017-2019, which have no openers (there the model lost against closing
totals, 50.1%). On **spreads** there is no edge overall at either line (51.9%, −0.9% ± 2.3%
at 3+); midweek games (54.6% to 56.9%, about 180 to 330 bets) and weeks 11+ (55% to 56%,
+5% to +7% ± 4% to 5%) are above water while weeks 0-5 lose (48% to 49%), but the 2017-2019
splits point the other way (weeks 0-5 won 57%, midweek 50%), so these look like noise rather
than structure. Every segment's standard error is 2.5 to 7 points of return, so no two
segments differ significantly, and the Sunday/Monday and bowl rows (12 to 25 games) say
nothing.

## Graded against Pinnacle (2025 totals, Oct 31, 2026)

The college record is graded against cfbfastR's consensus lines (and live, ESPN's one book).
`experiments/pinnacle_grade.py --league cfb --seasons 2025` regrades the one college edge that
has held, **totals 3+ off the opener**, against Pinnacle's real numbers: the backfilled
Pinnacle, DraftKings and FanDuel totals in `data/market/history/cfb/2025/` (totals only, to
fit the month's credits; spreads and 2024 are for a later month). The open is Monday 12:00 UTC;
a college "close" is 10 minutes to two hours before kickoff (one snapshot covers every kickoff
within two hours). 796 games matched; results in `experiments/out/pinnacle_grade_cfb.json`.

| Model total off the opener by | Bets at Pinnacle's Monday total and price | W-L-P | Return | Line moved toward the model | CLV (EV) vs Pinnacle's close | Same games, consensus opener at −110 |
|---|---|---|---|---|---|---|
| 2+ | 373 | 201-167-5 | +4.0% ± 4.9% | +0.42 pts | −2.7% ± 0.4% | +1.7% ± 5.1% (+0.63 pts) |
| 3+ | 216 | 118-95-3 | +5.6% ± 6.4% | +0.69 pts | −1.4% ± 0.6% | +10.7% ± 6.5% (+0.85 pts) |
| 5+ | 69 | 37-30-2 | +5.4% ± 11.4% | +1.09 pts | +1.0% ± 1.1% | +9.1% ± 12.0% (+1.66 pts) |

The direction holds in 2025 (the total moves toward the model, more the bigger the gap) and the
record is positive, but against Pinnacle's Monday number it is not significant and the move is
smaller than against the consensus opener: by Monday noon Pinnacle has already taken part of
it. The edge is in betting the first number, which is what the live market log and the opener
alerts are for; a Monday price is already late. The consensus close sits 0.43 points from
Pinnacle's close on totals.

**Price tier** (a DraftKings or FanDuel total beating Pinnacle's no-vig number by 1%): 25 at the
Monday open (13-12, CLV −2.6% ± 1.4%, 32% beat the close) and 17 at the close. Too few, and at
the open they did not hold their value: college retail totals that look better than Pinnacle's
early in the week mostly mean Pinnacle moves first.

## Market-residual margin (Nov 19, 2026): an 11-of-12 trade-off, applied provisionally (Ryan's call); switched off Dec 3, 2026

**Switched off Dec 3, 2026** (`cfbmodel/config.STACK_MARGIN = False`; Project doc `claude/fix-decisions.md`,
decision 0.1; fix A3). It never reached the game cards (below), the holdout gain (-0.024 ± 0.022, 1.1 SE) was the
best of 4 versions, which is about what chance alone gives, and 2026 had been read before it was applied. The board
keeps the single blend weight, so the cards did not change. It now waits (`data/whats_live.json`, "waiting") and
goes on only if a pre-set recheck on college games kicked off after Nov 19, 2026 passes the keep rule against the
blend, with the penalty and half-life fixed. The code path (`model.market_residual`, `stack_base`/`stack_c_line`,
`slate.with_market`) stays, so turning it on is the flag.

Plan written before the run (Project doc `claude/plan-fresh-eyes-structure-tests-2026-11-19.md`), results in
`claude/fresh-eyes-structure-test-results-2026-11-19.md`; run with the PFF data. The board's two steps (ridge on
the result, then one weight toward the model) were replaced by one ridge of **result minus closing line** on the
margin inputs plus the line (S1), without the team ratings (S2), recency-weighted training seasons (S3), and S1
with S3 (S4); totals the same way (T1). Rule: better on average miss, RMS miss and side win rate on 2017-19 and
2021-25, holdout miss by 1+ SE, and better average miss on the bet-time frame (last week's QB, no injuries).

| S4 (half-life 4 seasons, penalty 500) vs the board | 2017-19 | 2021-25 | 2026 (not in the rule) |
|---|---|---|---|
| Average miss | -0.021 | -0.024 ± 0.022 | -0.076 |
| RMS miss | -0.041 | -0.013 | -0.128 |
| Side win rate, every game (as the rule counts) | -0.1 pt | +1.2 pt | +3.4 pt |
| Side win rate, same games | 53.8% vs 53.3% (1,455) | 52.9% vs 51.7% (3,732) | 51.7% vs 48.3% (625) |
| Bet-time average miss | -0.035 | -0.024 | -0.014 |

The one measure short is the 2017-19 side win rate as the rule counted it: in 2017 the board's weight was 0, so
its projection was the line and had no side, while S4's did. On the same games S4 is better. S1 and S2 were close
behind S4, S3 alone changed nothing, and T1 was worse on totals. College player projections with S4's margin moved
by under 0.01 yards in every stat and period. The NFL versions of all five were within a standard error of the
board and nothing changed there (FEATURES.md is unchanged). In the 2026 fit the quarterback inputs and returning
production carry the weight; points, talent and the market-implied ratings get almost none.


**What the board showed, Nov 19 to Dec 3, and the code fix (PR #516).** From Nov 19 to Dec 3 `slate.with_market`
re-blended **every** game with a line with the single weight (0.303), Pinnacle- and consensus-anchored alike, so no
game card, logged forecast, bet, Recommended pick or Parlays leg used the stacked margin (the Dec 3 review: all
1,642 current-line rows since Nov 20 match the plain blend; PR #516's notes said consensus-anchored games kept it,
which was wrong). Only the player projections, built from the frame, carried it, at the consensus line, so the
card and the players could disagree on the side (Texas Tech-Utah, week 14: Utah by 0.99 on the card, Texas Tech
by 0.5 for the players). PR #516 (merged Dec 3) made `model.walk_forward` keep the stack's two parts
(`stack_base`, `stack_c_line`: the fit has no intercept and no centring, so the residual is exactly base + c x
line), had `with_market` apply them at the anchor's line, and has `pipeline.run` hand the anchored margin and total
to the player projections. The flag was switched off before any board build used that code, so with it off the
cards and the players both use the blend at the anchor's line. For the recheck: the board showed, logged and
priced the plain blend on every game since Nov 19; the recheck rebuilds both arms itself.

## Not tested yet

- The wind feature graded on forecasts instead of recorded wind (needs a season of the
  logged forecasts in `data/cfb/wind_log.csv`).
- Missing players again once a season or two of game rosters with listed starters exist
  (ESPN's college game rosters only mark starters from late 2025).
- The derivative curves (team totals and first-half lines, `nflmodel/derivs.py`) are tested
  on both boards in FEATURES.md, "Derivative markets": the college half curve matches the
  key numbers at the half, and college overs on team totals and first-half totals hit 2-3
  points less often than the curve says at the high-chance lines. Grade them against
  Pinnacle's closing derivative lines once the market log has a season of them.

## Graded against Pinnacle: spreads and totals, 2024-2025 (Nov 1, 2026)

The 2024 and 2025 backfills now hold Pinnacle, DraftKings and FanDuel spreads and totals at a
Monday 12:00 UTC open and a close before each cluster of kickoffs. `python experiments/pinnacle_grade.py
--league cfb --seasons 2024 2025` (results in `experiments/out/pinnacle_grade_cfb.json`), 1,499
games with a Pinnacle Monday number; the model's side bet at Pinnacle's Monday line and price,
graded on the result and on closing line value against Pinnacle's close. Games after a short week
are left out (21).

| Model off Pinnacle's Monday number by | Bets | W-L | Return | CLV vs Pinnacle's close | Line moved toward the model |
|---|---|---|---|---|---|
| Spread, any | 1,499 | 735-732 | −3.5% ± 2.5% | −2.7% ± 0.2% | +0.21 pts |
| Spread 3+ | 537 | 270-255 | −0.9% ± 4.1% | −1.9% ± 0.4% | +0.36 pts |
| Spread 4+ | 368 | 191-170 | +1.8% ± 5.0% | −1.8% ± 0.4% | +0.38 pts |
| Total, any | 1,499 | 778-709 | −0.2% ± 2.5% | −3.5% ± 0.2% | +0.22 pts |
| Total 2+ | 718 | 400-309 | +7.5% ± 3.5% | −2.7% ± 0.3% | +0.40 pts |
| Total 3+ | 418 | 233-179 | +7.7% ± 4.6% | −1.7% ± 0.4% | +0.61 pts |
| Total 5+ | 125 | 64-57 | +1.1% ± 8.4% | −0.5% ± 0.8% | +0.82 pts |

**College spreads have no edge against Pinnacle.** The line drifts toward the model after
Monday, but by about a third of a point, short of Pinnacle's margin: closing line value is
negative at every gap and the record is flat. The model's college spread edge (CFB_FEATURES
above, the 0.52 haircut) was measured against consensus averages and one book's prices; against
the sharp number it is not there. **Totals are better but not proven**: 2+ and 3+ point gaps
won (+7.5% ± 3.5%, about two standard errors) and the line moves toward the model more the
bigger the gap, yet the price at Pinnacle's Monday number still did not beat its close. As with
the NFL, the edge, if any, is in the first number, which a Monday noon snapshot is already late for.

**Price tier** (a DraftKings or FanDuel price beating Pinnacle's no-vig number by 1%): 82 at the
open (44-38, CLV −1.8% ± 1.1%) and 62 at the close (30-32, CLV +2.5% ± 0.7%). Too few to say more.

The consensus close the backtests use sits 0.40 points from Pinnacle's close on spreads and 0.42
on totals, and differs on 33% of games.

## Graded against Pinnacle: moneylines, 2024-2025 (Nov 13, 2026)

Moneylines were added to the 2024 and 2025 backfills (h2h, 3,370 credits) and the grade re-run:
`python experiments/pinnacle_grade.py --league cfb --seasons 2024 2025`. On the college board a
moneyline is a bet only in the price tier (a DraftKings or FanDuel price beating Pinnacle's no-vig
number by 1%; never on the model's opinion, `sheet.annotate`), so that is what is graded.

| Taken at | Bets | W-L | Return | EV claimed | CLV vs Pinnacle's close |
|---|---|---|---|---|---|
| Monday open | 138 | 91-47 | −0.6% ± 6.5% | +1.8% | −0.3% ± 0.5% |
| Close | 70 | 38-32 | −12.9% ± 10.7% | +1.9% | (the close itself) |

**College moneyline prices that beat Pinnacle's don't hold.** At the open they beat Pinnacle's close
about half the time (51%) and lost the claimed edge by the close; at the close they lost. Nearly all are
favourites (131 of 138 at the open, median −193). By season at the open: 2024 −6.9% on 97 (closing line
value +0.1%), 2025 +14.4% on 41 (−1.1%). Every price-tier bet together (spreads, totals and moneylines)
at the open: 220 bets, +0.6% ± 5.9%, closing line value −0.9% ± 0.6%. Against the live record (the
price tier by book, `claude/near-misses-and-rechecks.md`) this is one more reason the January recheck
should look at college price bets by market.

**Since Dec 13, 2026 the college price tier carries no stake until it beats the close (H-D3, Ryan's
call).** The live record agreed with the backfill: 148 Pinnacle-anchored price bets (Oct 30 - Dec 5)
closed at +0.06% ± 0.58% CLV (game-clustered) with a flat return of −9.5% ± 7.3%, and bets with a
bigger flagged edge closed no better (2%+: 37 bets, −0.2% ± 1.1%; 3%+: 9 bets, −1.7% ± 3.2%). The bets
stay on the sheet and in the ledger at no stake ("Track only") and are staked again automatically once
their CLV at DraftKings, FanDuel and Kalshi is above zero by 1 SE on 50+ bets (`sheet.price_hold`;
CONVENTIONS.md). The NFL price tier is unchanged.

The same run, on today's model, moved the opener-gap totals slightly: total 3+ 404 bets +11.5% ±
4.7%, line moved +0.66 pts toward the model, closing line value against Pinnacle still −1.4% ± 0.4%.
Spreads unchanged (no edge).

## Drive ratings, FEI / SP+ style (tested Nov 2, 2026: not kept; dve applied Nov 4 under the keep rule)

FEI rates college teams per drive (points against what the starting spot was worth) and SP+ has
a "finishing drives" factor; the board rates per play and per game. Two new rated metrics from
the same play-by-play, rated like the others (opponent-adjusted ridge, recency decay, last season
at 0.55), weighted by drives or trips: **dve**, points per drive minus the 2014-2016 average for
that starting spot, and **fin**, points per trip that reached the opponent's 40. Garbage-time
drives, drives starting with under a minute left in a half, and drives that ran out the half
without a score are dropped. About 10 drives and 5 trips per team-game.
`python experiments/cfb_drive_test.py` (results in `experiments/out/cfb_drive_test.json`).

Rule, set before running: ridge chosen on 2017-2019 from a three-value grid; kept only if the
average miss drops in tuning and holdout, the holdout by at least 2 paired standard errors.

| Added | Tuning (2017-19) | Holdout (2021-25) |
|---|---|---|
| Margin + drive value | −0.005 ± 0.009 | −0.004 ± 0.007 |
| Margin + finishing | +0.003 ± 0.005 | 0.000 ± 0.003 |
| Margin + both | −0.005 ± 0.009 | −0.005 ± 0.007 |
| Total + drive value | −0.006 ± 0.013 | +0.002 ± 0.010 |
| Total + finishing | +0.015 ± 0.011 | −0.001 ± 0.004 |
| Margin, points rating swapped for drive value | +0.075 ± 0.030 | +0.032 ± 0.024 |

**Nothing here.** Drive value moves the margin model by under a hundredth of a point, well inside
its noise (0.6 standard errors on the holdout); finishing drives does nothing. The per-play
ratings plus the points rating already carry what drives measure, and drive value is a worse
stand-in for the points rating, not a better one. Too small to count as a near-miss.

## Down splits, line yards and havoc (tested Nov 2, 2026: not kept; line yards in the total from Nov 4 under the keep rule)

CollegeFootballData's adjusted metrics and SP+ split success rate by standard and passing downs,
rate the line by line yards per rush, and track havoc (tackles for loss, sacks, interceptions,
forced fumbles, pass breakups per play). From cfbfastR's own columns, over the board's
non-garbage scrimmage plays, four new rated metrics: standard-down success, passing-down success,
line yards per rush (each run clipped to −6..7) and havoc allowed per play, each rated like the
others and weighted by its plays. `python experiments/cfb_downs_havoc_test.py` (results in
`experiments/out/cfb_downs_havoc_test.json`). Rule, set before running: ridge chosen on 2017-2019
from a three-value grid; kept only if the average miss drops in tuning and holdout, the holdout by
at least 2 paired standard errors.

| Added | Margin, tuning | Margin, holdout | Total, tuning | Total, holdout |
|---|---|---|---|---|
| Standard-down success | +0.009 ± 0.004 | −0.003 ± 0.002 | −0.002 ± 0.003 | +0.002 ± 0.002 |
| Passing-down success | +0.006 ± 0.005 | 0.000 ± 0.001 | 0.000 ± 0.002 | +0.002 ± 0.001 |
| Line yards per rush | +0.004 ± 0.014 | −0.018 ± 0.012 | −0.001 ± 0.001 | −0.001 ± 0.002 |
| Havoc allowed | +0.004 ± 0.005 | +0.006 ± 0.006 | −0.003 ± 0.006 | +0.003 ± 0.005 |
| All four | +0.017 ± 0.015 | −0.013 ± 0.012 | −0.006 ± 0.007 | +0.002 ± 0.005 |

**Nothing here.** Every one is worse on 2017-2019 for spreads, and nothing reaches 2 standard
errors on the holdout. Line yards was the closest (1.6 standard errors on the holdout, worse on
tuning), too weak for the near-miss list. The overall success rate and the pass and rush ratings
already carry what these splits measure.

## Returning production from PFF that counts incoming transfers (Nov 5, 2026): mixed, Ryan's call

`experiments/cfb_pff_returning_test.py` (rule committed before the first run). For each team-season,
the players on this season's CFBD roster are matched by name to last season's PFF college players on
any team (98,348 matches since 2018, 15,077 of them transfers in), and valued at last season's PFF
snaps × (snap-weighted grade − 60), clipped at 0. Offense and defense summed separately. Margin:
home minus away (`d_pffret`); total: both teams' sums, centred (`s_pffret_off`, `s_pffret_def`).
The first run had a numerical bug in the total features (a filled constant kept a rounding-size
spread that the ridge's standardisation blew up in 2018, +1.11 points); fixed and every version
re-run, disclosed in the script. Raw model, average miss (weeks 0-5 in brackets, reported only):

| Version | Tuning 2017-19 margin / total | Holdout 2021+ margin / total |
|---|---|---|
| Current model | 12.359 / 13.452 (12.420 / 13.169) | 12.334 / 12.619 (12.572 / 12.575) |
| **A: margin + d_pffret, total + s_pffret_off/def (chosen)** | **12.354 / 13.447** (12.394 / 13.168) | **12.313** / 12.630 (12.522 / 12.587) |
| B: margin + d_pffret × early only | 12.366 / 13.452 | 12.309 / 12.619 |
| C: A + d_pffret × early | 12.375 / 13.447 | 12.305 / 12.630 |
| D: A replacing CFBD returning production | 12.492 / 13.488 | 12.323 / 12.631 |

A against the current model (paired): tuning margin −0.005 (SE 0.010), total −0.005 (SE 0.012);
holdout margin **−0.022 (SE 0.009)**, total **+0.011 (SE 0.008)**. Margin better in 2019 and in four
of the five holdout seasons through 2025 (2026 to date −0.067); weeks 0-5 on the holdout −0.050. The
feature only exists from 2018, so on the tuning seasons only 2019 could move. Mixed (holdout total
worse), so not kept by the rule: it goes to Ryan. The margin and total models are fitted separately,
so A's margin half on its own is exactly A's margin numbers with the totals unchanged.

*Applied Nov 6, 2026 (Ryan's choice: the margin half only):* `cfbmodel/pff_returning.py` adds
`d_pffret` to the margin model; the totals are unchanged. The production code reproduces the test
(margin 12.354 / 12.313, totals 13.452 / 12.619). Update college board checks out PFF
`ncaa/**/*_defense_summary.csv.gz` too; without the PFF data `d_pffret` is 0 and the board runs as
before. Shown in the spread card under "Talent and returning production".

## Fixes from the Nov 11, 2026 review, tested (Nov 11, 2026): none kept

`experiments/review_fix_tests.py cfb` (rules written first; run with the PFF returning production).
College 2026 is what prompted both: the model misses by 12.38 against the line's 11.55 through week
10, where the usual gap is 0.2 to 0.3.

**T3. A first-FBS-season feature (`d_newfbs`): not kept.** Eleven team-seasons since 2015 (Charlotte
2015 to Sacramento State and North Dakota State 2026). Raw margin miss +0.048 (SE 0.022) on 2017-19
and +0.005 (SE 0.007) on 2021-25: worse on both. In the 84 earlier games with a first-year team the
feature made the miss 1.5 points worse (12.69 to 14.22): earlier newcomers played about as the model
already said. On 2026's 15 such games it helped by 0.37 (SE 0.48), which is one season and not in
the rule.

**T4. The blend weight sees this season's games: not kept.** Market-adjusted margin miss +0.023
(SE 0.015) on 2017-19 and 0.000 on 2021-25. In 2026 it would have walked the weight from 0.30 down to
0.24 by week 10 and lowered the miss by 0.014 (SE 0.007), again one season outside the rule.

## PFF unit ratings vs production, college (Nov 11, 2026): descriptive check

The college run of FEATURES.md "PFF unit ratings vs production" (`experiments/pff_unit_check/cfb.py`,
`cfb_split.py`; same definitions; points only, no play-by-play measures). Regular season 2017-2025,
8,892 FBS team-games with both teams' PFF units and three earlier games; 8,058 of 8,447 games matched
to PFF. Bowls did not match on week numbers and are not covered.

The continuous unit drop is unusable in college: its sign is backwards and large (own OL −2.15
points per grade point, t −9.1; against the spread −2.72, t −9.8), because blowouts put the backups
on the field, so the lineup follows the score. Only the count of regulars with zero snaps is read.

| Regulars missing | Games | Points vs expected | Points vs closing team total | Cover |
|---|---|---|---|---|
| Own OL, 2+ | 364 | +0.52 ± 0.66 | +0.42 ± 0.56 | 47.9% |
| Own WR/TE, 1 | 1,774 | −0.57 ± 0.31 | −0.11 ± 0.27 | 49.3% |
| Own WR/TE, 2+ | 225 | −0.84 ± 0.87 | −0.60 ± 0.76 | 48.9% |
| Opposing DL, 2+ | 86 | +1.41 ± 1.40 | +3.77 ± 1.26 | 68.6% |
| Opposing LB, 1 | 811 | −0.34 ± 0.46 | +0.59 ± 0.40 | 51.2% |
| Opposing DB, 1 | 1,648 | −0.04 ± 0.33 | +0.94 ± 0.28 | 54.5% |
| Opposing DB, 2+ | 184 | −0.25 ± 0.97 | +1.24 ± 0.84 | 51.6% |

(With no regular missing the baseline against the team total is about +0.3 to +0.6.) Nothing reaches
2 standard errors on points against the team's own expectation. One market lead: the team facing a
secondary that is missing a regular covered 989 of 1,823 (54.3%) in 2017-2025: 55.9% in 2017-21,
52.1% in 2022-25, and 66 of 109 in 2026. It does not come with more points than the offense's own
trend, so it may be marking teams that are coming apart (mid-season opt-outs and departures) more
than a coverage effect. It uses who actually played, which college books and bettors mostly could
not know before 2024's availability reports. A lead for a bet-time test on the official reports
(`docs/cfb/availability.json`, 2026 only so far), not a change.

## An early-season rule for spread bets (Nov 20, 2026): fails its first check; nothing changes

Lead: Ryan's question whether leaving out weeks 1-4 improves the percentages. An after-the-fact look
at every game's side said yes by 1.0 to 2.2 points in three periods (Project doc
`claude/cfb-weeks-1-4-look-2026-11-20.md`); "Where the edge lives" above had the same pattern on
2021+ flagged bets and the opposite on 2017-19. Rule written first (Project doc
`claude/plan-cfb-early-season-rule-test-2026-11-20.md`); `experiments/cfb_early_season_rule_test.py`,
committed before its first run (a9f0095; an import fix followed before any number was produced).

Bets: today's board number (the market-residual margin) T+ points off the closing spread, and the
bet-time raw model T+ off the opening spread (2021 on, short weeks out), at −110. T was fixed from bet
counts alone: 2+ left only 118 tuning bets in weeks 1-4, so T = 1 for every cell.

| At 1+ | Weeks 1-4 | Weeks 5+ |
|---|---|---|
| Close, 2017-19 | 164-125, 56.7%, +8.2% ± 5.5% | 493-416, 54.2%, +3.5% ± 3.1% |
| Close, 2021-25 | 246-235, 51.1%, −2.3% ± 4.3% | 735-600, 55.1%, +5.0% ± 2.6% |
| Opener, 2021-25 | 412-424, 49.3%, −5.8% ± 3.2% | 1,048-921, 53.2%, +1.6% ± 2.1% |
| Close, 2026 so far | 27-37, 42.2%, −18.9% ± 11.5% | 82-61, 57.3%, +9.2% ± 7.7% |
| Opener, 2026 so far | 84-87, 49.1%, −6.1% ± 7.2% | 161-151, 51.6%, −1.5% ± 5.3% |

**Check 1 fails:** on 2017-19 the early weeks returned more than the rest (gap −4.7 points), so by the
rule nothing goes further. Checks 2 to 4 hold: on 2021-25 weeks 5+ beat weeks 1-4 by 7.3 points of
return at the close (± 5.0) and 7.4 at the opener, and 2026 so far agrees at both lines.

Reported, not used. The tuning check depends on the threshold: at 2+ (+7.8% against +3.7%) and at
0.5+ (+2.6% against −0.7%) weeks 5+ were ahead on 2017-19 too; only at the 1+ the counts rule chose
were they behind. So 2017-19 neither confirms nor contradicts the pattern; it is too thin to say.
Opener bets beat the close by about 0.45 points in both parts of the season, so the early-week
losses are not for lack of line movement. Weeks 5-9 against 10+ show no steady order.

Reading: every season since 2021 points the same way and one plausible cause dates from then (the
one-time transfer rule and NIL, both 2021, make early-season rosters harder to rate from last year),
but that is a story fitted after the fact, and the rule set beforehand says stop. College sides are
unstaked, so nothing is lost by waiting. The honest next test is 2027's weeks 1-4, named now: flagged
spread bets at 1+ in weeks 1-4 will return less than in weeks 5+, at the close and at the opener.

## A batch run while Ryan was away (Nov 20, 2026): the opener edge was real through 2020 and is gone since; nothing kept

Plan with every rule, written before any run: Project doc `claude/plan-batch-tests-2026-11-20.md`. All
scripts were committed (817cb1f) before any of them ran. Results doc:
`claude/batch-tests-results-2026-11-20.md`. Nothing on the board changes.

### T1. Opening spreads back to 2015 (`experiments/cfb_openers_2015_test.py`): a diagnostic

The Prediction Tracker's season files (`data/cfb/outside/`) carry an opening spread for every season; the
board's own openers start in 2021. Validation on 2021-25 (3,545 games): correlation 0.990 with the
board's opener, average gap 0.98 points, 55% within half a point. It passes the pre-set bar (0.97,
under 1 point) narrowly, so the two are similar openers, not the same number. On 2021-25 they grade
alike: 2+ off the file's opener 1,043-943 (52.5%), off the board's own 1,076-959 (52.9%).

The bet-time raw model 2+ points off the opener, at −110 at the opener, short weeks out:

| Period | 2+ | 3+ | CLV at 2+ |
|---|---|---|---|
| 2017-19 | 648-489, 57.0%, +8.6% ± 2.7% | 460-334, 57.9%, +10.4% ± 3.3% | +0.79 pts |
| 2020 | 163-125, 56.6%, +8.0% ± 5.5% | 127-94, 57.5%, +9.6% ± 6.3% | +1.81 |
| 2021-25 | 1,043-943, 52.5%, +0.3% ± 2.1% | 730-656, 52.7%, +0.5% ± 2.5% | +0.69 |
| 2026 so far | 182-163, 52.8%, +0.7% ± 5.1% | 132-130, 50.4%, −3.8% ± 5.9% | +1.53 |

By the reading fixed beforehand, 2017-19 is above 0% at both thresholds: a second period behind the
opener edge. **The fuller reading is that the edge was there through 2020 and has not been since 2021.**
2017-19 are the seasons the rating settings were chosen on (against results, not openers), which
flatters them somewhat, but 2020 is in neither set and shows the same +8%. From 2021 the line still
moves toward the model by about as much (CLV +0.7 points) and the bets no longer win.

The early weeks carry the change. At 2+ off the opener:

| Period | Weeks 1-4 | Weeks 5+ |
|---|---|---|
| 2017-19 | 205-133, 60.7%, +15.4% ± 5.0% | 443-356, 55.4%, +5.7% ± 3.3% |
| 2021-25 | 322-327, 49.6%, −5.2% ± 3.7% | 721-616, 53.9%, +2.9% ± 2.6% |
| 2026 so far | 63-67, 48.5%, −7.5% ± 8.4% | 119-96, 55.3%, +5.6% ± 6.4% |

Weeks 1-4 went from the best part of the season to the worst. That fits the early-season test above:
its 2017-19 check failed because early weeks used to be good, and they have been bad every season
since 2021. The one-time transfer rule and NIL both date from 2021; a preseason rating built on last
year's team is worth less than it was. That is still a story fitted afterwards. Weeks 5+ are positive
in all three periods (+5.7%, +2.9%, +5.6%), none of them far from zero on its own.

### T2. A separate early-season weight (`experiments/cfb_early_weight_test.py`): fails on tuning

A (separate market-residual fits for weeks 1-4 and 5+) was better on 1 of 6 tuning measures (miss
12.174 to 12.198). B (the board's move off the line scaled by k in weeks 1-4, k learned from earlier
seasons' early weeks) was better on 0 of 6: its k was 1.0 to 1.5 through the 2021 fit, so on 2017-19 it
changed almost nothing. Nothing went to the holdout. Reported: k has been 0.61 to 0.72 in every fit
since 2022, the data's own estimate that the early-week number deserves about two-thirds of its
weight now, and on 2026's weeks 1-4 B's miss was 11.129 to 11.085 (−0.044 ± 0.025).

### T3. A market weight from recent accuracy, nfelo's idea (`experiments/recent_accuracy_weight_test.py`): fails on tuning

Board number + c × (raw model − line) × the two teams' recent edge over the line. On 2017-19 all three
versions made the average miss worse (+0.002 to +0.008) and none was better on all three measures.
The fitted c is negative in most seasons: the opposite of nfelo's direction.

### T5. Does a bigger gap win more? (`experiments/gap_size_diagnostic.py`): only at 2+

| Board number off the closing spread by | 2017-19 | 2021-25 | 2026 so far |
|---|---|---|---|
| under 0.5 | 269-240, 52.8% | 519-470, 52.5% | 119-114, 51.1% |
| 0.5 to 1 | 224-230, 49.3% | 444-432, 50.7% | 92-89, 50.8% |
| 1 to 2 | 382-325, 54.0% | 607-558, 52.1% | 90-77, 53.9% |
| 2 or more | 275-216, 56.0%, +6.8% ± 4.2% | 374-277, 57.5%, +9.5% ± 3.6% | 19-21, 47.5% |

The 2+ bucket stands out in both older periods; below it the gap does not rank bets (0.5 to 1 is the
worst bucket in both). 2026 has 40 such games and they are 19-21.

### T6. The board number at real closing prices, 2024-25 (`experiments/cfb_board_real_prices.py`): does not survive

The side of the board's number, by its gap from Pinnacle's closing spread, bet at the better of
DraftKings' and FanDuel's closing line:

| Gap | DraftKings/FanDuel | Pinnacle | Consensus at −110 |
|---|---|---|---|
| any | 837-726, 53.6%, +1.8% ± 2.4% | 809-725, +2.2% ± 2.4% | 773-704, −0.1% ± 2.4% |
| 1+ | 424-359, 54.2%, +2.9% ± 3.4% | 406-358, +2.9% ± 3.4% | 379-340, +0.6% ± 3.5% |
| 2+ | 148-134, 52.5%, −0.3% ± 5.6% | 142-134, −0.3% ± 5.6% | 126-114, +0.2% ± 6.0% |

By the reading fixed beforehand (above 0% at both 1+ and 2+), it fails at 2+: the 57% at 2+ on consensus
lines is not there at real prices in 2024-25 (2024 was 82-60, 2025 was 66-74). Every row is within
about one standard error of zero. Taking the better of two books' lines was worth about 2 points of
return over the consensus line on the same sides, which is line shopping, not the model. No 2026
backfill exists to add.

### T7. Opener bets at Pinnacle's Monday price, by part of season (`experiments/cfb_opener_real_price_split.py`): weeks 5+ break even, weeks 1-4 lose

Added after T1 (Project doc `claude/plan-batch-tests-addendum-t7-2026-11-20.md`, written before the run).
`experiments/pinnacle_grade.py`'s college opener bets for 2024-25, built as that script builds them
(its own raw bet-time run, without the board's extra inputs), split by week.

| Spreads, at Pinnacle's Monday line and price | Weeks 1-4 | Weeks 5+ |
|---|---|---|
| 2+ | 127-130, 49.4%, −4.9% ± 5.9% | 273-252, 52.0%, +0.0% ± 4.1% |
| 3+ | 97-103, 48.5%, −6.5% ± 6.8% | 175-155, 53.0%, +1.9% ± 5.1% |

By the letter of the reading fixed beforehand, weeks 5+ are above 0% at both thresholds and above weeks
1-4 at both. In substance weeks 5+ break even at a real price and weeks 1-4 lose about 5%; neither is
distinguishable from zero on two seasons. The direction matches every other split of 2021 on.

**Totals from the same run** (not part of the reading): 2+ off Pinnacle's Monday total 389-300, 56.5%,
+7.5% ± 3.6%; 3+ 232-166, 58.3%, +11.0% ± 4.7%, alike in both parts of the season. That is the October
regrade's totals lead again with today's code.

**And then 2026** (exploratory, the board's bet-time run against the consensus opening total at −110,
short weeks out; `/work` script, not committed):

| Model off the opening total by | 2021-25 | 2026 so far |
|---|---|---|
| 2+ | 986-829, 54.3%, +3.7% ± 2.2% | 129-149, 46.4%, −11.3% ± 5.6% |
| 3+ | 640-497, 56.3%, +7.4% ± 2.8% | 69-91, 43.1%, −17.2% ± 7.3% |

The one college lead that had held at a real price has lost in 2026, at both thresholds and in both
parts of the season, while the line still moved the model's way (+0.7 to +0.9 points). In 2021-25
nearly all of it came from unders (2+: 334-222, 60.1%, against overs 652-607); in 2026 unders are 38-45.
One bad season does not cancel five, but it is the only season the lead had not been fitted around,
and it is the reason these stay unstaked.

## Elastic net and the props pruning test (Nov 29, 2026): nothing changes

Both leagues; written up in FEATURES.md under the same heading. College: the elastic net market-residual
margin and total failed on tuning; every college props addition that could be scored stays (PFF skill
pairs, QB rushing shift, role change in rushing (switched off Dec 4, 2026 by decision 0.2, fix D4; waiting), Parlays nudge). The big-underdog QB term and the
Questionable/GTD shading cannot be switched off on 2017-25 and stay with their January rechecks.

## The wind under on archived forecasts (Dec 2, 2026): not proposed; college wind stays a display tag

The NFL wind tier's forecast test (FEATURES.md) applied to college: outdoor FBS games with a closing total,
2022 on, kickoff-hour wind from Open-Meteo's archives (`data/cfb/cache/forecast_wind_history.csv`, 3,699
games, 100% of eligible games each season). `python experiments/cfb_wind_forecast_backtest.py`; plan and
results in the Project docs `claude/plan-cfb-wind-under-forecast-backtest-2026-12-01.md` and
`claude/cfb-wind-under-forecast-results-2026-12-01.md`.

| Forecast 10-19 mph, 1 day ahead, 2024 to Nov 2026 | Record | Return | Finals minus line |
|---|---|---|---|
| Closing total (consensus) | 250-231-1 (52.0%) | −0.8% ± 2.3% | +0.58 |
| Opening total (consensus) | 266-214-2 (55.4%) | +5.8% ± 2.3% | −0.40 |

The rule needed more than 52.4% at both lines and finals below the close: it fails at the close. The
consensus total drops about a point in the band from open to close; with games whose total dropped 1.5+
removed, the opener edge is gone (−1.7%). Game-morning forecasts (2022-26): 310-308 at the close, −4.2%.
Betting the opener at real DK/FD prices was not tested: Ryan closed it on Dec 2, 2026 (the openers post 5+ days
out, and 2-3-day forecasts showed nothing at the opener: −0.1% and +1.8%). Do not test unless Ryan asks.

## College carries following last game's carry share (Dec 2, 2026): trade-off, 13 of 15

Plan written before the run: Project doc `claude/plan-college-carry-recency-test-2026-12-02.md`.
Script `experiments/cfb_carry_recency_test.py` (committed before its first run), scores
`experiments/out/cfb_carry_recency_test.json`. Lead: the Dec 2 usage look 1b (college RB carries miss
+0.54 per 10 share points of last game's swing, holdout). Versions: A carry share on its own half-life
(2 games chosen from 2-4), B one calibration column raw × s, s = (last appearance's carry share this
season − decayed share) / max(decayed, 0.05), clipped ±1. Both better on all tuning measures; B chosen.

| B minus current (MSE, SE) | Tuning 2017-19 | Holdout 2021-25 | 2026 |
|---|---|---|---|
| RB carries, game-day | −0.40 (0.09) | −0.64 (0.06), 10.2 SE | −0.81 (0.14) |
| RB carries, bet-time | −0.43 (0.09) | −0.65 (0.07), 9.9 SE | |
| RB rushing yards, game-day | −3.3 (2.2) | −8.0 (1.5), 5.4 SE | −12.7 (3.7) |
| RB rushing yards, bet-time | −3.6 (2.2) | −8.5 (1.6), 5.3 SE | |

DK/FD rush-yard main lines (Brier, candidate − current): 2024 game-day +0.00035 (0.00098) and bet-time
+0.00067 (0.00110), the two misses; 2025 −0.00061 (0.00101) and −0.00026 (0.00111); floor rungs 2025
−0.00037 (0.00048). The board stays about 0.005-0.01 Brier behind the books at these lines. The look's
slope on s fell from 1.84 to 0.27 carries per unit. Trade-off for Ryan; nothing on the boards changed.

## Passing on a missing player's usage: the 0.85 share floor (Dec 2, 2026): not kept

Same test and plan as FEATURES.md "Passing on a missing player's usage". College pieces, scores
`experiments/out/vacated_usage_test_cfb.json`. Neither piece had a version better than the current
board on every tuning measure, so neither holdout was read:
- Carries (car_share): A, B (floor 0.60) and C all worse on bet-time rushing yards (MSE +5.1 to +5.8,
  about 3 SE); A and B better on game-day carries (−0.05, 1.6 SE). C changed nothing at game-day.
- Catches (rec_share): A, B (0.70), C all worse on bet-time receptions and receiving yards (under 2 SE).
College game-day "active" is who appeared; before 2026 there is almost no pre-game absence information.
Nothing on the boards changed.

## College prop widths fitted at bet time (Dec 3, 2026): one piece kept provisionally, nothing applied

From the outside review. Plan and amendments before any scoring: Project docs
`claude/plan-cfb-bet-time-prop-widths-test-2026-12-03.md` (+ amendments); results
`claude/cfb-bet-time-prop-widths-results-2026-12-03.md` and its addendum. Script
`experiments/cfb_bettime_widths_test.py` (needs `PFF_DATA_DIR`; writes scores only), output
`experiments/out/cfb_bettime_widths_test.json`, `..._live_2026.json`, `..._floor_rungs.json`.

Today's widths were fitted on the game-day table. A: refitted on bet-time rows 2017-21 with shut-outs. B: refitted
without them plus a separate chance of recording nothing. Six measures a piece (Brier at Typical and the 20/80 range
on 2017-21 and 2022-25; Brier at the 2024 and 2025 DK/FD lines), bet-time projections, expected players who took the field.

| Piece | Result |
|---|---|
| Passing yards, RB rushing yards | Not kept: no better at Typical on tuning |
| Passing TDs | Not tested in effect: priced by their own correction, which was not refitted |
| WR receiving yards | Trade-off, 4 of 6 (A and B): Typical -0.0040 / -0.0075 (13 SE); 2024 lines flat; 2025 lines worse (+0.0010 ± 0.0005, +0.0025 ± 0.0013) |
| TE receiving yards | Trade-off, 5 of 6 (A and B): Typical -0.0100 / -0.0161; 2025 lines better; 2024 lines not better by 1 SE |
| RB receiving yards | **A kept by the rule, provisional (6 of 6)**: Typical -0.0011 ± 0.0004, range -0.019 ± 0.005, 2024 lines -0.0015 ± 0.0012 (169 props), 2025 -0.0004 ± 0.0011 (131). Reported: 2026 live +0.0011 ± 0.0014 (104 props); 2025 floor rungs -0.0052 ± 0.0019 (279) |

Not applied: waiting on Ryan. Same reading as the Nov 18 shut-out test for receivers: large gains against the player's
own Typical line, none at posted lines, so it is a Players-page question more than a pricing one.

## A skewed curve for totals (Dec 3, 2026): not kept (college half; full entry in FEATURES.md)

College tuning 2018-20: both versions worse than the board's curve; nothing kept. See FEATURES.md, same heading.

## How many seasons the passing-yards calibration uses (Dec 3, 2026): the board's two seasons stand

Full entry in FEATURES.md; `experiments/passing_history_test.py`, results
`claude/passing-calibration-history-results-2026-12-03.md`. The college board calibrates on the previous
two seasons (with the defense-against-position step fitted on one earlier season); the tests score up to
six. One, two (with the fuller defense-against-position fit), three and six seasons were compared for
passing yards. On 2017-19 only six beat the board, by 0.4 SE (92.888 to 92.879 game-day, 92.732 to 92.723
bet-time). On 2021-25 six was **worse**: RMSE 88.176 to 88.287 game-day (2.4 SE) and 87.733 to 87.859
bet-time (2.8 SE). DK/FD lines: 2024 better (−0.00024 ± 0.00033 both ways), 2025 worse (+0.00075 ± 0.00080
game-day, +0.00100 ± 0.00101 bet-time; reliability 0.0032 to 0.0054). Better on 4 of 8; lines matched 98%.
Nothing changed.

## College totals at weight 0 at the current line (Dec 4, 2026, fix E3): trade-off, 3 of 7; the 5% weight stands

Pre-set test (Project doc `claude/plan-cfb-totals-weight-zero-2026-12-04.md`; `experiments/cfb_totals_weight_zero_test.py`,
scores in `experiments/out/cfb_totals_weight_zero.json`; results `claude/cfb-totals-weight-zero-results-2026-12-04.md`).
Lead: the Dec 3 review found the 2026 board total (line + 5% of the model's gap) 2.5 SE worse than the line. Candidate Z:
the total at the current line is the line (weight 0). Played FBS games with a closing total, Z minus current, SE by game.

| Measure | Tuning 2017-19 | Holdout 2021-25 |
|---|---|---|
| Average total miss | −0.0002 ± 0.0003 (Z better) | **+0.0059 ± 0.0027 (Z worse, 2.2 SE)** |
| RMS total miss (paired MSE) | −0.009 ± 0.010 | **+0.296 ± 0.084 (3.5 SE)** |
| Total Brier at the closing total | −0.000005 ± 0.000007 | **+0.00017 ± 0.00007 (2.5 SE)** |
| Brier at DK/FD closing totals 2024-25 (3,117 rows, 1,579 games) | — | **+0.00031 ± 0.00010 (3.1 SE)** |

Better on 3 of 7, and the three are hollow: the walk-forward weight was 0, 0.007 and 0 in 2017-19, so the two versions
are the same number in 2017 and 2019. Where the board actually used 0.05 (2021-25) the line alone was worse on every
measure by 2-3.5 SE. Not applied; the cap stays at 0.05. The 2026 lead (market − board −0.017 ± 0.008 points of average
miss on 376 current-line games) is the season the January recheck of the totals cap already covers. Uncapped weights,
reported only: 0.12 (2021-22), 0.09 (2023), 0.13 (2024), 0.19 (2025), 0.25 (2026). Run twice, identical output.

## A late-season level factor for player projections (Dec 5, 2026, fix E6): not kept, nothing went to the holdout

Pre-set test (Project doc `claude/plan-cfb-late-season-level-2026-12-05.md`; `experiments/cfb_late_season_level_test.py`, scores in
`experiments/out/cfb_late_season_level_test.json`; diagnosis `experiments/cfb_late_season_level_diag.py`; results
`claude/cfb-late-season-level-results-2026-12-05.md`). Lead: the Dec 3 review found the board's 2026 college projections high
(passing −7.78 ± 2.31, receiving −2.59 ± 0.39 yards, result minus projection). Traced before the plan: the archive's weeks 1-7 are
backfilled, not live; live rushing sits 2.2 yards above the rebuilt chain (an input gap, not tested); and receiving runs high in
weeks 8+ in all ten seasons (passing in 2022-26). Versions, weeks 8+ only: A projection × (1 + k), k = earlier seasons' weeks-8+
Σ(result − projection) / Σ projection per piece and stat; B half of it. Seven measures a piece (six for passing): squared miss
(bet-time yards and volume, game-day yards, 2021-25; bet-time yards 2018-19), Brier at the DK/FD main lines 2023-25 (bet-time,
game-day) and at the floor rungs.

| Piece | B (tie-break) | Fails on |
|---|---|---|
| QB passing yards | 4 of 6 | main lines, both ways (+0.00023 ± 0.00084, +0.00048 ± 0.00085) |
| WR receiving | 3 of 7 | main lines, floor rungs (+0.00048 ± 0.00015), 2018-19 |
| TE receiving | 5 of 7 | floor rungs, 2018-19 |
| RB receiving | 3 of 7 | main lines, floor rungs, 2018-19 |
| RB rushing | 1 of 7 | all but the game-day lines (k ≈ 0) |

Version A did no better on any piece. The factor fixes the yardage level for everyone (squared miss better for passing and
receiving, 2021-25) but not at the books' lines: posted players were not high in 2023-25, so moving them down made the line and
rung chances worse. Nothing changed on the boards. Run twice, identical output. The 2023 line history matches only ~60% of names
(FanDuel added team suffixes that season); 2024-25 match 97-99%.

## The books' no-vig or a capped blend as the college prop price (Dec 5, 2026, fix E8): Props section a trade-off (7 of 8), Parlays nudge stays (full entry in FEATURES.md)

On 2024-25 lines (game-day and bet-time), the books' no-vig (A) and A + 20% toward the model capped at 3 points (B) both beat the model's chance on 7 of 8 measures for the college Props section's headline. Both lose on passing TDs, where the model carries the provisional `pass_td|QB` map (fitted on 2024, so in-sample there; switched off Dec 13, 2026 by fix H2 for clipping its tails to 0.1% and 99.9%). B beats A by 0.0009 ± 0.0002. A trade-off: per decision 0.3 nothing goes live. On the Parlays legs, A is worse than the current nudge on all 8, so the nudge stays as tested on Nov 13. Results: `claude/e8-books-price-props-results-2026-12-05.md`.

## A "smaller role when he plays" factor for Questionable/GTD players (Dec 5, 2026, fix E9): not kept, nothing went to the holdout

Pre-set test (Project doc `claude/plan-cfb-qgtd-volume-shade-2026-12-05.md`; `experiments/cfb_qgtd_volume_test.py`, aggregate
scores in `experiments/out/cfb_qgtd_volume_test.json`; results `claude/cfb-qgtd-volume-results-2026-12-05.md`). Lead: the Dec 3
review found official-report Questionable/GTD players did 0.45 ± 0.09 of their shaded volume (weeks 10-13). Separated first,
with PFF snaps (weeks 11-13, 35 listed RB/WR/TE): 21 played (1 without a stat), 14 had no offensive snap, so the played rate
(60%) is close to the 0.65 the shading uses; the shortfall is the role when he plays (0.77 of usual snaps) on top of the
projections' general high level (undesignated players 0.75-0.83 of projection those weeks). Versions: the listed player's
projection given he plays × m (A) or half the step (B), m = listed-played actual/projection over undesignated players',
walk-forward from weeks 1..w−1 (m by week 9: receiving 0.94, rushing 0.78), the extra volume to undesignated teammates. Two
pieces: the shown (expected) projection, 8 measures; the projection given he plays (props), 5 measures. Tuning weeks 1-9.

Both versions fail tuning on both pieces, so the lead weeks were not read. Expected projection: receptions, receiving yards and
carries worse on all player-games on those team-games (A z +0.95 / +0.82 / +0.65; giving teammates more volume hurts, since
they already run high). Given he plays: receiving yards, carries and rushing yards better but within noise (A z −0.50 / −0.25 /
−0.66; 67 receiving, 25 rushing rows), receptions worse (A +0.021 ± 0.232, B +0.001 ± 0.117). The given-played gap is real in
direction (listed players 0.77 receiving, 0.66 rushing of their projection over weeks 1-13, against 0.92-0.94 for everyone else)
but too small a sample to show at the measures. The 0.66 / 0.64 chances stay; their refit is the January recheck's. Nothing
changed on the boards. Run twice, identical output.

## Handing on a known-absent player's share (Dec 5, 2026, fix C9 section 5): not kept; two trade-offs

Pre-set test (Project doc `claude/plan-cfb-out-player-share-2026-12-05.md`; `experiments/cfb_out_share_test.py`,
scores `experiments/out/cfb_out_share_test.json`; results `claude/cfb-out-player-share-results-2026-12-05.md`).
Stand-in for "listed Out": expected (stat last game) but didn't appear. Current (L) = the live practice: the fit never
sees a hand-off, the projection hands the share on in full. A: hand on in full with the fit seeing it; B: half; C: none.
C was clearly worse on tuning (handing on nothing loses); A was chosen in both pieces.
- Carries piece (car_share): A 8 of 13. Better on every RMSE except bet-time rushing yards on the holdout (−0.68 ± 0.76,
  under 1 SE); worse at the DK/FD rushing main lines on all four (2024/2025, game-day and bet-time; up to +0.00137 ± 0.00101).
- Catches piece (rec_share): A 11 of 13. Misses: receiving main lines at game-day 2024 (+0.00054 ± 0.00051) and 2025
  (+0.00034 ± 0.00048); floor rungs 2025 −0.0055 ± 0.0007.
Reported: 2026 weeks 8-13 with the frozen board's real designations (82 listed players in the counted set): teammates
not projected high under L (rushing +1.3 ± 2.4, receiving −1.9 ± 1.5). Nothing on the boards changed.

## College passing-TD correction, refit versions (plan T1, Dec 15, 2026): tuning done, holdout waits for the bowls

**Tuning stage only. B and C both pass tuning; the rule's pick was B, but Ryan moved the holdout to C (below). Nothing on the boards changed.** Plan: Project doc `claude/plan-t1-cfb-pass-td-correction-refit-2026-12-15.md`; results `claude/t1-cfb-pass-td-refit-results-2026-12-15.md`; script `experiments/cfb_pass_td_refit_t1.py`.
After fix H2 the board uses the college `pass_td` map alone (A). On 2025 DK/FD closing lines (629 lines, 379 games), candidate minus A:
B (isotonic on 2023-24, unbounded, identity outside its range) Brier −0.0035 ± 0.0015, log loss −0.0078 ± 0.0032;
C (logit shift, c = −0.037 ± 0.060) Brier −0.00036 ± 0.00036, log loss −0.0009 ± 0.0008. Books' Brier 0.24214 vs A 0.24195.
**B's fitted map has a top step at 1.0 for raw chances 0.773-0.820 and returns to the raw chance above 0.820**: it would show 100% for
16 of the 79 college QB passing-TD curves on Dec 15 and is not monotone at its upper edge. That is the H2 problem again; the
2025 lines never reached that band. 2023 lines matched at 55% (DK's 2023 names carry team codes), 2024 90%, 2025 93%.
**Ryan's call (Dec 15, 2026): the holdout version is C, not B.** Chosen after the tuning results were seen, so C can come back
at most as a trade-off, never a clean keep; B is not taken further. The holdout is read on Jan 10, 2027 on games kicking off Dec 1, 2026 - Jan 9, 2027 (100+ lines; moved from "after the CFP final" on Dec 15 at Ryan's request, before any holdout line was scored).

## Push rate by spread: key-number multipliers by spread band, or a push factor (Dec 28, 2026): not kept (full entry in FEATURES.md)

College tuning 2019-2026, leave-one-season-out (2,684 games at a whole-number spread, 5,778 in all): spread-band
multipliers (A) were better on 2 of 4 measures and a per-spread push factor (B) on 1 of 4, every difference
about 1 standard error or less. Neither passed tuning, so the holdout (2015-2018) was not read. Plan: Project
doc `claude/plan-push-rate-by-spread-test-2026-12-28.md`; `python experiments/push_by_spread_test.py --cfb`;
scores in `experiments/out/push_by_spread_test_cfb.json`. Nothing on the college board changed.

## College availability reports and line moves (Dec 29, 2026): too small to judge, and nothing to be early on (`experiments/cfb_availability_report_line_moves.py`)

A read-only check, not a model test: it could keep nothing. Pre-set rule: CFB/NFL Model project doc
`claude/plan-cfb-availability-report-line-moves-check-2026-12-29.md`; results
`claude/cfb-availability-report-line-moves-check-results-2026-12-29.md`. Nothing on the boards changed. No Odds API
credits. The question: after a conference availability report lists a starter as newly Out, do DraftKings and FanDuel
spreads keep moving toward that news? Reports from Nov 4 to Dec 28, 2026 (`data/cfb/availability/2026/conf_log.csv`),
bowls left out; lines from the market log. A starter is a player with at least half his team's top snap total on his side
of the ball (PFF snaps, private; counts only here).

| Signed move, points against the team with the newly-Out starter | Mean ± SE | Reports |
|---|---|---|
| 1 First snapshot after the report (within 3 hours) to the close (judged) | +0.08 ± 0.13 | 37 |
| 2 Last snapshot before the report to the first after | −0.06 ± 0.11 | 37 |
| 3 Before the report to the close, every report with both | −0.11 ± 0.12 | 90 |
| Same as row 1, reports with no newly-Out starter (ordinary drift) | −0.00 ± 0.01 | 225 |

Verdict by the rule: too small to judge (37 reports with a snapshot inside 3 hours; 40 needed). The wider read says the
same thing more plainly: across all 90 reports the spread did not move toward the news at all by the close, at
DraftKings/FanDuel or at Pinnacle (−0.06 ± 0.12 on 96). A starter by snaps is mostly a lineman or a defender, and the
line does not react to one. The four newly-Out starting quarterbacks did move it (+0.9 ± 0.6 points before to close), but
four is not a sample. Limits: 53 of 90 reports had no snapshot within 3 hours (midweek evening reports); 75% of listed
players matched a snap history; eight weeks of one season.

## Blind replay of the college Picks record tracks, 2021-25 (Dec 30, 2026): evidence only, nothing changed

Backtest, not live picks; method and table in FEATURES.md, "Blind replay of the Picks record tracks". At DraftKings' and FanDuel's real
Monday prices, with weekly cut data and locked picks: spreads 2+ off the opener from week 5, 1,289 picks, +2.2% ± 2.6%, closing line value
−2.4% ± 0.2%; totals 3+ off the opener, 1,014 picks, +7.2% ± 3.0%, closing line value −1.4% ± 0.4%. Neither is supported by the reading fixed
before the run (closing line value first). The totals made money in all five seasons and won more than Pinnacle's close expected (564 against
519), but these seasons shaped the model. Bowls are left out.
