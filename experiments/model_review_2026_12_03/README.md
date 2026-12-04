# Full model review, Dec 3, 2026: the scripts

These are the scripts behind the Dec 3, 2026 full model review, which graded 16 parts of the football and basketball system (Project doc `claude/full-model-review-2026-12-03.md`; the PDF "Model Review Dec 3 2026.pdf"). They are kept here so the review can be rerun later (Model Fix Tracker item F1) and the grades compared.

Four reviewers each wrote one folder:

| Folder | Parts graded |
|---|---|
| `A-football-games/` | 1 NFL game model, 2 CFB game model, 5 rungs and floors, 6 Parlays, 7 Recommended, 8 strategies |
| `B-football-players/` | 3 NFL player props, 4 CFB player props, 14 and 16 (football halves): feeds and records |
| `C-basketball/` | 9-13 NBA, college basketball and Prop Ladder; 14 and 16 (basketball halves) |
| `D-process/` | 15 the testing process, complexity, and docs against what is live |

`build_pdf.py` rebuilds the PDF report. Its text and numbers are written into the script by hand from the reviewers' findings, so a rerun needs new text, not just a new build.

## Rules

- **Read-only.** No script writes into any repo. Scratch output goes to `$REVIEW_WORK`.
- **No paid API calls.** Everything reads data already committed to the repos. `C-basketball/` also downloads hoopR's free public box scores and schedules from raw.githubusercontent.com into `$REVIEW_WORK/C-basketball/hoopr/`.
- **No PFF values** are written by any script.
- These are review scripts, not tests of model changes. They don't fall under the keep rule.

## Running them

1. Clone the repos side by side into one folder (shallow is fine; `B-football-players/feeds_check.py` and `C-basketball/p14_feed_history.py` need git history, as their docstrings say):
   fb-value-board, nfl, cfb, rhyman7.github.io, bb-value-board, nba, cbb, prop-ladder.
2. Set the paths (the defaults are shown):
   ```
   export REVIEW_REPOS=~/rhyman7       # the folder holding the clones
   export REVIEW_WORK=~/review/work    # scratch output
   export REVIEW_PFF=~/pff-data        # private PFF clone (no script currently reads it)
   ```
3. Run any script with `python3 <folder>/<script>.py` (or `bash D-process/complexity.sh`). Each prints its numbers. The docstring at the top of each script says what it reads, which window it covers and how its standard errors are computed.

Python 3 with pandas and numpy is enough for almost all of them. `build_pdf.py` needs reportlab.

## What each script computes

**A-football-games**
- `games_eval.py`: board vs market vs raw model on every archived 2026 game (live builds only).
- `games_close.py`: the same, on games where the closing line equals the archived line.
- `ledger_eval.py`: live ledger CLV, ROI and calibration by tier and book.
- `weight_2026.py`: the blend weight the model earned in 2026, and the Friday-weight recheck.
- `stack_check.py`: whether the college stacked margin (STACK_MARGIN) reaches the board.
- `opener_moves.py`: whether lines moved toward the model from the first board view to the last.
- `rung_cal_check.py`: RUNG_CAL on 2026's live NFL alternate rungs.
- `floors_check.py`: the floors strategy as a bet on 2026 NFL rungs.
- `parlays_eval.py`: the Parlays page record.
- `corr_check.py`: same-game side/total correlations on 2026 games.
- `recommended_eval.py`: each Recommended track on its own.
- `agreed_unders.py`: model-agreed unders on every 2026 NFL main-line prop.
- `teaser_check.py`: Wong underdog teaser legs (live log and archive).

**B-football-players**
- `nfl_props_live.py`: NFL model vs books' no-vig on real DK/FD lines, plus would-be flags and rungs.
- `nfl_proj_archive.py`: frozen-board projections vs actuals; Typical and floor hit rates.
- `nfl_wk13_lag.py`: Wednesday prop prices vs the current board.
- `nfl_questionable.py`: props on Questionable players.
- `td_tracker_check.py`: the Likeliest TD scorers tracker.
- `cfb_players.py`: college props vs books, the capped nudge, projection bias and Questionable/GTD shading.
- `feeds_check.py`: build and snapshot gaps, prop-snapshot coverage and QB checks.
- `records_check.py`: re-settles every football record and re-grades the NFL props.

**C-basketball**
- `p09_p12_game_models.py`: NBA and college game models vs the line.
- `p10_prop_picks.py`: NBA prop picks and projections vs prop lines.
- `p11_matchup_page.py`: matchup-page shot zones vs box scores.
- `p11b_grades_live.py`: whether live matchup grades predict results.
- `p12b_cbb_players.py`: college player projections.
- `p13_prop_ladder.py`: Prop Ladder calibration and ROI (clustered standard errors).
- `p13b_pinnacle_clv.py`: Prop Ladder CLV against Pinnacle's close.
- `p14_coverage.py`: which games reached the board with lines and picks.
- `p14_feed_history.py`: feed history from git.
- `p16_records.py`: settlement spot-checks.

**D-process**
- `test_inventory.py`: the 153-row test inventory (`--md` prints the table).
- `test_sections.py`: dated doc sections and their verdicts.
- `whats_live_values.py`: the current value of every listed provisional setting.
- `nfl_friday_weight_replay.py`: switch-off replay of the NFL Friday weight.
- `cfb_blend_vs_market_2026.py`: the college board vs the line in 2026.
- `null_pass_rates.py`: how often a change with no real effect passes the keep rule (Monte Carlo).
- `doc_refs.py`: file references in the docs checked against disk.
- `complexity.sh`: lines of code, settings, workflows and tests.

## Known limits

- Historical NFL lines aren't on disk, so the 2014-2025 backtests, the 79.3% teaser history and the 54.7% opener history could not be recomputed.
- Basketball results run through Dec 1, 2026 (the hoopR data at the time).
- Several scripts take their window from the data on disk, so a rerun covers more weeks and its numbers will differ. That is the point of a rerun: compare grades, not exact figures.
