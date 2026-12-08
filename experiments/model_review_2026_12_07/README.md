# Full model review re-run, Dec 7, 2026: the scripts

These are the scripts behind the Dec 7, 2026 re-run of the full model review (Model Fix Tracker item F1), which re-graded the same 16 parts as the Dec 3 review and compared every grade. Project doc: `claude/full-model-review-2026-12-07.md`; PDF "Model Review Dec 7 2026.pdf".

This folder holds only what is **new or changed** since `../model_review_2026_12_03/`. A Dec 3 script that ran unchanged on Dec 7 stays there and is not copied here (listed below). Run both folders against the same clones.

Four reviewers each wrote one folder:

| Folder | Parts graded |
|---|---|
| `A-football-games/` | 1 NFL game model, 2 CFB game model, 5 rungs and floors, 6 Parlays, 7 Recommended, 8 strategies |
| `B-football-players/` | 3 NFL player props, 4 CFB player props, 14 and 16 (football halves): feeds and records |
| `C-basketball/` | 9-13 NBA, college basketball and Prop Ladder; 14 and 16 (basketball halves) |
| `D-process/` | 15 the testing process: test inventory, live rows by basis, shadow drift, null pass rates |

`build_pdf.py` rebuilds the PDF. Its text and numbers are written in by hand from the reviewers' findings. Figures from the private My Bets page (boosted bets) have been removed from this public copy, and the script that read them is not included.

## Rules

- **Read-only.** No script writes into any repo. Scratch output goes to `$REVIEW_WORK`.
- **No paid API calls.** Everything reads data committed to the repos. `C-basketball/` also downloads hoopR's free public box scores and schedules from raw.githubusercontent.com.
- **No PFF values** are read or written by any script (PFF appears only as test names in the D-process inventory).
- Review scripts, not tests of model changes: they don't fall under the keep rule.

## Running them

1. Clone the repos side by side into one folder: fb-value-board, nfl, cfb, rhyman7.github.io, bb-value-board, nba, cbb, prop-ladder. Shallow is fine, except `B-football-players/feeds_check_v2.py`, `nfl_props_lag_v2.py` and `C-basketball/p14_*.py`, which need git history (`git fetch --depth=1000 origin main`). `D-process/shadow_drift*.py` and `C-basketball/p10b_shadow.py` read the `shadow-log` branch.
2. Set the paths (defaults shown):
   ```
   export REVIEW_REPOS=~/rhyman7       # the folder holding the clones
   export REVIEW_WORK=~/review/work    # scratch output
   ```
3. `python3 <folder>/<script>.py`. Each prints its numbers; its docstring says what it reads, its window and how its standard errors are computed. Python 3 with pandas and numpy; `build_pdf.py` needs reportlab.

## What changed from Dec 3

**Bugs fixed in Dec 3 scripts** (fixed copies here, same names): `A/games_eval.py` and `A/ledger_eval.py` crashed on an `fWORK` typo. The others were superseded by `_v2` versions: `opener_moves.py` mixed backfill rows with live ones (`opener_moves_v2.py` splits them); `recommended_eval.py` hard-coded Dec 4 as "now"; `B/records_check.py` used the old "no offensive snap" void rule (29 false mismatches; `records_check_v2.py` uses the live B1 rule); `B/nfl_props_live.py` used the shaded `fair` as the market (`nfl_props_v2.py` uses raw DK/FD power no-vig); one hoopR folder path in the C scripts moved.

**New scripts**
- A: `game_slices.py` (board vs market by anchor and since a date), `weight_since.py` (Friday weight vs 0 / 0.29 after Nov 19 and Dec 3), `ledger_v2.py` (CLV/ROI clustered by game), `rungs_v2.py`, `floors_v2.py`, `parlays_v2.py` (incl. same-game pairs), `agreed_unders_v2.py`, `recommended_v2.py`, `opener_moves_v2.py`.
- B: `nfl_props_v2.py`, `nfl_proj_v2.py`, `nfl_props_lag_v2.py`, `nfl_props_regrade_v2.py`, `close_coverage_v2.py`, `cfb_props_v2.py`, plus `_v2` copies of `cfb_players`, `feeds_check` (adds a since filter) and `records_check`.
- C: `_v2` date-slice versions of p09-p14, `p10b_shadow.py` (matchup/threes switches on the shadow log), `p11c_defence.py`, `p16b_resettle.py` (stat-correction re-settlement), `p16c_ncaab_and_barnes.py` (finds the Prop Ladder cross-team last-name grading on Dec 2).
- D: `test_inventory_v2.py` (180 rows through Dec 5; `inventory_table.md` is its table), `live_rows_by_basis.py`, `null_pass_multiversion.py`, `shadow_drift.py`, `shadow_drift_late.py`, `stack_all_off_nfl.py`.

**Run unchanged from `../model_review_2026_12_03/`:** A `agreed_unders, corr_check, floors_check, games_close, opener_moves, parlays_eval, recommended_eval, rung_cal_check, stack_check, teaser_check, weight_2026`; C `p09_p12_game_models, p13_prop_ladder, p13b_pinnacle_clv`; D `cfb_blend_vs_market_2026, complexity.sh, doc_refs, nfl_friday_weight_replay, test_inventory, test_sections, whats_live_values`.

## Known limits

- Only about four days of results after the Dec 3-5 fixes: NFL week 13 Sunday, no graded college games (week 14 ungraded on Dec 7), about four NBA nights. "Since Dec 3" for NFL game models means week 13 and later.
- GitHub Actions run history wasn't readable, so feed reliability was judged from commits and outputs.
- Historical NFL lines aren't on disk, as on Dec 3.
