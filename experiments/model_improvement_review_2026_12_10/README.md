# Improvement review, Dec 10, 2026: the scripts

Scripts behind the Dec 10, 2026 improvement review (Project prompt `claude/prompt-model-improvement-review.md`; results in Project doc `claude/model-improvement-review-2026-12-10.md` and the PDF "Model Improvement Review Dec 10 2026.pdf"). Unlike the Dec 3 and Dec 7 reviews, this one looked for what to change, not grades.

| Folder | Reviewer angle |
|---|---|
| `A/` | Where an edge can exist: price tier by time, book gaps (Kalshi vs DK/FD), price-band markups |
| `B/` | Subtraction: shadow-log outcomes, Friday-weight fallback (`b5`), `all_off` vs fitted rows (`b8`), additivity (`b7`), shade-made Parlays legs (`b3`) |
| `C/` | Inputs and timing: college Game Day report lag (`c6`, `c6b`), CLV by flag lead (`c3`), Prop Ladder timing (`c5`) |
| `D/` | Plumbing and bugs: grading spot checks against nflverse/hoopR, wrong-week voids (`fb_week_label_voids`), NBA pick records |
| `E1/` | Published-research checks on our lines (CFB underdog team totals, rivalries) |
| `E2/` | Practitioner checks: boost and promo bands, Shin vs power de-vig, Kalshi vs books |
| `F/` | Bet selection: edge calibration (`f1`), line shopping, boosts, Prop Ladder edge bands, NBA picks at Ryan's price |

## Rules
- Read-only: no script writes into any repo. Scratch output goes to `$REVIEW_WORK`.
- No Odds API calls. Some scripts download free public files (nflverse, hoopR, cfbfastR) from raw.githubusercontent.com.
- No PFF values and no My Bets figures are read or written.
- Review scripts, not tests of model changes: they don't fall under the keep rule.

## Running them
Clone the repos side by side (fb-value-board, bb-value-board, prop-ladder, nfl, cfb, rhyman7.github.io), then:
```
export REVIEW_REPOS=/path/to/clones   # several scripts still default to /home/claude
export REVIEW_WORK=/path/to/scratch
python3 -I <folder>/<script>.py
```
Some scripts have paths written in for the review workspace (`/home/claude/...`); edit the constant at the top if your clones live elsewhere. `B/` scripts read the `shadow-log` branch cloned to `$REVIEW_WORK/B/shadow/fb-value-board`. Each script's docstring says what it reads and how its standard errors are computed (clustered by game unless stated).

## Numbers reproduced by the lead (Dec 10)
- `B/b5_friday_fallback.py`: 2026 n=112, w0.29 − w0.156 = +0.077 ± 0.028; since Nov 19 n=43, +0.125 ± 0.048.
- `B/b8_alloff_contains_fitted.py`: all_off equals the fitted flip on 94-100% of the numbers only it moves.
- `C/c6b_gameday_posting.py`: share of Game Day reports seen after kickoff since Nov 14: 0.06 (n 251).
- `A/a6_book_gap.py`: Kalshi minus DK+FD CLV −2.58 ± 1.02 (409 rows, 100 Kalshi).
- `F/f1_ledger_edge_calibration.py --current`: slope of curve CLV on claimed EV +0.280 ± 0.160 (n=409).
- Prop Ladder `plays_log.json` void rates: CFB 0.137 (332 of 2,418), NFL 0.020, NBA 0.042, NCAAB 0.024.
