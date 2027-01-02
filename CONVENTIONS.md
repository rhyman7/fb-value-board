# Conventions: Weekly Value Boards

Read this before changing anything in this repo, and update it in the same pull request
whenever a convention changes. README.md describes the model and every section of the
boards in detail; this file is the rules.

- Live site: GitHub Pages, branch `main`, **repository root**, less the data folders `_config.yml` leaves
  off ("Site and pages")
  - Landing page: https://rhyman7.github.io/fb-value-board/ (`index.html`)
  - NFL board: https://rhyman7.github.io/fb-value-board/docs/ (`docs/index.html`)
  - College board: https://rhyman7.github.io/fb-value-board/docs/cfb/ (`docs/cfb/index.html`)
- The matchup dashboards (rhyman7/nfl, rhyman7/cfb) and +EDGE
  (rhyman7.github.io) are separate sites with their own CONVENTIONS.md.
- **What the dashboards read from here** (`docs/feed/`, written by every board build): the
  matchup feed `<league>.json` (`nflmodel/dashfeed.py`; it carries only the week the board is on,
  `meta.week`, even when the board also lists next week's players, Nov 25, 2026; when the week changes, the last feed of the
  week just left is kept as `<league>_prev.json`, which the dashboards' reports read for that week's
  late games, Nov 14, 2026; each player's `R` holds his yardage ladders from the live prop logs,
  per book the main line and the next three alternate overs below it, which the reports show and
  track for Best Overall Matchups; each flagged side's `stake`, `sheet.taken_stake` as a share of bankroll, and `held`,
  a release rule holding it, since Jan 2, 2027, Outstanding tracker L21, so a $0 side is never shown as a bet) and the Likeliest TD Scorers tracker
  `td_tracker_<league>.json` (`nflmodel/tdtracker.py` for the NFL, also run by the props run;
  `cfbmodel/tdtracker.py` for college, from Nov 4, 2026). The two trackers write the same shape,
  which each report's `build_report.py` turns into its Touchdown tracker page: keep them in step,
  and keep each one's eligibility rules the same as its report's `td_rows`. The college tracker
  reads the board's archived weeks (chances frozen at kickoff, box scores in `actuals`; weeks the
  walk-forward backfill wrote are marked "rebuilt") and the live college props for prices.
- **The Today page's feed (review item N3, Dec 22, 2026; Ryan approved the mockup).** Every board build
  also writes `docs/feed/today_<league>.json` (`nflmodel/todayfeed.py`), which
  https://rhyman7.github.io/today/ draws. The page must agree with the Best bets card, so what is a bet is
  worked out only here, with `bestbets.on_card`, `ledger._taken`, `sheet.taken_stake` and `bet_to`: never in
  the page. `hold` marks a tracked side (no stake) with the rule that holds it: price (H-D3), opener (I1) or
  deriv (#674). Only DraftKings, FanDuel and Kalshi quotes are in it (H-D1), and model leans are not. A game
  that has kicked off keeps, for 24 hours, the card as it stood at kickoff (`bestbets.final`) and the tracked
  sides from the last file before kickoff. A new release rule needs its `<name>_hold` flag added to
  `todayfeed._hold`. Its keys are an interface: change them with the page. Display only.
  **All three books on a card bet (second review F25, Dec 30, 2026; Ryan approved the mockup).** A bet on the
  card that hasn't kicked off carries `books`: DraftKings, FanDuel and Kalshi (`ledger.my_books`), in that order,
  each with its own `line` and `odds` (`odds` null when it has no price on file). DraftKings and FanDuel add `to`,
  the `bet_to` price; Kalshi adds `cents`, `odds_net`, `post_at` and `take_at`. `ok` says the price on file still
  qualifies (Kalshi: for an order that fills at once; `rest_ok` for a resting one). It only compares the price with those existing limits, and
  is worked out in `todayfeed._books` so the page never judges a price. The bet's `book` and `stake` don't read it.

## How changes get made

- **Pull requests, merged by Ryan (Dec 18, 2026).** Don't push hand edits straight to `main`:
  `main` is the live site. Open a pull request (one topic per PR), run the checks in "Checks
  before   merging", and leave it for Ryan to merge: his merge is the approval. Tell him in a
  line or two what it changes, with the PR link, and say so if a check fails. The one exception
  is a scheduled task, which merges its own data-file pull requests under its task file once the
  checks pass. Until Dec 18, 2026 this bullet said "merge it yourself"; in practice Ryan merged,
  and bb-value-board's rule already said so.
- **Branches.** The repo deletes a pull request's branch when it merges (Settings, Nov 3,
  2026). For leftovers, run the **Delete merged branches** Action (`delete-merged-branches.yml`)
  by hand: dry run first (the default), then untick it. It only deletes branches with nothing
  that isn't on `main`, never one with an open pull request.
- **After merging**, confirm the Pages deploy for the merge commit succeeded and load the live
  board(s) you changed. If something broke, revert right away (a revert PR, merged the same
  way) and tell Ryan.
- **Both boards.** Design and feature changes go to both the NFL and the college board
  unless Ryan says otherwise. Don't call a change finished until both are done.
- **Ask first** if anything is unclear or a change could break the live site.
- **What commits straight to `main`** (automated, not hand edits): the **Update board** and
  **Update college board** Actions (`.github/workflows/update.yml`, `update-cfb.yml`), which
  rebuild `docs/` and the committed files under `data/` (for the NFL board including the
  shadow test log, `data/shadow/`). They share the `board-commits`
  concurrency group so they never push at once. Everything else goes through a PR.
  **Every workflow in `board-commits` checks out `ref: main`** (Nov 30, 2026; cfb-props, qb-check
  and nfelo-log already did). A run that waits in the queue would otherwise build from the commit
  it was queued on; when the run ahead of it pushed new ledger or log rows meanwhile, its
  `git pull --rebase` conflicted and the push failed (4 of 40 college updates, Nov 28-30). New
  workflows in the group do the same, and every job that pushes has a `timeout-minutes` (a hung
  job would hold the whole queue for GitHub's 6-hour default).
  **Exception: the College availability Action** (`cfb-availability.yml`) has its own group,
  `cfb-availability` (Nov 11, 2026). In `board-commits` a newer board run waiting its turn
  replaced it, so a Game Day report could miss kickoff. It commits only its own files and
  rebases and retries its push. Besides its GitHub schedule, the **Watchdog** Action (below, under
  the Market lines Action) starts it in the Game Day report hours (Tue-Fri 3:20-8 pm ET, Saturday
  9:20 am-10 pm ET) unless it ran in the last 40 minutes, because GitHub dropped most scheduled
  runs on Nov 10-11. Until Nov 25, 2026 two Claude scheduled tasks did this.
  **Log teaser price** (`teaser-price.yml`, Dec 30, 2026) is outside the group too, for the same reason
  (see "Wong teaser record").
- **Push retries (Nov 24, 2026).** Every Action that commits to `main` pushes in a loop: pull
  `--rebase` and push, up to 4 tries 15 s apart, then fail the run (a QB starter check push
  failed on a passing GitHub "Internal Server Error"). College availability keeps its own
  5-try loop. A new Action that pushes copies the same loop, with the records check in it when it commits a
  record (next section).

- **Component rules are in their own sections below (review item I10, Dec 19, 2026).** This section
  holds only how changes are made. The rules for each part of the boards (data files, logs, stakes, the
  ledger, players and injuries, and so on) were moved, word for word, into the topic sections that
  follow, from "Site and pages" to "The ledger and the Best Bets record". As before, read every
  section about what you are changing.
- **Page not found (`404.html`, second review F48, Dec 30, 2026; Ryan's OK).** A copy of the home repo's `404.html` (rhyman7/rhyman7.github.io), word for word. GitHub Pages serves a project site's own copy for a wrong address under this site, and GitHub's plain page without one. Every path in it starts at the site root. Change the home repo's file first, then copy it to nfl, cfb, nba, cbb, fb-value-board, bb-value-board and prop-ladder (`docs/404.html` there). The smoke test loads it.

## The records check (review item N9, Dec 23, 2026)

`scripts/records_check.py` compares the commit an Action is about to push with `main` and stops the push
when a record was rewritten or a grade is wrong. **Update board**, **Update college board**, **Player props**
and **Market lines** run it between the rebase and the push; the **Records check** Action runs it on pull
requests that touch `data/` or the weekly archives. It needs only git and the standard library, and takes
about 5 seconds.

- **Rewrites.** A row on `main` in a file listed in `scripts/records_rules.py` `RECORDS` must still be there
  with the same values. Adding rows or a column is fine. The shadow test files are held to this from each
  game's kickoff, and so are the weekly archives' forecasts; an archived grade is final once given, and a game's
  box score once it is whole. A college game's price file is final a day after kickoff (F34). College
  games marked `backfilled` (weeks 1-7 and one week 14 game, the replay) are rebuilt by each full backtest, so
  only their grades are held. **A postponed game (Jan 2, 2027):** when a build saves a later kickoff that hasn't
  passed, the game's forecast is open again until then (`_put_back`), unless it is graded. Before this, the Rose
  Bowl's move from Jan 1 to Jan 2 read as a deleted record and stopped every college build that morning.
- **Consistency** (`CHECKS`): no duplicate ids, every result has a pick, units match the price after the fee,
  and W/L/P matches the score saved with it. Covers the ledgers, both Best Bets readings, Recommended, Parlays,
  teaser sides, teaser prices (a published teaser, DraftKings or FanDuel, a price in range) and the prop log. First-half bets are checked for units only (no half-time score is saved).
  **College prop grades are not stored (F34, Jan 2, 2027):** the page works them out from the college prop log, the
  game's box score and its price file, and all three are held against rewrites, so a stored copy would add nothing.
- **Flags (`FLAGS`; Outstanding tracker F34, Jan 2, 2027).** A record that is right but incomplete: a graded bet with
  no closing price (43 derivative rows once sat that way unseen). Covers the ledgers, Best Bets and Recommended, and
  any NFL game with over 25% of its graded props missing a close (normal is under 6%; a missed snapshot is all of
  them). Team totals, first halves and teasers have no close by design and are left out. **A flag never stops a
  push:** it is a warning in the run that adds it and one phone alert from the Watchdog (`watchdog.no_close_alerts`),
  3 hours after the grading.
- **What stops a push:** a rewrite, or a consistency problem that commit adds. A problem already on `main`
  is only a warning in the run, so an old bad row can't freeze a board. A stopped run ends red, the page keeps
  its last build, and the Watchdog pushes to the phone after two failures in a row.
- **An approved correction** (Ryan's dated decision, with a before-and-after) adds its done-marker in the same
  commit: `data/corrections/<name>.json` with `files` (the exact paths it rewrites), `decision` and `date`. It
  covers only those files, only in that commit. Markers from before Dec 23, 2026 stay where they are.
- **A new append-only log or results file** gets a line in `RECORDS`, and in `CHECKS` if it is graded, in the
  same pull request.
- `records_check.py` is the same file in rhyman7/bb-value-board, prop-ladder, nfl and cfb (the last three from F34):
  change all five. `records_rules.py` is each repo's own.
- Checked before it went in: replayed over every commit since the records began, it stops the approved
  corrections (none had a marker of this kind) and no routine build.

## Site and pages (moved from "How changes get made", I10, Dec 19, 2026)

- **What the website publishes (review item I25, Dec 22, 2026; `_config.yml`).** Pages builds the
  repo root with Jekyll, and `_config.yml`'s `exclude` list leaves the bulk data folders under
  `data/` (market, props, cfb, cache and so on) off the website. The site had grown to 1.43 GB
  against GitHub's 1 GB guide; it is about 0.17 GB with the list. The files stay in the repo, where
  scripts, Actions, tests and scheduled tasks read them from a checkout. Published: `index.html`,
  `docs/`, `review/`, `data/recommended/` (the Picks record page links its CSVs), the loose files in
  `data/`, the notes, the code and `experiments/`.
  - A page must not link to or fetch a file in an excluded folder: it would be a 404 on the live
    site while working on a local server. Have the build write what the page needs under `docs/`.
  - A new folder of bulk data under `data/` goes on the list. Never put `data/recommended/` on it.
  - `python scripts/published_site.py --check` prints the published size and fails over 800 MB or if
    a needed path is excluded. The Smoke test runs it on pull requests. It is kept out of pytest
    because the board builds run pytest, and the site's size must never stop a board.
- **One site with the dashboards (Ryan's call, Nov 20, 2026).** The value boards, Parlays and the
  Weekly Review are sections of +EDGE (rhyman7.github.io), which lists them on
  its hub page. This replaced the earlier "kept separate" rule.
- **The manual loads the site bar too (Nov 26, 2026)**, as `<script src="/site-bar.js" data-shell="2"></script>`,
  so it has the Back arrow inside the home-screen app. Its text sits in `<div class="page">` (the
  width and padding that used to be on `<body>`) so the bar spans the full screen; print is unchanged.
- **Site bar (Nov 20, 2026).** Every page here (the landing page, both boards, Parlays, the Weekly Review, Recommended) loads +EDGE's site bar as the first
  thing in `<body>`: `<script src="/site-bar.js"></script>`. The script lives in
  rhyman7/rhyman7.github.io and writes the strip that links the hub, both matchup dashboards,
  both value boards, Parlays and the Weekly Review (Basketball as a side link). Change the bar
  there, not here; a new page gets the same line. It is hidden in print, and a page opened from
  disk or a local server simply has no bar.
  The generated boards get the line from `site/template.html`.
- **Game packets.** The dashboards' **game packets** include this board's
  matchup page. Their Build PDFs Actions check out this repo, open the Matchups view
  (`docs/index.html#matchups`, `docs/cfb/index.html#matchups`), press Print all and take one
  landscape page per game, matched to the dashboard by game id (the college board's
  `game_id` is the ESPN id the CFB dashboard uses). If you change the Matchups view's print
  layout, its row links (`#matchups/<id>`) or the game ids, check the dashboards' packets
  still map every game; their Action logs print the counts.

## Build failures and downloads (moved from "How changes get made", I10, Dec 19, 2026)

- **A failed download stops a football board build (Dec 1, 2026; `nflmodel/fetchguard.py`).** Ryan's
  rule: a stale but correct board beats a fresh one built without an input. On Dec 1 a passing HTTP
  500 on the NFL player box scores let a build publish an empty Players table and game numbers
  without the role inputs (model margins up to 2.7 points off, published projections up to 0.5).
  Now, on a live build, each guarded source is tried three times a minute apart
  (`fetchguard.guarded`); if all three fail **and the source has loaded before this season** (its
  saved copy for the current season is in the cache), `BuildStop` is raised, `run.py` / `run_cfb.py`
  exit non-zero, the build step fails and nothing is committed: the last board stays live and the
  Action shows red. A source that has never loaded this season (before the first games) still
  falls back as it always did, so a new season's first builds are not stopped. Offline runs are
  unchanged. Guarded: **NFL** player box scores and availability (`pipeline.fetch_player_data`),
  injuries and snap counts, pass rush (`injuries.py`); **college** this season's game data
  (`cfbmodel/data.load_all`). **College player box scores are the exception (Ryan, Dec 2, 2026):**
  the college game numbers do not use player data, so after the three tries the build keeps the
  last build's player board (`cfbmodel/pipeline.carry_players`), sets `meta.players_as_of` to the
  time that board was built, and carries on, so the game lines keep updating. It stops only if
  there is no earlier player board to keep. `meta.players_as_of` is null on a normal build; the
  page does not show it yet (a visible note needs Ryan's go-ahead and a mockup). Not guarded: steps
  that are display-only or logged-only (floors, typical numbers, shadow tests, logs), which still
  skip with a line. Nothing retries the whole build after a stop; the next one is whatever starts
  it next (the daily schedule, a game-day Market lines run, Kickoff, the QB check, or by hand).
  In 60 NFL and 35 college builds before this (logs to Dec 1) none of these sources failed except
  in the Dec 1 incident, so a stop should be rare. A new guarded source goes through
  `fetchguard.guarded` with `worked_before` set from its own saved copy.
  **A download must not swallow its own failure inside a guarded load (fix H16, Dec 15, 2026; review
  F-20).** Three did, so the guard never saw them and the build saved a damaged file: the NFL injury
  report (`players._avail_season`: Out and Doubtful players marked active, `player_avail_<s>.csv`
  rewritten), and the college full schedule (`data._add_scheduled`: upcoming games dropped) and lines file
  (`data.reduce_games`: spreads, totals, talent, returning production and venues dropped; `games_<s>.csv`
  rewritten). Now, on a live refresh of the current season, each raises (`players.InjuriesFailed`,
  `cfbmodel.data.SourceFailed`) when it fails **or comes back empty** and its saved copy shows it has
  worked this season (the saved availability has injury reports; the saved games file exists, or has
  lines), so fetchguard retries and then stops the build before anything is written. With no such saved
  copy (a season's first builds) each falls back as before; past seasons and offline runs are unchanged.
  The Odds API client also retries a response cut off part-way (`http.client.IncompleteRead`) or not
  JSON, then raises `ApiError` like any other failure; and the Watchdog runs each check through
  `safe_check`, so one GitHub API error doesn't skip the rest; it is raised as a Watchdog alert (the job
  ends red after the sleep is recorded). `tests/test_failed_downloads_h16.py`.

## Single points of failure (review item I27, Dec 22, 2026)

What stops more than one thing when it fails, and what covers it. Checked against the workflows and
scripts on Dec 22, 2026. Basketball's own list is in rhyman7/bb-value-board CONVENTIONS.md, same heading.
Update the row in the same pull request when a piece or its backup changes.

| Piece | What stops | What covers it | How you'd know |
|---|---|---|---|
| **The Odds API key** (`ODDS_API_KEY`: one account and one credit balance for this repo, bb-value-board, prop-ladder and nfl; 16 workflows use it, 6 of them on a schedule or chain) | New prices, closes and props on every board, and Prop Ladder | No second source for book prices. The boards still build, on the last stored prices, **with no age limit**. This repo stops spending at 200 credits left (`PROPS_RESERVE`); bb-value-board and prop-ladder don't. Prop Ladder keeps its last prices and its run ends red (Dec 22, 2026) | Watchdog push when Prop Ladder's prices are over 3 hours old, and when Market lines or a props workflow fails twice in a row. Those runs go red; the board's price time and the status page's Market lines row age (amber 10 h, red 26 h) |
| **The ntfy topic** (`NTFY_TOPIC`: one topic for line moves, the kickoff card, card changes, QB conflicts and both Watchdogs) | Every phone alert, both sports | Line moves also go to the `opener-alerts` issue and the kickoff card to the `best-bets` issue; Watchdog alerts also turn the run red. QB conflicts have no second route (`data/qb_check/latest.json` keeps them); card changes have none either (the build's log keeps the text) | Nothing says so: a failed push only logs "push failed" and the run stays green |
| **The Watchdog chain** (`watchdog.yml`; each run starts the next) | The stand-in for GitHub's skipped runs: lines, props, closes, availability, Kickoff refresh, QB check, both board builds | The start of the next run is tried 6 times; Update board, Update college board and Market lines start it again if it has died (`scripts/watchdog_alive.py`, second review F17, Dec 23, 2026); its own cron every 2 hours, August to February, is the last resort. After two failed tries at a slot it leaves that slot alone | Status page and the Actions tab. Giving up on a slot is only logged, but a workflow that failed twice in a row is pushed (Dec 22, 2026). If it stops for 1.5 hours, basketball's Watchdog pushes (October to February; in August and September nothing does) |
| **Each board's build** (`update.yml`, `update-cfb.yml`) | That board | Three starters: GitHub's cron, the Watchdog (since Dec 19, 2026, I8) and the Value Boards daily check task. All three run the same workflow, so a failing test or a code error stops them all; the page keeps the last good build | Watchdog push after two failed builds in a row; status page (board build row); the daily check's message |
| **The `board-commits` queue** (shared by both builds, Market lines, props, College props and the QB check) | One long run holds up the rest, and GitHub keeps only one waiting run, so a newer one cancels it | The Watchdog starts a cancelled board build or closing-props run again; for its other checks a cancelled run is one of the two tries | Cancelled runs in the Actions tab |
| **`PFF_DATA_TOKEN`** (reads private rhyman7/pff-data; **expires Thu Nov 4, 2027**, read off GitHub by Ryan on Dec 29, 2026). The token behind it is named "fb-value-board reads pff-data" in his GitHub settings; the one there named PFF_DATA_TOKEN has never been used. Renew it before the 2027 season and change the date here | The PFF inputs to the QB, passing and receiving numbers | The build carries on without them, so **projections change without an error** | Watchdog push after the first board build without it, then once a day (second review F49, Dec 29, 2026; the build's "PFF data missing" step). The daily Shadow columns run and the availability grading read it too, and say so in their logs only |
| **`CFBD_API_KEY`** | College lines for games ESPN hasn't priced | ESPN, then the cfbfastR consensus | Build log only |
| **rhyman7/cfb's daily update** (one Claude task) | College injury tags and starting quarterbacks | The last file stays in use; official conference reports come from a separate Action | Watchdog push after 26 h in a game week (injury tags) |
| **`site-bar.js`** (rhyman7.github.io; loaded by the boards, dashboards and Prop Ladder) | The shared menu on every site | The value boards, football and basketball, show their own bar | On sight |
| **GitHub** (Actions, Pages, the repos) **and the free feeds** (nflverse, cfbfastR, ESPN) | Builds, publishing, schedules, scores and grading | None for GitHub. A failed build leaves the last published page up, and grading catches up later | Status page |

**If prices stop everywhere,** check the Odds API key and balance first (`python scripts/credit_use.py`;
the balance is the last column of `data/props/api_usage.csv`). A new key goes into the `ODDS_API_KEY`
secret in all four repos: fb-value-board, bb-value-board, prop-ladder and nfl. A new ntfy topic goes into
`NTFY_TOPIC` in fb-value-board and bb-value-board, and into the phone app.

## Build switches and side logs (moved from "How changes get made", I10, Dec 19, 2026)

- **Play-by-play values hold switch (`config.HOLD_PBP_VALUES`, normally False).** While True,
  `data.load_pbp_aggregates` and `extra.load_extra` do not re-download the current season, so its
  `team_games`, `qb_games`, `stat_games`, `team_extra` and `qb_extra` tables stay on their cached
  values while everything else refreshes; games finished in the meantime are missing from those
  tables. Used Nov 23-24, 2026, when nflverse republished its play-by-play with different EPA and
  success values for plays already on file (same play counts; pass EPA down, rush EPA up). Ryan
  lifted it after the old-vs-revised comparison (Project doc
  `claude/nflverse-epa-revision-check-2026-11-23.md`): game projections moved 0.15 points at most.
  The cached earlier seasons were not rebuilt and still differ from nflverse's current files;
  rebuilding them is a model test under the usual rule, not a refresh.
- **The "Browser for the best-bets PDF" step never fails a board build** (`continue-on-error`,
  and it falls back to installing Chromium without system packages). On Nov 11, 2026 Ubuntu's
  mirrors were unreachable from the runners and every Update board / Update college board run
  failed there for hours. `scripts/build_pdf.py` skips the PDF without a browser.
- **Shadow test (NFL): `data/shadow/`.** The **Update board** Action also writes
  `defense_games.csv` and `defense_players.csv` (`nflmodel/shadow.py`): the game model and two
  player projections refitted with the defensive-player inputs, logged and never shown on the
  board. A game's rows are rewritten until kickoff and never after; don't edit or delete rows
  by hand. The inputs and the rule are fixed until the test is judged (after the 2027 season,
  FEATURES.md "Shadow test"): don't change `shadow.MARGIN`, `TOTAL` or `PLAYER`, and score it
  with `experiments/shadow_score.py`. A shadow failure never stops the board build. A second
  spread version, pass catchers out (`shadow.MARGIN_PC`, from Oct 29, 2026), is logged the same
  way to `passcatchers_games.csv` under the same rule: don't change `MARGIN_PC` either.

## The Recommended list and pick records (moved from "How changes get made", I10, Dec 19, 2026)

- **The Recommended list (both leagues): `data/recommended/`, `docs/recommended/`** (`nflmodel/recommended.py`,
  Nov 20, 2026, Ryan's call; the rules as approved are in the Project doc
  `claude/plan-recommended-list-2026-11-20.md`). The public record of picks the site stands behind:
  six *tracks*, each one kind of pick under one rule fixed for the season (college spreads at the
  opener from week 5, college totals at the opener, NFL spreads at the opener, NFL price with the
  model agreeing, Wong underdog teasers, NFL prop unders the model agrees with). **Every track
  starts on trial.** One was stopped on its first day: NFL prop unders (`STATUS` "held", Nov 20, 2026).
  A held track publishes no new picks; the picks it had already published stay in the files, are
  graded and count in the totals, and it shows on the page as "Stopped". It starts again only on
  Ryan's word. `recommended.STATUS` is changed by hand at a season review only, never mid-season and never by code.
  **Judged on closing line value first (fix B8, Dec 4, 2026, Ryan's call):** after 100+ graded
  picks across a full season, Recommended needs CLV against the sharp book's raw no-vig close
  (`close_novig`) above zero by 1 standard error and return at the published price not below zero
  by more than 1 (teasers: legs clearing 73.9% too); Proven needs CLV above zero by 2 and return
  above zero; Paused is CLV below zero by 1 or return below zero by 2. A track with no CLV recorded
  stays on trial. Why: CLV shows a 2% edge in about 60-100 picks, return needs about 1,400 for 5%.
  **Don't change a rule constant, a track or `STATUS` without Ryan**; a rule change waits for the
  next season and starts a new track key so the old record stays.
  Every Update board and Update college board run (`recommended.update_games`) and every Player
  props run (`recommended.update_props`) publishes each pick the first time its rule is met before
  kickoff, at the best of DraftKings, FanDuel and Kalshi (`ledger.MY_BOOKS`; Kalshi from Nov 26, 2026, at its price after the fee, a dated change to the pre-set rule made at Ryan's request; teasers and props stay DraftKings and FanDuel, `ledger.SPORTSBOOKS`), to
  `data/recommended/<league>_picks.csv`, grades finished games into `<league>_results.csv`
  (`ledger.grade_frame` for game lines; teasers at -120; props from the Props section's results)
  and rewrites `docs/recommended/<league>.js`. Both CSVs are **append-only, written by the Actions
  only** (`rule_flags.csv` is append-only too, but added to by hand on Ryan's decision: H-D5 entry below): never edit or delete a row, never backfill, and never commit rows from a local build
  (they would be sandbox prices). Two sanctioned one-time fills of blank closing columns only:
  fix B2 (`close_novig`) and fix B3 (teaser CLV, `scripts/backfill_teaser_clv.py`, run once by the
  one-time Action on Dec 5, 2026, since removed; 4 teasers and 8 legs filled).
  **Closing line value on teasers and prop unders (fix B3, Dec 5, 2026, Ryan's choices):** a Wong
  teaser's close is each leg's sharp closing spread with the teased number's cover chance there
  carried through the key-number curve (`recommended.teaser_close`, the ledger's own curve; a raw
  no-vig has no price at a teased number), joint chance at -120 as `close_prob`, its EV as `clv`,
  `close_novig` blank; each leg (closing line, leg cover chance, the book's raw no-vig at its own
  spread) goes to the append-only `data/recommended/nfl_teaser_legs.csv`. The review judges
  teasers on that curve CLV. A prop under's close is DraftKings and FanDuel's own no-vig at the
  close (`close_book` "dk_fd"; no sharp book quotes NFL props), at the pick's own line only; a
  moved line keeps `close_line` and no CLV (`recommended.prop_close`). The page's "At the close"
  shows both, and the track table's CLV cell says how many graded picks had a close. A failure never stops a build. No extra Odds API calls: it reads
  the slate and the Props files the build already made.
  **Rolling total:** $10 (`recommended.UNIT`) on every pick; a bet that lands on two tracks counts
  once in the totals and in each track's own record.
  **Page:** `docs/recommended/index.html`, hand-made (not generated): the record page, and each
  week's report per league at `#<league>/<season>/<week>` (picks added as they are published,
  results after the games). It loads the two `.js` files as scripts so it also works from disk.
  `scripts/build_pdf.py` (`render_recommended`, run by both Update Actions) writes each report as
  `docs/recommended/<league>_<season>_w<WW>.pdf`: the newest two weeks every run, older weeks only
  when missing. +EDGE's site bar and hub link to the page. What the product may
  say about the record (live figures with counts and ranges only; no "accurate" or "winning" for a
  track that is not Proven) is in the Project doc.
- **Recommended list: two rule changes on Dec 3, 2026 (Ryan's choices; dated in each track's rule
  on the page; listed in the Project doc `claude/recommended-list-rule-changes.md`).** Picks
  published before them are unchanged. (1) `recommended.OPEN_PRICE_MIN` = -120: `opener_picks`
  skips a book whose price (Kalshi after its fee) is worse than that, takes another of the three
  books that still meets the rule, and publishes nothing when none does. The rule had taken the
  book with the biggest gap whatever its price (TEX +10.5 at -143). (2) `TEASER_SAME_WEEK`:
  `_teasers` pairs legs only within one NFL week; a leg with no partner in its week waits for a
  later build. Three of the first six teasers spanned two weeks. `tests/test_recommended.py`
  pins both, with the rule text.
- **NFL price picks need Pinnacle's line (fix H3, Dec 13, 2026; Ryan approved).** The Dec 3
  board rule (a price bet needs Pinnacle's line, below) never reached the Recommended list:
  `recommended.price_picks` read each book's `ev_line` without checking the anchor, and on a
  consensus-anchored game `ev_line` is measured against the consensus line. Picks like SEA to win
  -370 (Dec 11, week 15) were published that way. Now `price_picks` returns nothing on a game where
  `sheet.sharp_anchored(g)` is False (no `anchor` counts as consensus); the opener and teaser tracks
  don't read the anchor and are unchanged. Same track key: this makes the code meet the track's
  own written rule ("beats the sharp book's fair price"), dated on the page. Picks published before
  it are unchanged in the files (append-only); they are flagged under decision H-D5 (next entry).
  `tests/test_recommended.py` pins it.
- **Picks outside their track's rule are flagged, not removed (decision H-D5, Dec 13, 2026; fix
  H-D5a, Dec 15, 2026; Ryan approved).** `data/recommended/rule_flags.csv` (`row_id`, `rule`,
  `reason`, `certainty`, `flagged_on`) marks picks published outside their track's written rule.
  First rows: the 8 NFL price picks published Dec 7-13 UTC on games Pinnacle hadn't priced, before
  fix H3 (5 certain, 3 probable; a missing anchor counts as consensus, as in H3). The file is
  **append-only and added to by hand, only on a decision of Ryan's** (it holds no prices or
  results, only a recorded decision about ids already published, so the "never commit rows from a
  local build" rule's sandbox-price risk doesn't apply; no Action writes it). Never touches
  `<league>_picks.csv` or `<league>_results.csv`. `recommended.summary`: each track's own record
  (the track table, the cards, the status rule and the season review read it) is the **judged
  record** without flagged picks; the track also carries `flagged` and `all_picks` (the record with
  them) for the footnote. The rolling $10 total, the weeks, the season tiles and every pick row keep
  every published pick; a pick row carries `flag`. The page and the weekly report (so its PDF) tag
  a flagged pick "Outside the rule (H3)", and the track table and card give both figures in a
  footnote. `tests/test_recommended.py` pins it.
- **Opener totals are sized from the totals record (Dec 3, 2026; Ryan's choice A).** `sheet._rate`
  read the totals record only under `openers["total"]`, the college report's name; the NFL report
  calls it `openers["totals"]`, so an NFL total flagged off the opener fell through to the spread
  record and was sized at the spread's 3+ rate (six ledger rows, two with a real stake; outside
  review F-22). It now reads either name and never the spread record for a total. The NFL totals
  record has 116 bets and no holdout block, so under the existing rule (200+ holdout bets, or a
  holdout that made money) an NFL total opener gets no bucket stake: it stays on the sheet as an
  opener bet and in the ledger, at no stake, as the page's "tracking, not a bet type" says.
  College is unchanged. Past ledger rows are not touched. `tests/test_sheet.py` holds it.
  **The page reads the same record (fix H8, Dec 14, 2026; review F-22):** the card's bucket note
  (`bucketText`) read only `OP.total`, so an NFL opener total showed the spreads record labelled
  "Totals 3+ off the opener". `openerRecord` in `site/template.html` reads `total` or `totals`, and a
  total with neither shows only its live line, never the spreads record. Display only;
  `tests/test_opener_totals_record.py`.
- **Small fixes from the outside review (Dec 3, 2026; `tests/test_small_fixes.py`).** (1) `run_props.py`
  passed the Props index's season *summary* to `recommended.update_props`, so the step raised and
  was skipped on every run; it passes the season number. (2) Downloads are written to
  `<name>.part` and renamed when complete (`nflmodel/data._download`, `cfbmodel/data._get_pbp_once`,
  `cfbmodel/players_data`): a cut-off download no longer leaves a partial file that a retry takes
  for the real one, or replaces a good copy. (3) `odds.power_exponent` returns NaN when a side is
  missing (`no_vig_power` gave the other side about 90%). (4) A prop closing value carried across
  a line move is held inside 0 to 1 (`proplog`). (5) An empty history in
  `cfbmodel/players.py` fits without numpy's warnings (the test run had 35). (6)
  `cfbmodel/extra.defenders_missing` orders a team's games by kickoff within one `order`: every
  postseason game shares `POSTSEASON_WEEK`, so a playoff team's later home game was read before
  its earlier away game. `def_missing_2017/2024/2025.csv` were rebuilt (11 postseason rows
  changed, nothing else). The other inputs that sort on `order` were not changed. (7) A
  moneyline's `close_line` is blank in `ledger._clv` and `archive.closing_value` (it held the
  game's closing total); the Live record's Close column hides it on the rows already written,
  and fix B2 (Dec 4, 2026) cleared those old values. The frozen weekly archives' moneylines graded
  before the fix (NFL weeks 8-12, college weeks 9-13; 758 rows) were cleared once on Dec 16, 2026
  (`scripts/blank_ml_close_line.py --write`, fix A6, Ryan's OK; `close_line` only, their
  `close_prob` and `clv` were already right). **Close column in the pick's own sign (fix H4,
  Dec 13, 2026; review F-07):** the stored `close_line` stays home-favoured-positive (the away
  side's handicap); the Live record shows it negated for home-side spreads (`closeOwn` in
  `site/template.html`), as `recommended._close_own` does. Before, 54 of 58 NFL and 129 of 139
  college home-spread rows read opposite to the pick. Display only; `tests/test_close_sign.py`.
- **Past weeks counts the stake the board showed (fix H5, Dec 13, 2026; review F-08).** A frozen
  bet counts in a week's record when `archive.shown_stake` (the largest of its model stake, book
  stakes and bucket stake; `shownStake` on the page) is above 0, and that stake sizes `staked`
  and `units`. Since HAIRCUT_CAP = 0 the model stake is 0, so NFL weeks 8-14 and college 10-14
  showed 0 bets. Stakes count as shown at the time (older weeks keep BetMGM stakes from before
  H-D1a). `index.json` was rebuilt from the frozen files; no frozen file changed. Results are
  still graded at the anchor line and price, not the staked book's. `tests/test_past_weeks_stakes.py`.
  (8) `archive.closing_value` values a Kalshi best price after its fee
  (`odds.kalshi_effective_odds`): it read `best_odds_net`, which nothing writes. (9) Role data
  goes through the Dec 1 guard: `roles.load_guarded` (live builds) retries and raises `BuildStop`
  when this season's role files have loaded before; `roles.depth` and `roles.practice` no longer
  turn a failed download into "no data" once a saved copy exists.
- **The NFL opening-line backtest does not know the game-day wind (Dec 3, 2026; outside review
  F-07).** `pipeline.run` builds its blind frame with `wind=np.nan` as well as no quarterbacks, as
  the college report already did; `features_ext.add_context` reads a frame with no recorded wind
  at the usual 8 mph (the median of every played outdoor game) with `wind_known` 0. Wind is not in
  the margin model, so the spread rows, the early-line weight and the opener stakes are unchanged.
  The totals rows move (3+ points off: 62-50 before, 55-38 after, on a same-data rerun); that
  table gives no stake (see "Opener totals are sized from the totals record").

## Logs kept by the builds (moved from "How changes get made", I10, Dec 19, 2026)

- **Red zone usage (NFL): `data/nfl/red_zone/`** (`scripts/red_zone_usage.py`, from Dec 28, 2026;
  Project doc `claude/plan-red-zone-usage-2026-12-28.md`). Data only: no projection, model, board or
  page reads it. `<season>.csv` (2012 on) has one row per player per game with a carry or a target:
  carries snapped at or inside the 20, 10 and 5, targets at or inside the 20 and 10, end zone
  targets (thrown at least as far as the goal line, from anywhere), his touchdowns on each, the
  team's total of each count and his share. `rollup_<season>.csv` (this season) has each player's
  season to date and last 3 games played. Plays are counted the way `nflmodel/players_data.py`
  counts them, so `car_20`, `car_5` and `tgt_20` equal the projections' `rz_carries`, `gl_carries`
  and `rz_targets`; `--check` compares them and checks that each team-game's shares add to 1. Every
  **Update board** run rebuilds this season's two files from the same nflverse play-by-play (no
  Odds API call, no new task); earlier seasons are built once. A failure never stops the build. The
  projections still share touchdowns out by red-zone targets, red-zone carries and carries inside
  the 5 only: the finer zones were tested on Nov 22, 2026 and not kept (FEATURES.md, "goal-line
  zones"), so using these columns in a projection is a model change under the keep rule.
  **Against outside listings (Dec 29, 2026; tracker item W8, Project doc
  `claude/w8-red-zone-second-source-results-2026-12-29.md`):** these columns will not equal
  Pro-Football-Reference's red zone tables, by definition and not by error. That page leaves out
  snaps at exactly the 20 and at exactly the 5 (it keeps the 10), so `car_20`, `car_5` and `tgt_20`
  read higher here while `car_10` and `tgt_10` are equal; and it counts kneel-downs as carries, so
  a quarterback reads higher there. Both leave out two-point tries and plays wiped out by a penalty.
  Counted with the page's rules, the 2026 play-by-play matched it on every figure compared.
- **Red zone usage (college): `data/cfb/red_zone/`** (`scripts/cfb_red_zone_usage.py`, from Dec 29,
  2026; Project doc `claude/plan-red-zone-usage-2026-12-28.md`, "College: is the data there?"). The
  college twin of the NFL files above, and data only: no projection, model, board or page reads it.
  `<season>.csv` (2014 on, regular season and postseason, bowls included since this is not a record
  or a test) has one row per player per game with a carry or a target: carries snapped at or inside
  the 20, 10 and 5, targets and catches at or inside the 20 and 10, end zone targets, his touchdowns
  on each, the team's totals and his share. `rollup_<season>.csv` (this season) has each player's
  season to date and last 3 games played. Players are keyed by ESPN athlete id.
  **How far to trust it (checked on every season file, Dec 29, 2026):** carries, catches and
  touchdowns by zone are good for every season. Targets are good from 2025 only: an incompletion
  names its receiver 87-89% of the time in 2025-26, 71-73% in 2014-20, and 54%, 47%, 41% and 19% in
  2021-24, so 2021-24 targets are not usable. `team_inc_named` gives that share for each team-game.
  End zone targets start in Week 9 of 2025, when the source began carrying air yards; `ez_tgt` is
  blank, not zero, in a team-game with air yards on under half its passes (`team_air_named`).
  **Counting:** the play filters of `cfbmodel/players_data.py` (plays wiped out by a penalty and
  kneel-downs out; sacks out of targets and of carries), plus two-point tries left out as in the NFL
  files. The college cache's own `targets`, `rz_targets`, `rz_carries` and `gl_carries` keep
  two-point tries, so they run slightly higher; `--check` counts them the cache's way and compares
  this season exactly. An earlier season's saved cache can differ on a few dozen rows, because the
  source file has been revised since that season's one build; `--check` prints those as notes. A
  college box score counts sacks as quarterback runs and these carries do not, so a quarterback's
  carries here are below his box score. Every **Update college board** run rebuilds this season's
  two files from the same play-by-play download (no Odds API call, no new task); earlier seasons are
  built once. A failure never stops the build. The college touchdown chain shares touchdowns out by
  catches and carries and uses none of this: using these columns in a projection is a model change
  under the keep rule.
- **Wong teaser record (NFL): `data/teasers/`** (`nflmodel/teaserlog.py`, from Nov 6, 2026; the
  Project doc `claude/betting-strategies.md`, strategy 2). Every **Update board** run logs each side
  whose DraftKings, FanDuel or anchor line is in a Wong range (underdog +1.5 to +2.5, favourite -7.5 to
  -8.5) to `nfl_log.csv` (a row whenever its lines or total change, until kickoff; append-only),
  grades it after the game into `nfl_results.csv` (append-only) and writes the summary
  `nfl_record.json`. It reads the slate and writes only `data/teasers/`; the board shows none of it,
  and a failure never stops the build. The strategy's rule (underdog legs, total 49.5 or less, two-team
  teasers at -120 or better) is fixed in the module's constants; change it only with Ryan.
  **Scenario tags (Dec 4, 2026, Ryan; Project doc `claude/teaser-scenarios-results-2026-12-04.md`):**
  `teaserlog.tag` gives each logged side, once, `thursday` (kickoff on a Thursday, US Eastern) and
  `more_rest` (its rest days in the nflverse schedule exceed the opponent's by 3+; blank if the game
  isn't in the schedule) in `nfl_tags.csv` (append-only; the 2026 sides logged before Dec 4 were
  backfilled from the schedule, which fixes both before kickoff). `nfl_record.json` gains `tags`: leg
  records by tag for strategy legs and all dog legs. Tags never change which legs are logged, graded
  or paired, and a tag failure never stops the log. They are read with the strategy after the 2026 and
  2027 seasons under the rule in `claude/betting-strategies.md` §2.
  **Real prices (Dec 30, 2026, Ryan: the push and form, both books; `nflmodel/teaserprices.py`;
  edge-model-archive `claude/plan-teaser-price-log-2026-12-30.md`):** no feed carries teaser prices, so
  Ryan types them. When an **Update board** run publishes a teaser on the Recommended list, it sends one
  ntfy push with a link to the **Log teaser price** Action (`teaser-price.yml`): the two teams, the
  FanDuel and DraftKings prices with their signs, and the teased numbers only where a book's differ from
  the pick. The Action appends a row per book to `nfl_prices.csv` and answers with a push saying "Saved"
  or "Not saved" and why. It refuses a teaser that isn't published or has kicked off, and a price with no
  sign or outside -200 to +120. Teased numbers keep a minus sign; one with no sign is a plus.
  A mistype is entered again: the latest row for a teaser and book is read, both stay. **It never asks or records whether a bet was placed.** **Carried forward (Dec 30, 2026, Ryan;
  set before any price was entered):** by their published house rules FanDuel and DraftKings pay teasers from a chart, whatever the teams,
  so a teaser nobody read a price for takes that book's last reading from before it was published, up to
  45 days old. It is worked out on each build, never written as a row. One read only at other numbers is
  not filled in. The new-teaser push gives the prices on file and asks only for a missing one. A push asks
  for a check 28 days after a book's last reading, and again at 42, on the next **Update board** run
  (September to February); typing CHECK in the team box saves a price with no teaser (`row_id`
  `price_check`). Each board build writes the read to `nfl_record.json` as `prices`: `pick_book` (the main
  read: the pick's own book, the price read at the pick's own numbers, else the carried one, with how many
  were `read` and `carried`) and `books`, each with the average price, how many were -120 or better, and
  units, return and closing line value at the real price beside -120; `standing`, the price on file; and
  `prices_read`, every different price seen (two close together would mean a book isn't using one chart,
  and the carrying is wrong). Teasers with no price are counted, never guessed; those that kicked off
  before Dec 30, 2026 are not counted. First read at 10 teasers with a price, read or carried; a verdict
  on closing line value not before 100 graded. **The Recommended list still
  grades at -120**, and no stake reads the prices. **From Dec 30, 2026 a teaser is published only at a
  book whose price on file is -120 or better** (Ryan's decision that day; `recommended.teaser_books`): the
  rule had always said so, but nothing checked it, and the first real prices were -134 at FanDuel and -135
  at DraftKings. No price on file, or one over 45 days old, means that book doesn't qualify. It turns
  itself back on at the next board build after a price of -120 or better is entered, and `STATUS` stays
  "trial". Picks already published are kept and graded. The Picks record's teaser card says it is waiting,
  with the last prices (`price_note`). The leg log goes on as before.
  **The NFL board's teaser marks start from the checked price (Dec 30, 2026, Ryan approved the mockup;
  edge-model-archive `claude/plan-board-teaser-price-2026-12-30.md`).** The build writes the better book's
  price on file, with both, to `slate.teaser_price` (`teaserprices.board_price`). In `site/template.html`
  `TPX`, `TQ` (the price) and `TBE` (a leg's break-even) are read by the Teasers section's price box and
  note, the Best bets document, Line movement's teaser leg and a game page's teaser legs; `run_market.py`
  alerts read the same field. Nothing on file in 45 days, or the college board: -120, with the old wording.
  Don't write 73.9% or -120 into a teaser mark again; use `TBE` and `TQ`. `sheet.TEASER_CLEAR` and the
  `clears` it sets stay at -120, for the college board's alerts. No chance, stake, record or pick reads it. The Action is outside `board-commits` on
  purpose (a newer waiting run would replace a typed entry); each try starts from the newest `main`, and
  it writes only `nfl_prices.csv`, which no build writes.
- **Offensive-line watch (NFL): `data/ol_watch/`** (`nflmodel/olwatch.py`, from Nov 13, 2026; Project
  doc `claude/plan-unit-tracker-this-week-2026-11-13.md`). A paper record of the one lead from the
  Nov 11 unit check: teams missing two or more of their usual five linemen. Every **Update board** run
  logs each team with two or more of its `data/cache/ol_core_<season>.csv` linemen out (report,
  reserve list, or a confirmed-news row in `data/overrides.csv`) to `nfl_log.csv` (a row whenever the
  linemen out or the team's spread or total change, until kickoff; append-only), grades it after the
  game into `nfl_results.csv` (append-only: points against the implied team total and cover, at the
  first flag and at the last line before kickoff) and writes the summary `nfl_record.json`. It writes
  only `data/ol_watch/`; the board shows none of it, no bet is flagged from it, and a failure never
  stops the build. The reading rule is in the module's docstring (read after the 2027 season; a
  model test only if the shortfall against the flag-time team total reaches 2 standard errors);
  change it only with Ryan. The "NFL late availability" tasks mention these teams in their report
  ("Offensive-line watch") but write nothing here.
- **Forecast log (both boards): `data/forecast_log/<league>_<season>.csv`** (`nflmodel/forecastlog.py`,
  from Nov 11, 2026; Project doc `claude/plan-uncertain-qb-test-2026-11-11.md`). Every **Update board**
  and **Update college board** run appends a row for each game that has not kicked off when its line,
  either quarterback or his status changed, or its forecast or weight moved past a small tolerance
  (`forecastlog.TOL`: the model is refitted every build and wobbles by a hundredth of a point): the
  raw model, the line it was blended with, the blend shown, the weight, both quarterbacks and, on the
  NFL board, each quarterback's level on the week's injury report and Friday practice. Append-only:
  never edit or delete rows. A build that showed wrong numbers is listed in
  `data/forecast_log/known_bad.csv` (league, at, reason) instead; `forecastlog.read()` and
  `read_inputs()` leave those rows out unless `all_rows=True`, so a test never uses them by accident
  (first entry: the NFL build of Dec 1, 2026 21:06 UTC, run without the player-role inputs). The board shows none of it and a failure never stops a build. Why it
  exists: `docs/archive/` keeps only the last refresh before kickoff, so the opener and midweek
  forecasts lived only in git history; a test of the blend weight at the times the board is used
  reads this log. Rows marked `backfill` were rebuilt from that history on Nov 11, 2026
  (`scripts/forecast_log_backfill.py`, one-off; NFL from Oct 7, college from Oct 19) and carry no
  quarterback status. `qb_flag` is deliberately not in the archive's game keys: a past week's page
  would start showing the tag.
  **Inputs (from Nov 19, 2026):** with each row written, the raw game-model inputs the build priced that
  game from (every margin and total feature plus each side's quarterback delta) go to
  `data/forecast_log/<league>_<season>_inputs.csv` in long form (`at, game_id, input, value`; joined to the
  forecast row on `at` and `game_id`), so a feature-list change never breaks the file. Same rules:
  append-only, never shown, a failure never stops a build. It is the record of what the board knew at
  bet time, for fitting and scoring the game model on bet-time information (Project doc
  `claude/plan-bettime-information-tests-2026-11-19.md`); the backtest's own inputs know the actual
  starters and game-day inactives.
- The **Player props** and **Prop price backfill** Actions (`props.yml`, `props-backfill.yml`)
  also commit straight to `main`, only under `data/props/` (the prop log, results, snapshots,
  credit usage and past prices) and, for Player props, `docs/props/` (the board's Props files). They share the `board-commits` group too. The backfill runs
  only by hand; to resume one, start a new run with the same inputs, never **Re-run** (it
  checks out the old commit and fetches the season again, ~16,000 credits).
- The **Market line backfill** Action (`market-backfill.yml`, by hand only;
  `nflmodel/marketbackfill.py`) commits only `data/market/history/` (and `history_all/`) and
  `data/props/api_usage.csv`, in the `board-commits` group: past Pinnacle, DraftKings and
  FanDuel game lines for one league-season per run, an "open" snapshot each Monday 12:00 UTC
  and a "close" before each cluster of kickoffs. Its `plan` input (on by default) prints the
  snapshots and their cost and spends nothing; **ask Ryan before a run that spends credits**.
  From Nov 29, 2026 its `kinds` input also takes `wed` and `fri` (sport-wide 16:00 UTC mid-week
  snapshots) and `dopen` and `dclose` (per-game calls at the open and close moments for team
  totals, first-half and first-quarter lines and alternate spreads and totals,
  `marketbackfill.DERIV_MARKETS`; cost 10 x markets per game). `load()` still returns only open
  and close, so existing graders are unchanged; `load_kinds()` reads the new kinds.
  From Nov 30, 2026 its `all_books` input (off by default) fetches **every US book** instead of
  the three named ones (The Odds API's `us` region, `marketbackfill.ALL_REGIONS`; 10 credits per
  market per snapshot, open and close only) and saves them under `data/market/history_all/` in
  the same layout, which the Action also commits. Nothing reads that folder except the
  consensus-outlier test (`claude/plan-book-ideas-tests-2026-11-30.md`), so the three-book files
  and every grader that uses them are unchanged.
  One file per snapshot, never edited; a header-only file is a snapshot the API had nothing
  for. Resume a stopped run with a new run and the same inputs, never **Re-run**. The boards
  never read these files; `experiments/pinnacle_grade.py` does.
- The **College prop backfill** Action (`cfb-props-backfill.yml`, by hand only, from `main`;
  `nflmodel/cfbpropbackfill.py`) fetches past DraftKings and FanDuel college player props from The
  Odds API's archive (one snapshot per game, ten minutes before kickoff, newest weeks first) for
  grading the college board's prop projections. It commits only `data/props/history_cfb/` and
  `data/props/api_usage.csv`, in the `board-commits` group. Inputs: `season` (2023 or later) and
  `max_credits` (default 32,000). Cost: about 2,200 Odds API credits a week with all eight markets;
  Ryan approved up to 32,000 for the 2025 season on Nov 1, 2026, and **any other run that spends
  credits needs his OK first**. To resume, start a new run with the same inputs, never **Re-run**.
- The **Polymarket history probe** Action (retired Dec 4, 2026 by fix D5: workflow file deleted; script and saved output kept; `polymarket-history-probe.yml`, by hand only, Nov 30,
  2026; `experiments/polymarket_history_probe.py`) commits only
  `experiments/out/polymarket_history_probe/` and `data/props/api_usage.csv`: when Polymarket US
  (and Kalshi) first appear in The Odds API's history for NFL and college lines and props. Step 1
  of the Polymarket look-back; nothing feeds the boards. It found Polymarket US for NFL game lines
  only, from October 2026. Step 2 is the **Polymarket look-back** Action (`polymarket-lookback.yml`,
  by hand only; `experiments/polymarket_lookback.py fetch`, then `analyze` offline), which commits
  only `experiments/out/polymarket_lookback/` and the usage log.
- The **Polymarket US discovery** Action (retired Dec 4, 2026 by fix D5: workflow file deleted; script and saved output kept; `polymarket-us-discovery.yml`, by hand only, Nov 30,
  2026; `experiments/polymarket_us_discovery.py`) reads Polymarket US's own public API
  (`gateway.polymarket.us`, no key, no Odds API credits) for NFL, college football, NBA and
  college basketball and commits only `experiments/out/polymarket_us_discovery/`: what it posts
  (market types, prop kinds) and how far its price history reaches. Research for a record-only
  feed (football and basketball both); nothing feeds the boards.
- The **Kalshi trades probe** Action (retired Dec 4, 2026 by fix D5: workflow file deleted; script and saved output kept; `kalshi-trades-probe.yml`, by hand only, Dec 1, 2026;
  `experiments/kalshi_trades_probe.py`) reads Kalshi's public trade prints and candlesticks for a
  few open and settled game markets and commits only `experiments/out/kalshi_trades_probe/`, in the
  `board-commits` group. No key, no credits; research for the maker-fill check (Project doc
  `claude/plan-exchange-fillability-check-2026-12-01.md`). Nothing reads its output.
- **Raw Kalshi API data never goes in this repo (Dec 15, 2026, Ryan, open item D13; `claude/fix-decisions.md`,
  "Kalshi record-only logs").** Kalshi's Developer Agreement v1.1 section 3.1 allows storing API data only to
  facilitate Ryan's own trading and bars sharing it without written authorization, and this repo is public.
  Raw Kalshi rows (order books, candles, market lists, trades) live in the private repo **rhyman7/kalshi-data**,
  whose workflows (`depth.yml`, `maker-fill.yml`) check out this repo, run the code here and commit the output
  there. Only scored summaries (counts, measures, verdicts) may be committed here, by hand. `.gitignore` blocks
  the old raw paths. The boards' Kalshi game-line prices come through The Odds API and are not affected.
  On Dec 15 the raw files already here were moved there and removed from main (history not rewritten):
  `data/exchange_depth/kalshi/`, the maker fill's `candles.json.gz` / `markets.json.gz` / `rows.csv.gz`,
  `experiments/out/kalshi_trades_probe/raw.json.gz` and `experiments/out/exchange_depth_probe/raw.json.gz`.
- The **Kalshi maker fill** Action (`kalshi-maker-fill.yml`, by hand only, Dec 1, 2026; **moved to
  rhyman7/kalshi-data's `maker-fill.yml` on Dec 15, 2026 (D13); the history below is kept for the record**;
  `experiments/kalshi_maker_fill.py`) measures whether a resting order on Kalshi at a fair-value price
  would have filled before kickoff and how the filled ones did. It reads the stored market snapshots
  and Kalshi's public market list and hourly candlesticks (no key, no credits) and commits only
  `experiments/out/kalshi_maker_fill/`, in its own concurrency group (not `board-commits`: the fetch can take a while). The posted price is rebuilt from
  Pinnacle's no-vig chance (Ryan's option A): the board's own "Post on Kalshi at" price is not stored.
  Rule fixed beforehand in the Project doc `claude/plan-kalshi-maker-fill-measurement-2026-12-01.md`.
  `--analyze` re-runs the report from the saved fetch. Nothing reads its output.
  **Forward test (Dec 2, 2026; rule in `claude/plan-kalshi-resting-order-forward-test-2026-12-02.md`):** the
  Action's `start`, `end` and `out` inputs fetch one window of games (by kickoff date, ET) into
  `experiments/out/kalshi_maker_fill/<out>/` with `--fetch-only`: rows, market list and candles are saved
  and no fill, closing price or result is computed or printed. Batch 1 (`forward_1`) on or after Dec 21,
  2026 for Dec 1-20; batch 2 (`forward_2`) on or after Jan 11, 2027 for Dec 21-Jan 10. Only
  `experiments/kalshi_habits_forward.py` scores them, once both are in. With the inputs blank the Action
  runs the Dec 1 measurement unchanged.
- The **Odds API refresh probe** Action (retired Dec 4, 2026 by fix D5: workflow file deleted; script and saved output kept; `odds-refresh-probe.yml`, by hand only, Dec 1, 2026;
  `experiments/odds_refresh_probe.py`) polls the soonest NFL and NBA game's DraftKings and FanDuel
  player props every few seconds for a few minutes (about 310 credits, capped by its `max_credits`
  input) and commits only `experiments/out/odds_refresh_probe/` and `data/props/api_usage.csv`, in
  its own concurrency group (it runs for minutes). It measures how often the API's prices refresh
  and whether fast polling is rate-limited, ahead of a possible trial logging prop prices around
  NFL inactives. Each poll adds a row to the usage log (about 155 rows a run). Nothing reads its output.
- The **Inactives price log (trial)** Action (`inactives-price-log.yml`, Dec 1, 2026;
  `experiments/inactives_price_log.py`) logs DraftKings' and FanDuel's 13 board prop markets for
  each NFL game every 30 seconds from 105 to 30 minutes before kickoff (inactives are due at 90),
  to measure how long the books take to move props after inactives. About 1,950 credits a game,
  27,300 for a 14-game Sunday, capped by its `max_credits` input (default 30,000 a run). It commits
  only `experiments/out/inactives_price_log/` and one summary row per run in
  `data/props/api_usage.csv`, in its own concurrency group (it runs for hours). Nothing reads its output.
  **Paused Dec 4, 2026 (fix D5):** the Thursday, Dec 3 rehearsal ran. The Sunday,
  Dec 6 run was cancelled (the task that reads the log is paused until Phase E, decision 0.6), its
  three date-only schedule lines were removed, and the workflow is disabled in the Actions tab. By
  hand only, once re-enabled.
- The **Exchange depth probe** Action (retired Dec 4, 2026 by fix D5: workflow file deleted; script and saved output kept; `exchange-depth-probe.yml`, by hand only, Dec 1, 2026;
  `experiments/exchange_depth_probe.py`) reads Kalshi's and Polymarket US's public APIs (no key,
  no Odds API credits) and commits only `experiments/out/exchange_depth_probe/`: whether each
  exchange gives the size behind its best price and an order book. Step 0 of the fill check
  (Project doc `claude/plan-exchange-fillability-check-2026-12-01.md`); nothing feeds the boards.
- The **Polymarket US log** Action (**retired Dec 30, 2026**, Ryan, after the comparison below: workflow
  file and the Watchdog's restart of it removed; code and saved data kept; `polymarket-us-log.yml`, Nov 30
  to Dec 30, 2026; `nflmodel/polymarketus.py`) recorded Polymarket
  US prices for NFL, college football, NBA and college basketball from its own public API (no key,
  no Odds API credits): full-game moneylines, spreads, totals, team totals and player prop rungs.
  Each market is a Yes/No contract: `yes_ask` is the best ask, `no_ask` is 1 − best bid, before the
  fee (`fee_coef`, 0.11 on Nov 30, 2026; fee = coef × p × (1 − p) a contract). Only changed rows
  were kept, in `data/polymarket_us/<league>/<UTC date>.csv.gz`. **Record only:** nothing on the boards,
  ledger, alerts or grades read it. Keep `polymarketus.py`: `exchdepth.py` imports it, and the Kalshi depth
  log in rhyman7/kalshi-data runs `exchdepth.py` from this repo. To restart the log, restore the workflow
  file and the Watchdog's `pm_slots` from git history.
- **Exchange depth (Dec 1, 2026; `nflmodel/exchdepth.py`; since Dec 30, 2026 it runs only in
  rhyman7/kalshi-data, for Kalshi: the Polymarket US half stopped with the log above).**
  For games in the next 24 hours (12 for college basketball from Dec 10, 2026, `WINDOW_BY_LEAGUE`:
  the Dec 5 overnight run spent 17 of its 20 minutes, almost all on Saturday's college slate), the size at the best price and the average price paid for $10 and
  $20 (walking the book) on Kalshi (game series: moneyline, spread, total per league; the order book is
  fetched only when the best price doesn't hold $20) and Polymarket US (game lines, plus prop rungs
  whose Yes or No ask is 0.50-0.95: Ryan's "comparison set only", Dec 1). One row per market per run,
  not deduplicated, in `data/exchange_depth/<exchange>/<league>/<UTC date>.csv.gz` (**from Dec 15, 2026
  Polymarket US only here, to Dec 30; Kalshi depth runs and is stored in rhyman7/kalshi-data, D13**). Prices before
  fees. **Record only:** for the fill check and the Dec 28 Polymarket US comparison (Project doc
  `claude/plan-exchange-fillability-check-2026-12-01.md`); nothing on the boards reads it. **The comparison ran Dec 30, 2026 (`experiments/polymarket_compare.py`): Polymarket US did not pass** its pre-set mark on NFL or NBA props (best price in 7.5% and 8.6% of cells, 20% needed). Reading the log: on a spread row with a + line, Yes is the first team at +line although the title names the other team, and `football_team_points_full_game_total` is a team total. Polymarket books are fetched five at a time (`PM_WORKERS`, under its public rate limit): one at a time, the first run (Dec 1) took 15 minutes for 2,700 NBA books and timed out before college basketball.
- **Record-only books (`market.LOG_ONLY`, Nov 30, 2026: `polymarket_us`; `circasports` added the
  same day, a second sharp book to compare with Pinnacle).** The main market snapshot asks for them
  with the five board books (up to ten named books are one region, so no extra credits) and stores
  their rows, but `market.load()` leaves them out unless called with `all_books=True` (only
  `store()`'s dedupe and research do). No board, game page, ledger, alert or grade sees them.
  Putting one on the boards is Ryan's call and needs its fee in `bets.py` (as Kalshi's), plus
  `RETAIL`, `ledger.MY_BOOKS` and the kickoff alert.

## Books, exchanges and staking holds (moved from "How changes get made", I10, Dec 19, 2026)

- **BetMGM is a price to see, never a book that bets (H-D1, Dec 13, 2026; Ryan's call).** BetMGM
  stays in `market.BOOKS` and `market.RETAIL`, so it is snapshotted, shopped and shown in every
  "Every book" table, tagged "Not your book" and greyed (`bookTag`/`isMine` in both templates).
  The only books that may qualify or stake are `bets.BET_BOOKS`, which is `ledger.MY_BOOKS`
  (DraftKings, FanDuel, Kalshi): `bets.with_post_at` marks every quote `mine` and sets any other
  book's `stake` to 0 (his books sort first); `slate.bet_books` picks `best*`, `beats_sharp` and
  `sharp_ev` from his books only, for game lines and derivatives on both boards; Kalshi's
  `post_match` matches DraftKings and FanDuel only; `sheet.bucket_stakes` picks `bucket_book` from
  his books; `sheet.no_book_no_stake` treats a side quoted only at BetMGM as unquoted. So BetMGM
  never sets a tier, a stake, the Best book, "Bet now" or cap use. A side whose price beats the
  sharp line by `PRICE_MIN` only at BetMGM gets `other_beats` {book, ev_line}; `sheet._other_only`
  leaves it untiered at no stake and marks it `other_only` and `tracked`; `ledger.record` writes
  it at BetMGM's price, stake 0, as its own kind `ledger.PRICE_OTHER` ("price_other"), so the
  price record and `sheet.clv_guard` hold his books only and the "Other books (BetMGM)" line keeps
  growing. Ledger and Best Bets rows from before Dec 13 are unchanged (append-only). Adding a
  book that may bet means adding it to `ledger.MY_BOOKS` (Ryan's call).
- **The Kalshi end date (`ledger.KALSHI_UNTIL`; second review F19, Ryan's decision of Dec 29, 2026).**
  Empty (`None`) today: Kalshi is one of his books and every build is what it was before the setting
  existed, apart from two new fields in each board's `meta` (`my_books`, `kalshi_until`). It is set,
  to a US Eastern day, only by Ryan's dated decision in `claude/fix-decisions.md`, in the same pull
  request as the basketball setting (bb-value-board `oddsapi/books.py`). From that day Kalshi is a
  price he sees, exactly as BetMGM is above: `bets.with_post_at` marks its quotes `mine: False` at
  stake 0 and gives them no ceiling (`post_at`, `post_match`; `sheet.bucket_post_at` the same), so it
  never sets a tier, a stake, the Best book, "Bet now" or cap use; a side his other books also beat
  the sharp line on is staked there, and one only Kalshi beats it on is tracked at no stake as
  `price_other`. Code that chooses a book calls `ledger.my_books()` (`bets.bet_books()`): the bet
  card, the Picks record's quotes (`recommended._mine`), the kickoff alert, the card push and the
  Today feed. `ledger.MY_BOOKS` and `bets.BET_BOOKS` are that list when the build starts. **Records
  are read by each row's own day, and no row is rewritten:** `ledger.mine_mask` counts a Kalshi row
  as his when it was flagged (`flagged_at`, or `at` in the card record, in Eastern time) before the
  end date, and `ledger.by_books`, `sheet.price_release_stat` and `sheet.opener_release_stat` use
  it, so the release rules count Kalshi bets made before that day and only DraftKings and FanDuel
  after. Wording follows the setting: `ledger.books_text()` (kickoff alert), `recommended.rule_text`
  (each track's rule sentence, with the date Kalshi stopped counting) and, in both templates,
  `MY_BOOKS`/`MY_NAMES`/`KALSHI_MINE`/`MINE_ROW` from `meta.my_books`. Not covered, to reword by
  hand when the date is set: the Manual, Start here and the Today page (rhyman7.github.io), and the
  Prop Ladder. The condition that reverses it: Kalshi reopens to him, by a new dated decision;
  clear the date and note the gap here. Tests: `tests/test_kalshi_until.py`.
- **Release gates: how they are read (second review F22, Dec 30, 2026; Ryan's call; staking rule).** It covers
  the college price tier, the NFL opener spreads and totals, and derivatives, all below. Each gate is read at
  every build, at 1 SE on 50+ graded bets. An open gate shuts at the first build where its CLV is no longer
  above zero by 1 SE, not only at zero or below (H-D3's first wording); that is what the code has always
  done. Not chosen: reading only at fixed counts (50, 100, 150), or 2 SE. In 20,000 simulated tracks with no
  edge a gate opened by luck in 47% by 300 bets, but such bets are about break-even, and every stricter
  version gave up more on a real +1% edge than it saved. **What reverses it:** a gate opens and the bets
  staked from then on (flagged after Dec 30, 2026) average a CLV below zero over 50 or more graded bets; then
  the rule comes back to Ryan. `gatepush.staked_since` counts them, `gatepush --status` prints them once
  there are any, and the Weekly digest raises it. Numbers: edge-model-archive
  `claude/f22-release-gates-options-results-2026-12-30.md`.
- **College price tier: tracked at no stake until it beats the close (H-D3, Dec 13, 2026; Ryan's
  call; staking rule).** `cfbmodel/config.PRICE_STAKE_RULE = "clv_release"` (the NFL board has no
  such setting and is unchanged). At each college build, after `sheet.clv_guard`,
  `sheet.price_release_stat` measures the tier's closing line value over graded Pinnacle-anchored
  `price` rows at `ledger.MY_BOOKS` (not `price_cons`, `price_other` or BetMGM), with the standard
  error clustered by game, and `sheet.price_hold` keeps every `price` bet and derivative on the
  sheet, tiered, at no stake (model, book and bucket stakes 0), marked `tracked` and `price_hold`,
  until that CLV is above zero by 1 SE (`PRICE_RELEASE_Z`) on `CLV_GUARD_N` (50) or more bets;
  then the stakes come back by themselves, and go away again once it isn't (F22, above). A record that
  can't be read holds (never releases blind). `meta.price_rule` carries the state, n, CLV and SE.
  The ledger writes held bets as `price` at stake 0 (`FLAG_TIERS`), so the record that releases
  them keeps growing; Best Bets logs the stake change as a new entry; the kickoff alert leaves
  `price_hold` bets out. The page shows "Track only" and "— tracked", one sentence in the Bet
  sheet note (`priceRuleText`), and "Tracked until CLV > 0 by 1 SE" on the closing line value
  table. Evidence when decided: 148 Pinnacle-anchored bets, CLV +0.06% ± 0.58%, flat −9.5% ±
  7.3%; raising `PRICE_MIN` to 2% or 3% did not close better (`claude/fix-decisions.md`, H-D3).
  (Until fix H8b, Dec 14, 2026, this ran after the game cap, so a held price bet could still shrink
  another staked bet in its game; 0 cases on Dec 13. The game cap now runs after it: `sheet.cap_games`.)
- **NFL opener bets: tracked at no stake until they beat the close (I1, Dec 19, 2026; Ryan's call;
  staking rule).** `nflmodel/config.OPENER_STAKE_RULE = "clv_release"` (college has no such
  setting; its openers are unchanged). At each NFL build, after `sheet.clv_guard`,
  `sheet.apply_opener_rule` reads `sheet.opener_release_stat` for each market (Spread, Total): graded
  `opener` ledger rows at `ledger.MY_BOOKS` (consensus rows are not counted), CLV with the standard
  error clustered by game. `sheet.opener_hold` sets every `opener` bet in a held market to no stake
  (model, book and bucket stakes 0), marked `tracked` and `opener_hold`, until that market's CLV is
  above zero by 1 SE (`PRICE_RELEASE_Z`) on `CLV_GUARD_N` (50) or more bets; then its stakes come
  back by themselves, and go away again once it isn't (F22). Spreads and totals are judged apart. A
  record that can't be read holds. A released total still has no bucket rate (no holdout block),
  so it carries no stake until Ryan approves a sizing plan. `meta.opener_rule` carries each
  market's state, n, CLV and SE. The ledger writes held bets as `opener` at stake 0 (`FLAG_TIERS`);
  they leave the Best bets card and the bet sheet (both list staked bets only, M45) and the kickoff
  alert; they stay on Line movement. The page adds one sentence to the sheet note
  (`openerRuleText`), "Tracked until CLV > 0 by 1 SE" on the closing line value table's opener row
  (when both markets are held), and "Track only"/"— tracked" wherever a held opener is drawn.
  Evidence when decided: NFL opener ledger CLV −2.9% ± 1.9% on 61 (his books: spreads −1.9% ± 2.2%
  on 45, totals −11.4% ± 8.8% on 6); spreads 2+ at Pinnacle's opening price on unseen 2020-22
  −0.6% ± 0.7% (`claude/i1-nfl-opener-stakes-results-2026-12-19.md`, `claude/fix-decisions.md` I1).
  The same decision kept `clv_guard` at 2 SE and set no stake cut on a line that moved against a
  staked opener (the card's "Line moved against" note says so).

## Frozen test fits, wind and stadiums (moved from "How changes get made", I10, Dec 19, 2026)

- **Frozen test fits: `experiments/frozen/`.** A pre-set test that is scored on weeks still to
  be played freezes its fit here before those weeks are scored (first: the NFL floor-rung
  re-reading, `rung_recalibration_map.json`, Nov 18, 2026, fitted on data through 2026 week 10
  and scored on weeks 11-13; Project doc `claude/plan-rung-recalibration-test-2026-11-18.md`).
  Second: the main-line curve for floor rungs, `market_ladder_shape.json` (Nov 18, 2026, fitted on
  2025 only, scored on 2026 weeks 8-13; `claude/plan-market-ladder-test-2026-11-18.md`).
  Never edit or refit a frozen file; the script refuses to overwrite one. Only coefficients go
  here, never PFF rows. The boards do not read these files.
- The **Outside ratings** Action (`outside-ratings.yml`, by hand only; choose the league) runs
  `experiments/fetch_outside_ratings.py --league cfb|nfl` and commits only that league's folder,
  `data/cfb/outside/` or `data/nfl/outside/` (NFL added Dec 3, 2026): The Prediction Tracker's
  season files (`ncaa<season>.csv` from 2015, `nfl<season>.csv` from 1999; every tracked system's
  predicted margin per game, recorded before kickoff; the NFL page's separate totals archive is not
  fetched), this week's file under `live/<date>.csv` (kept so the archive can be checked for
  after-the-fact revisions) and `manifest.json` (source, time, sha256, columns per file). The
  source posts each week's predictions midweek (the NFL page read "Updated: Thursday" on Dec 3,
  2026), after openers, so these numbers can be graded against the close but not bet at the opener. The files are saved byte for byte as served; never edit them. They exist for the pre-set
  test in the Project doc `claude/plan-cfb-outside-ratings-test-2026-11-20.md` and for grading
  public systems against our closes (`claude/public-model-records-vs-close-evidence-2026-12-03.md`);
  the boards and the model do not read them. The source says its predictions are for research and informational use,
  so nothing built on these files goes into a product that is sold until the data-rights check.
  The site refused GitHub's runners on Dec 3, 2026 (HTTP 403 on the NFL archive and prediction
  pages; run 47205186712 saved nothing and failed on purpose), so the NFL files were added by hand
  the same day (commit 97f7c8c1). If a later run fails the same way, add the files by hand again
  with their `manifest.json` entries; the Action is not on a schedule, so nothing else depends on it.
  **Blocked since Dec 3, 2026:** the site answers the Action with HTTP 403 (run 47205186712 saved
  nothing), so do not rely on the Action; never try to get round the block. The NFL folder was
  filled by hand instead (Ryan downloaded the files from `nflarchive.html` on Dec 3, 2026):
  `nfl1999.csv`-`nfl2026.csv` (sides; 2026 through week 10) and `nfltotals2018.csv`-
  `nfltotals2026.csv` (predicted totals, no scores: grade them with nflverse results), renamed to
  four-digit seasons; `manifest.json` keeps each file's served name, sha256 and row count. Gaps
  in the source: 2006 holds weeks 1-9 only; 1999 has 6 rows with no week and one repeated game;
  2005, 2008, 2009 and 2011 are a few games short.
- The **Wind history** Action (`wind-history.yml`, by hand only) runs
  `experiments/fetch_wind_history.py` and commits only `data/cache/wind_history.csv`: the
  archive wind at kickoff (speed, gusts, direction, along-field and crosswind parts) for
  every played outdoor NFL home game since 2014, one Open-Meteo archive call per stadium per
  game day, resumable. It shares the `board-commits` group. The test that reads it is
  `experiments/wind_direction_test.py` (FEATURES.md "Wind direction and gusts").
- The **Weather history** Action (`weather-history.yml`, by hand only, from `main`) runs
  `experiments/fetch_weather_history.py` and commits only `data/cache/weather_history.csv`: rain,
  snow and temperature during every played outdoor NFL home game since 2014, from Open-Meteo's free
  history archive (one call per stadium per season, resumable; optional `limit` input). No Odds API
  credits. It shares the `board-commits` group. Only experiment scripts read it (`precip_test.py`,
  `rain_forecast_backtest.py`, `precip_forecast_grade.py`, `weather_under_teaser.py`); the boards and
  the model do not.
- The **Forecast history** Action (`forecast-history.yml`, by hand only) runs
  `experiments/fetch_forecast_history.py` and commits only `data/cache/forecast_history.csv`: the
  rain and snow *forecast* for every played outdoor NFL home game since 2022 from Open-Meteo's
  forecast archives (game-morning forecasts from 2022; 1, 2 and 3 days ahead from 2024, the
  earliest those exist), summed over the board's game window, up to two calls per stadium per
  season, resumable. It shares the `board-commits` group. Only
  `experiments/rain_forecast_backtest.py` reads it (FEATURES.md "Rain and snow"); the boards and
  the model do not.
  Ticking **wind** (Dec 1, 2026) runs it with `--wind` instead and commits
  `data/cache/forecast_wind_history.csv`: the kickoff-hour 10 m wind in mph (the board's own
  reading) for the same games and leads, read only by `experiments/wind_forecast_backtest.py`.
  Ticking **wind** and **college** (Dec 2, 2026) runs `--wind --cfb` and commits
  `data/cfb/cache/forecast_wind_history.csv`: the same columns for played college games with a
  closing total, not in a dome, since 2022, at the venue coordinates in the college games file,
  one call per game day for every venue that day; read only by
  `experiments/cfb_wind_forecast_backtest.py`. The Action checks out the branch it is started
  from (main for routine runs), so a test branch can fetch without touching main.
- **Wind logs (both boards): `data/wind_log.csv`, `data/cfb/wind_log.csv`.** Every forecast
  the board builds fetch, one row per game per fetch: `game_id, fetched` (UTC), `wind_mph,
  gust_mph, dir_deg` (direction the wind blows from), and on the NFL log `along_mph,
  cross_mph`. Append-only; the Actions write them. Rows logged before Oct 29, 2026 have
  only the speed (blank in the newer columns); read them with `weather.read_log`. The
  model uses only `wind_mph`; the gusts show in the game header.
- **Stadium orientation (NFL): `nflmodel/stadiums.py`.** `FIELDS` gives each current home
  field's long-axis bearing (0-179, 0 = north-south) with a `measured` or `approx` tag, and
  `PAST` the location and bearing of outdoor stadiums since 2014 that teams have left, by the
  games file's stadium name. `crosswind(team, mph, dir)` splits a wind into its along-field
  and crosswind parts. Keep the tag honest: `measured` only for a bearing known within about
  10 degrees (checked against a satellite view); `approx` otherwise.
- If a change touches what those Actions build or where it lands, check their steps and
  wording still match the site structure.

## Market data: props, market lines and college lines (moved from "How changes get made", I10, Dec 19, 2026)

- **Player props (NFL) and The Odds API** ([PROPS.md](PROPS.md)). The key is the
  `ODDS_API_KEY` repository secret; never print it or write it to a file. The account has
  5,000,000 credits a month from Nov 29, 2026 (the 5M plan; 20,000 a month before, with 100,000 for one month from Oct 30, 2026 for the backfills), shared with rhyman7/prop-ladder (about 200,000-450,000 a month), rhyman7/bb-value-board and the NFL dashboard. Live logging (DraftKings and FanDuel, ten markets plus
  the three yardage ladders, an open snapshot each day before the pricing window, one pricing snapshot, a
  refresh each later day before kickoff (Dec 3, 2026), and the closing snapshot) runs about 6,000 a month; every call's cost is in
  `data/props/api_usage.csv`. **An empty or failed odds answer alerts (fix C2, Dec 4, 2026):** a game that
  should have props and comes back empty is asked again once; still empty, or a failed call, or prices that
  match no board player, is written to `data/props/alerts.csv` (append-only) and fails the Player props run
  in its last step, after the log is committed (PROPS.md "Empty or failed answers alert"). A red Player
  props run therefore means look at its summary, not that nothing was saved. **Ask Ryan before** anything that would use most of the
  month's credits (a backfill), changes what the board shows, or can't be undone.
  `data/props/prop_log/` (the prop log: one file per week, see below), `prop_log_new.csv`, `prop_log_tags.csv` (the market-only tags,
  by `row_id`) and `prop_results.csv` are append-only: never edit or delete a row. **The prop log is
  weekly files (review item B1, Dec 18, 2026):** GitHub refuses a pushed file over 100 MB, and
  `prop_log.csv` was 49 MB and growing about 2 MB a day. Rows go to `data/props/prop_log/<UTC ISO week of
  the row's time>.csv` (e.g. `2026-W51.csv`), each with the log's fixed header. Rows are written in time
  order, so the files joined oldest first are the old single file byte for byte. Read the log only
  through `proplog.read_log()` (keyword arguments go to `pd.read_csv`), `proplog.log_text()` or
  `proplog.log_files()`, never `pd.read_csv` on a path. The old path no longer exists, so a script
  still pointing at it fails rather than reading part of the log (about 40 finished experiment scripts
  still name it; point one at `read_log()` before re-running it). The first Player props run after
  the merge split the old file once (`proplog.split_log_once`): it checks the weekly files join back to the old file
  exactly before deleting it, and changed no row. Every append prints a warning if its weekly file
  passes 80 MB (the largest so far, Dec 7-13, was 13 MB); `tests/test_props.py` fails if any file under
  `data/props/` passes 80 MB. `cfb_prop_log.csv` (14 MB), `prop_log_new.csv` and `prop_log_tags.csv` are
  far from the limit and stay single files. (Two sanctioned corrections: Nov 9, 2026, `scripts/regrade_kneels.py` moved 99 quarterback rushing rows to the official line, PROPS.md "Kneel-downs and rushing props"; and Dec 4, 2026 (fix B1), `scripts/regrade_no_snap.py` voids the 29 rows graded as zeros for 4 active players who took no snap at all, run once by `run_props.py grade` on its first run after the merge, done marker `data/props/regrade_no_snap.json`. An active player with no stats is void only with no snap of any kind in the snap counts; special-teams-only players stand, as at DraftKings and FanDuel: `proplog.no_stats_status`. Third, Dec 15, 2026 (open item A12, Ryan's OK): `scripts/regrade_wrong_week.py` regrades the 23 rows voided because the log carried the wrong week (Tutu Atwell 22 and Ronnie Rivers 1, 2026_12_GB_LA; none a flagged bet), run once by `run_props.py grade`, done marker `data/props/regrade_wrong_week.json`.) **The log's `week` is the game's (from Dec 15, 2026; `proplog.game_week`):** until then `run_props.py` stamped the board's week, so 6,803 rows priced before the board turned over carry the week before. Read a row's week from its `game_id` (`proplog.game_week`), never from the column, in anything that groups or looks up by week; the grader (`Settle.status`), `summarize` and the Props pages (`propboard.records`) do. Rushing yards and rush attempts settle with kneel-downs counted (`players_data.SETTLE`): `carries` and `rush_yds` in the box scores stay without them for the projections, and anything that settles a rushing prop adds `kneels` / `kneel_yds`. A quarterback's rush-attempts prop is also priced with his expected kneel-downs (`nflmodel/kneels.py`, `props.OFFICIAL_KEY`; PROPS.md): only that prop reads them. The kneels are fitted on the player table's starts but added to the **projections'** starters (`kneels.project(table, proj=pproj)`): the table's `att_share` is blank before kickoff, so reading the starter from it gave no upcoming quarterback any kneels from Nov 10 to Dec 14, 2026 (fix H13). `kneels.APPLY` switches the term; the whats_live flip zeroes it and keeps the width, so the reach check catches it if the kneels stop reaching the board. Don't add them to `carries_proj` or show them as his carries, and don't move rushing yards the same way (tested Nov 9, 2026: worse on every measure). A starting quarterback's carries and rushing yards are projected from his starts (`players.QB_RUSH`, PLAYERS.md "Quarterback rushing per start"); his passing already was. The log's
  header is fixed: `proplog._append` writes an existing file's own columns, so a new column
  needs a sibling file keyed by `row_id`, as the tags and the new projections have. `data/prop_params.json` is written only by `experiments/props_calibration.py` (and its `shade` key by `experiments/props_shade_fit.py`, the over-lean shade on the books' number, PROPS.md; refit at the January recheck only); refit
  it there (methods chosen on 2013-2018, holdout 2019 on, run once) rather than by hand. The
  production widths are fitted on seasons from `FIT_FROM` (2019, Oct 31, 2026: backs' outcomes
  changed then; PROPS.md "The low end, refitted on recent seasons"); `--production` refits only
  them and keeps the correction and correlations.
  **Same-game links, the quarterback piece (Dec 1, 2026, Ryan; provisional, January recheck).** The 72
  kinds of pair with a quarterback's rushing yards or passing TDs as a leg are fitted against the
  saved production model's own leg chances (`propsim.qb_piece_links`), not the tuning-season model's
  like the other 280 (`propsim.evaluate`): the old way put both quarterbacks' passing TDs at 0.55
  where history says 0.11-0.19. `props_calibration.py` lays them over the table whenever it writes
  the correlations (the full run and `--sim`); `--qb-links` refits only them. Don't hand-edit
  `meta.correlation.pairs`, and don't move the other kinds to this method without a test: on them it
  lost to the stored links (PROPS.md "Same-game links refit"). The college file
  (`data/cfb/prop_params.json`) carries its own copy of the NFL links and was **not** changed.
  Bet flags are off (`propmarket.FLAGS_ON = False`, Oct 2026): against real 2025 lines the
  model did worse than the books, and a market-anchored blend tested out of sample on 2025
  (Oct 30, 2026, `experiments/props_blend.py`) did not earn them back. Turning them back on
  needs an out-of-sample win over the books' prices with closing line value to match
  (PROPS.md) and Ryan's go-ahead.
- **Market lines (both boards): `data/market/`.** The **Market lines** Action
  (`.github/workflows/market.yml`) snapshots every upcoming NFL and college game's spread,
  total and moneyline at Pinnacle, DraftKings, FanDuel, BetMGM and Kalshi through The Odds
  API (`nflmodel/market.py`, `run_market.py snapshot`; 3 credits per league per snapshot, three
  a day plus hourly Sunday night to Tuesday, about 1,400 credits a month; plus, from Oct 31,
  2026, hourly game-day snapshots of the league playing: college Saturdays 13-23 UTC, NFL
  Sundays 13-20 UTC and Thursday nights 21-22 UTC, about 360 credits a month, each followed
  by a quick rebuild of that board dispatched from the Action, `actions: write`; from Nov 3,
  2026 any snapshot that sends a line-movement alert also rebuilds that league's board; from Nov 3,
  2026 the **Kickoff refresh** Action, `kickoff.yml` + `nflmodel/kickoff.py`, dispatches a
  `league`-scoped snapshot and that board's rebuild 35 and 20 minutes before each kickoff window,
  about 150 credits a week in a full week, retrying a failed run until 10 minutes past its time;
  after each window's 20-minute refresh it sends that window's Best bets card from
  `bestbets.csv` to ntfy and the week's `best-bets` issue (one per Tuesday-to-Monday week, the old
  one closed by the new week's first alert), nothing when the card is empty, at
  DraftKings, FanDuel and Kalshi only (`kickoff.MY_BOOKS`, which is `ledger.MY_BOOKS`; Kalshi added Nov 26, 2026 and shown at its price after the fee; a bet none of them qualifies is listed as NOT A BET; "qualifies" is the rule the stake uses, `kickoff.qualifies`: a price bet beats the sharp no-vig number by `PRICE_MIN`, an opener or wind bet staked from its bucket is +EV on the bucket's chance (`sheet.bucket_ev`), anything else is +EV on the model, review item I3, Dec 19, 2026, Ryan; before, every non-price bet was tested on the model's EV, so bucket bets read NOT A BET; each bet also carries its "bet to" line, below); it only
  dispatches existing workflows, reads and sends, and never changes the model) and commits only the
  rows that changed to `data/market/<league>_<YYYY-MM>.csv`. Append-only: never edit or delete
  a row. It shares the `board-commits` group. The board builds read these files and fall back
  to their usual lines when a game has no quotes; a failed snapshot never stops anything.
  **Backup for skipped runs (Nov 11, 2026):** GitHub often drops the three daily snapshots (02:05,
  14:05, 20:05 UTC; on Nov 11 the board was built on prices 8 hours old), so the **Watchdog**
  Action (`watchdog.yml`, `scripts/watchdog.py`, Nov 25, 2026; before that a Claude scheduled task,
  "Market lines backup") checks from 40 minutes after each one and starts one plain snapshot (no
  derivatives, no alternates, about 6 credits) unless a Market lines run created since the slot
  succeeded or one is queued or running. A failed run is retried, at most twice per slot. It
  starts nothing but this, the College availability check and, while the repository variable
  `PROPS_CLOSE_CLOCK` is `on`, the NFL closing prop snapshot (Player props with command `close`,
  from 30 to 8 minutes before each kickoff time on `docs/data.json`, waking 25 minutes before;
  `props.yml` then takes closes within 30 minutes of kickoff, not 4 hours; fix C1, Dec 4, 2026,
  PROPS.md), and the Player props daily run (`props.yml` with command `all`) from 40 minutes to 3
  hours after 12:47 UTC when GitHub skipped it (fix C3, Dec 4, 2026; `props.yml`'s `run-name` ends
  "(all)" or "(close)" so the two can be told apart: keep it), **Kickoff refresh** (fix A4, Dec 15,
  2026: GitHub started 1-3 of its 48 runs a day and 6 of 12 NFL kickoff windows Dec 1-15 had no run
  alive before them; when a kickoff on `docs/data.json` or `docs/cfb/data.json` is 5 hours to 40
  minutes away and no `kickoff.yml` run is queued, running or started in the last 10 minutes, it
  starts one, which plans the window's 35- and 20-minute refreshes itself; the chain wakes 75 and 45
  minutes before each kickoff of either league) and **College props** (fix A4; from 40 minutes to 3
  hours after 12:13 UTC daily with mode `day`, and after 16:13, 20:13 and 23:13 UTC on Saturdays with
  mode `kick`, the same rule as the daily Player props run; `CFB_PROPS_DAILY` / `CFB_PROPS_SAT` in the
  script must match `cfb-props.yml`'s cron), **Shadow columns** (Dec 23, 2026; see "Shadow columns"), the **QB starter check** (Dec 15, 2026: GitHub ran it about
  once a day but mostly 1-8 AM ET, and not at all on Dec 6 or 14; from 40 minutes to 3 hours after 17:00 UTC,
  Monday to Saturday, September to February, when no `qb-check.yml` run since 16:40 UTC is active or
  succeeded; a dispatched run skips the workflow's 18-hour gate, and the gate then stops the day's late
  scheduled run; free, no Odds API; `QB_SLOT` must match the workflow's later cron), and the two **board builds** (review item I8, Dec 19,
2026, Ryan's OK: Update board 11:17 UTC daily, Sep-Feb; Update college board 12:43 UTC daily plus 16:43 and
20:43 UTC Saturdays, Aug-Jan; `BOARD_BUILDS` must match the two crons). From 40 minutes to 3 hours after each
slot, if no run since 20 minutes before is queued, running or succeeded, it starts one; two real failures
and it is left alone, and a run replaced in the `board-commits` queue is started again. On the full-backtest
slot (the NFL board's Tuesday run, the college board's Monday 12:43 run) only a scheduled run or one whose
`run-name` ends "(backtest)" counts, and the run it starts has `backtest: true`; both workflows' `run-name`
adds "(backtest)" when that input is on: keep it. No football workflow starts on `workflow_run`, so the
  basketball gap where an Actions-token run raises no `workflow_run` event (bb-value-board fix H20)
  doesn't apply here. It edits nothing. **Prop coverage
  (fix C3):** `scripts/props_coverage.py` writes `docs/props/coverage.json` at the end of Player
  props, College props, Update board and Update college board: each board game's opening, pricing
  and closing prop snapshot times, the newest prop price, the board's build time and both weeks.
  Its `judge()` holds the rules; the status page (rhyman7.github.io/status/) repeats them in
  JavaScript, so change both together. The Watchdog reads the file and raises each new problem once
  (a missed NFL close while the closing clock is on, a game unpriced 3 hours after its daily run, the
  Props week off the board's 3 hours after a build; NFL Props exactly one week ahead is normal around a
  Monday night game, so that one waits until 24 hours after the last kickoff of the board's week,
  `week_off_due`, Dec 21, 2026): its last step fails, and the alert goes to the
  phone through ntfy (secret `NTFY_TOPIC`, review item B6, Dec 18, 2026; GitHub's failure email went
  to github-actions[bot], which starts every chained run, so it never reached Ryan). The chain
  carries on. With the closing clock on, the chain also wakes 10 minutes after each kickoff for
  this check. **Injury files (fix C7, Dec 4, 2026):** the Watchdog also reads the dashboards'
  published injury files (rhyman7.github.io/nfl/data/injuries.json, /cfb/data/injuries.json,
  /cfb/data/availability.json) and their Actions' last successful runs (public, no credits), and
  raises an alert when one goes longer than its limit without a refresh in a game week (a game on
  that league's board within 7 days either way): 24 hours for the NFL tags and the availability
  reports (those only Wednesday 00:00 to Sunday 06:00 ET), 26 for the once-a-day college tags (those only while the CFB
  dashboard's `weekGames` has a game still to play in the next 7 days, `TO_PLAY`, Dec 21, 2026: with none
  left the daily update has no team to read); then
  once more for each further day. `INJURY_FILES` holds the rules; the status page repeats them in
  JavaScript, so change both together. Same email route as the prop-coverage alerts.
  **Dashboards and results (Dec 7, 2026; the CFB dashboard went Dec 3-6 without a data refresh and
  college week 14 was still ungraded on Dec 7):** the Watchdog also raises an alert when a dashboard's
  `data/data.json` (written by its Claude daily update task) is over 54 hours old in a game week
  (`DASHBOARD_FILES`, the status page's red line), and when a game on a value board kicked off more
  than 48 hours ago but the board is graded only through an earlier date (`meta.games_through`;
  `RESULTS_LIMIT_H`), each once more per further day. Alerts only: a Claude task can't be restarted
  from an Action, and an ungraded week is usually the results source (nflverse, cfbfastR) not having
  published yet. The feed (`docs/feed/<league>.json`) now carries `games_through` and each game's
  kickoff (`ko`), which the status page's "Results graded" rows read. **Keeps failing
  (Dec 22, 2026; Project doc plan-silent-failure-alerts-2026-12-22):** the Watchdog also raises an alert when the
  last two finished runs of a workflow in `STREAKS` both failed and nothing has worked since (cancelled runs
  are ignored), and, August to December, when a sport's Prop Ladder prices have not been read for over 3
  hours (`sportOk` in its `docs/data.json`) or its last two finished refreshes both failed (second review F18,
  Dec 23, 2026: a Kalshi, Pinnacle or Fixed step can fail while the prices stay fresh); bb-value-board's Watchdog has January to June; each once more per
  further 24 hours. The rules are in `scripts/fail_streaks.py`, the same file in both board repos, so change
  both together; `tests/test_fail_streaks.py`. A workflow added to a schedule or chain goes into `STREAKS`. **The Watchdog
  keeps itself going:** each run ends by waiting until the next check is due, at most 1 hour (5 until
  Dec 22, 2026), and starting the next run, since a schedule can't fix a schedule that doesn't fire; a two-hourly cron only
  revives the chain. When the check itself fails and gives no wait (GitHub's checkout hung on Dec 26 and Dec 29, 2026), the next check
  starts 3 minutes later (20 until Dec 29, 2026, second review F6: the wait made a check miss the shadow build's start
  window before the Dec 28 Monday night game). To stop it, set the repository variable `WATCHDOG_CHAIN` to `off` (basketball's Watchdog
  will then say once a day that it has stopped). **Stopped or unpublished (second review F17 and F31, Dec 23, 2026;
  `quiet_alerts`):** it also raises an alert when basketball's Watchdog has had no run for 1.5 hours; when a board's
  live page is an older build than `main` for over an hour after the first build it missed; and when the shadow
  log has had nothing new for 36 hours while games are ahead. A new board page goes into `LIVE_FEEDS`. **Built
  without PFF (second review F49, Dec 29, 2026; `pff_alert`):** it also raises an alert when a board's latest finished build
  could not read the private PFF data, once and then daily (for about 4 days, `PFF_LOOK` builds). The download step has
  `continue-on-error`, so GitHub shows it as passed; both builds therefore run a step named "PFF data missing" only when it
  failed, and the Watchdog looks for that name (`PFF_STEP`). Keep the step and its name if the workflows change. If the
  three daily times or the report hours change, change `MARKET_SLOTS` / `availability_window`
  in the script (and `tests/test_watchdog.py`) with them. The closing-props times come from the
  board's kickoffs, so they need no change when the schedule does.
  Kalshi prices are the contract price; `odds.kalshi_effective_odds` adds the exchange fee
  (taker 7% x p x (1-p) per contract, maker 1.75%; the schedule and its date are cited in
  `odds.py`, check it each season) before any EV is computed. Every Kalshi quote on a side
  (main markets and derivatives, `bets.with_post_at`) carries `post_at` and `post_match`,
  the maker prices in cents (`odds.kalshi_post_at`), computed against the chance the stakes
  are sized from (`p_post` on each quote, `bets.stake_prob`: the model shrunk toward the sharp
  no-vig number by the haircut, so Pinnacle's own number on both boards while the haircut is
  capped at 0: college since Nov 1, NFL since Dec 9, 2026; the tooltip and the Manual say so, Dec 16); derivative quotes, which carry no `p_post`, use the model's chance. **On a bucket-staked bet** (review item B3, Dec 18, 2026, Ryan's option A) `sheet.bucket_post_at` rewrites the Kalshi quote's `post_at` and `post_match` after the bucket stakes are set, from the chance that stake is sized from (the sharp line's chance at the quote plus `bucket_lift`), and marks it `post_basis: "bucket"`; before, the ceiling used Pinnacle's chance alone and could sit below the price the card staked. Display only. **A bet held after that goes back** (Outstanding tracker L20, Jan 2, 2027): `sheet.plain_post_at`, run on both boards after `model_no_stake` and before the caps, gives any bet whose bucket stake was taken away again (`opener_hold`, `clv_guard`) the plain ceiling every other side has and drops `post_basis`. Held openers had kept the bucket one since Dec 19 (JAX -6.5 said 53c resting, 52c filling now; 50 and 48 were right). **Two ceilings (second review F15, Dec 29, 2026; Ryan's OK on the wording):** `odds.kalshi_post_at` also returns `take_at`, the highest cent still +EV for an order that fills at once (the 7% taker fee), on the same chance; it is never above `post_at` and is None when no cent is +EV that way. Paying the resting price as a taker loses (on Dec 29, 172 of 179 live ceilings were 1 or 2 cents lower as a taker). Every place that shows the ceiling says which order it means: the boards (`postText`: card, bet sheet, Every book, game panel, PDF sheet) read "Kalshi: resting order up to Xc, or Yc if it fills now", "Kalshi: pay no more than Xc, resting or filling now" when the two are equal, and "Kalshi: resting order only, up to Xc" when `take_at` is None; the card push (`cardpush._ceil`) and the Today page (`todayfeed` carries `take_at`; rhyman7.github.io `today/`) use the same words. `post_match` stays a resting-order figure. Data built before F15 has no `take_at` and keeps "pay no more than Xc". Display only: no stake, tier, record or alert trigger reads `take_at` (the push still fires on `post_at`). Until F15 the page showed them as "Kalshi: pay no
  more than Xc" (Dec 1, 2026; before that "Post on Kalshi at Xc"), worded as a ceiling, with a tooltip
  giving the maker-fill measurement: of 6,085 resting orders at this kind of price (Oct 30 to Nov 30,
  2026), about half filled for certain and those stood at about -1% to -3% by kickoff (Project doc
  `claude/kalshi-maker-fill-results-2026-12-01.md`). Wording only: the numbers are unchanged. The ledger still records a
  Kalshi bet at the taker price it was flagged at.
  **"Still a bet to" and price age (both boards, review item I3, Dec 19, 2026; Ryan approved the
  plan and mockup, Project doc `claude/plan-i3-bet-to-price-age-2026-12-19.md`).** After the caps,
  `sheet.bet_to` gives every staked bet (`taken_stake > 0`) a `bet_to`: `line`, the side's last
  half-point line at which it still meets its tier's line rule, moving against the bettor from the
  current anchor line with the model's number held at build time (wind: not yet priced, `WIND_MOVED`;
  opener: not yet taken, `MOVED` and the opener gap; None for price bets, derivatives, or no limit within
  `BET_TO_STEPS` half points); `books`, at DraftKings and FanDuel (`BET_TO_BOOKS`), the worst American
  price at that book's own line that still qualifies by the stake's own rule (price bets: beats the
  sharp no-vig number by `PRICE_MIN`; bucket-staked opener and wind bets: the sharp line's chance plus
  `bucket_lift` keeps the Kelly stake above 0; other staked bets: the model's `prob` is +EV), rounded so
  that price still qualifies; `basis`. Kalshi keeps `post_at` and gets no `bet_to` price. Display only:
  no stake, tier, ledger or record reads it. The page (`betToNode` in `site/template.html`) shows it under
  the book on the Best bets card, the Bet sheet's Where cell and a game's verdict, with "Prices checked
  H:MM ET · N h M min ago" from `meta.inputs.market` (amber past `STALE_H`; the "ago" is hidden in print
  and the PDF); the Top bet tile and the phone summary add the line ("bet to Under 39.5"). The kickoff
  alert adds a "bet to" line under each bet (`kickoff.bet_to_line`, with the prices' time).
  **Card-change push (both boards, review item N7, Dec 23, 2026).** After a board build pushes,
  `nflmodel/cardpush.py` compares it with the board it replaced (`$RUNNER_TEMP/before.json`) and sends one
  ntfy message per build (same `NTFY_TOPIC`) for card bets still to kick off: one that **left the card**
  (`bestbets.on_card`), with the new board's reason; one **back on the card** (second review F26, Dec 30, 2026,
  Ryan's OK), with its line and price now, when it left and the Kalshi ceiling; one still on the card whose DraftKings or FanDuel price
  went **past its "still a bet to" number** (it met `kickoff.qualifies` before and doesn't now); and one whose
  **Kalshi ceiling** (`post_at`) moved `CEILING_MOVE` (2) cents or more or is quoted at another line. Not
  sent: a bet joining the card for the first time, a changed stake or book, a one-cent ceiling move. It keeps no state, so each
  change is sent once. A return is a bet off the board just replaced that the Best Bets log (`bestbets.csv`)
  had on the card by then (`cardpush.earlier`); the exit row isn't the test, because a game that drops off the
  board for a build leaves none. Information only: nothing
  reads it, it can't see what Ryan has bet, and a failure never fails the build. Football only: the
  basketball boards have no staked card. Replayed over the builds of Dec 17-23, 2026: 27 NFL messages
  (2-9 a day) and 3 college.
  **Release-gate push (both boards, second review F21, Dec 30, 2026).** After a board build pushes,
  `nflmodel/gatepush.py` compares the state of every release rule in `meta` (`price_rule`, `opener_rule` per
  market, `deriv_rule`) and `muted_tiers` with the board it replaced, and sends one ntfy message (same
  `NTFY_TOPIC`) when a gate opens or shuts: the figure, the rule and what happens to the stakes. An opened
  opener-totals gate says it still stakes nothing (no approved size). A gate held because its record can't be
  read is called a fault. A rule only one of the two boards carries is not a change. Information only: it
  decides nothing, keeps no state and never fails a build. `--status` prints one line per gate, which the
  Weekly digest reads. A new release rule must be added to `gatepush.gates` (a test fails if a `<name>_rule`
  in `meta` isn't). Football only: the two NBA groups change a label, not a stake, and the digest reports them.
  **Derivatives (both boards, Oct 30, 2026):** the same Action fetches the derivative markets
  (`team_totals`, `spreads_h1`, `totals_h1`, `h2h_h1`; `nflmodel/derivs.py`) into the same
  files on the first run at or after 14:00 UTC on those days, scheduled or started by the
  Watchdog or Kickoff refresh, once a day per league (`--once-a-day`, `data/market/deriv_state.json`;
  Dec 17, 2026: tied to the 14:05 cron alone it never ran between Oct 30 and Dec 17, because
  GitHub rarely fires that run and the Watchdog's stand-in is a workflow_dispatch), one event at a
  time as the API serves them, under
  `market.DERIV_BUDGET` credits a run (NFL 70 on Thursday, Saturday and Sunday; college 160 on
  Friday, three markets): about 1,500 credits a month, so the whole market run stays under
  about 3,000. `run_market.py derivatives` runs it by hand (the workflow's `derivatives`
  input does both leagues).
  **Closing college team totals, record only (Dec 17, 2026; audit item U17, Ryan's Dec 15 yes):**
  at a college window's last Kickoff refresh (20 minutes before), Market lines runs with
  `tt_close` and `run_market.py ttclose` fetches the team-totals market once for every college
  game kicking off within 45 minutes that the main snapshot has quotes for. Books: Pinnacle,
  DraftKings, FanDuel and Kalshi. It costs 1 credit a game, about 820 a season (2026 board: 207
  in September, 280 in October, 270 in November).
  - Rows go to the append-only `data/market/tt_close/cfb_<season>.csv` (a January game is the
    previous season's), one fetch per game, with `minutes_before` and `shakedown`.
  - No board reads the file. It is the sample for a pre-set test of the underdog team-total skew;
    that rule is written before 2027 week 1.
  - Games before `market.TT_CLOSE_FROM` (Aug 1, 2027) are the 2026-27 bowl shakedown, marked
    `shakedown = 1`, and are never part of that test.
  **Derivatives are tracked at no stake (Dec 17, 2026, Ryan; plan
  `claude/plan-derivatives-logging-restore-2026-12-17.md`):** `sheet.DERIV_STAKE_RULE =
  "clv_release"`. A derivative side that beats Pinnacle's own derivative quote keeps its `price`
  tier but carries no stake (book, bucket or model). **First-half moneylines (Outstanding tracker L20,
  Jan 2, 2027):** when Pinnacle quotes one, `ev_line` and the chances come from its own no-vig
  moneyline (`derivs.own_ml`), with only the chance of a tie at the half from the first-half curve.
  Before, they came from the curve anchored to its first-half spread, so a price could be tagged as
  beating Pinnacle that Pinnacle's own moneyline beat (WAS, Jan 1: +2.2% shown, -1.1% right). The
  rows logged before that (`sheet.H1_ML_OWN_FROM`; ten of them flagged against Pinnacle, all NFL) keep
  what they were written with and never count toward the release below (Ryan, Jan 1, 2027).
  It is marked `price_hold`, `tracked` and
  `deriv_hold`, so the card says Track only and the kickoff alert leaves it out, and it is still
  written to the ledger as `price` at stake 0 (`sheet.deriv_hold`, both boards, `meta.deriv_rule`).
  Stakes come back automatically when the derivative price rows at his books
  (`price_release_stat(..., markets=DERIV_MARKETS)`, Pinnacle-anchored, game-clustered) show CLV
  above zero by 1 SE on 50+ graded bets, and go away again once it isn't (F22).
  Don't raise the budgets or add derivative days without checking
  `data/props/api_usage.csv` against the month's credits (5M plan since Nov 29, 2026, shared with Prop Ladder).
  **Counting credits (review item B7, Dec 18, 2026):** only this repo's calls write rows to
  `api_usage.csv`, so summing `cost` counts football alone (about a fifth of the account in
  December). The `remaining` column is the whole account's balance, which Prop Ladder,
  bb-value-board and the nfl dashboard share, so quote the account figure from
  `python scripts/credit_use.py` (by month, `--days N` by day, `--since YYYY-MM-DD`): the fall of
  the lowest balance seen, with football's row sum and "other repos" beside it. Prop Ladder and
  bb-value-board log their own runs since Dec 18 (`data/api_usage/` and `docs/lines/api_usage/`,
  one row per script run).
  **On the boards:** where Pinnacle quotes a game, its line and two-way prices are the anchor
  the projection is blended from (`slate.with_market`, both boards; the game's `anchor` says
  which) and the consensus line is only the fallback; a game Pinnacle quotes before the
  consensus has a line is on the board already. Every side carries each retail book's price at
  that book's own line (`bets.shop`: `books`, `best*`, and `beats_sharp` when a price beats the
  anchor's no-vig number with no model at all), the page shows the best book, and the archive
  grades each flagged bet's closing line value against Pinnacle's last quote before kickoff
  (`archive.closing_value`; `clv` and `beat_close` in each week's record). The Action also runs
  `run_market.py alerts` (Oct 31, 2026): every side the model is off the opener by the
  `sheet.MOVE_GAP` threshold, measured at Pinnacle's newest stored line (`sheet.line_moves`),
  is written to `docs/moves.json` and `docs/cfb/moves.json` (the boards' **Line movement**
  section reads them when their `board` stamp matches the published board, else the
  `slate.moves` the build wrote). Sides with a backtested edge (`sheet.bucket_record`: the
  opener report's highest threshold the opener gap clears, when its holdout ROI is positive)
  that are new or change status (Live, Partly gone, Missed) are alerts: appended to
  `data/market/gaps.csv`, the last status per side kept in `data/market/gaps_state.json`
  (both written only by the Action), pushed to the phone through ntfy when the `NTFY_TOPIC`
  secret is set, and posted to the open `opener-alerts` issue with an @-mention of the owner.
  **No stake, no green (second review F5, Dec 23, 2026, Ryan's OK).** On both football boards a green
  edge or tag, and any betting words, belong only to a side with a stake (`ON_CARD`). Line movement, the
  game cards and Best prices say "Tracked, no stake" (a release rule holds it), "No stake" or the stake
  (`noStakeWord`, `moveStake`); a game card leads with the game's staked bet, else the model's best side in
  plain text. Every alert line and the issue's Stake column say the same (`run_market.stake_word`), read from
  the board's final bets because `sheet.line_moves` runs before the holds. Pinned by `tests/test_no_stake_no_green.py`.
  `data/market/alerts.csv` is the old raw-model log, no longer written. Step guards in the
  workflow test `/tmp` files with the shell, never `hashFiles()` (which only sees the
  workspace).
- **CFBD lines (college board): the `CFBD_API_KEY` repository secret.** Optional. When it is
  set, the **Update college board** Action passes it to the build and `cfbmodel/cfbd.py`
  fetches CollegeFootballData.com's lines for the upcoming weeks; a game ESPN's scoreboard has
  not priced takes CFBD's consensus line, else DraftKings, else the first book listed, and its
  `line_source` says so ("CFBD DraftKings"). ESPN's price always comes first, the cfbfastR
  consensus stays the fallback, and without the key or on any failure nothing changes. Never
  print the key or write it to a file.
- **College lines are put on the frame's home team (Dec 3, 2026).** ESPN and CFBD lines carry their own
  home and away team ids, and `espn.orient` (used by `espn.apply` and `cfbd.apply`) compares them with
  the games frame: listed the other way round, the spread flips sign and the two sides' spread prices
  and moneylines swap; teams that match neither way are not used. At neutral sites the sources can
  name the other team home: on Dec 1, 2026 ESPN started listing Indiana home for the Big Ten
  Championship, the frame had UCLA, and the consensus line read UCLA -14 (`data/cfb/line_history.csv`
  keeps those rows; Pinnacle-anchored numbers were right). Pinned by `tests/test_cfb_lines_orient.py`.
- **Late college finals come from ESPN's scoreboard, for grading only (fix G3, Dec 11, 2026).** cfbfastR
  usually posts a final 8-16 h after kickoff, but took up to 96 h in week 10 and 134-159 h in week 14 of
  2026. `cfbmodel/espnfinal.fill`, called in `cfbmodel/pipeline.py` after the model has run, takes a
  board game with no cfbfastR final that kicked off 30+ h ago (`HOURS`; at most `MAX_DAYS` back) and,
  if ESPN's scoreboard marks it completed, fills its score (and half-time score) into a copy of the
  games frame, `graded_games`. Matched by `game_id` (ESPN's event id) and put on the frame's home team
  by team id; teams that match neither way are skipped. Only the records grade from `graded_games`:
  the ledger, Best Bets, the Recommended list, the archive and `meta.games_through`. **The model never
  sees ESPN's score** (ratings and player projections wait for cfbfastR), and **college props are not
  graded from it** (they need cfbfastR's player box score; ESPN's football box lists only players with
  a stat). Each game filled is logged once in `data/cfb/espn_finals.csv` (committed by
  `update-cfb.yml`; `meta.espn_finals` lists this build's). Once cfbfastR posts, its final is used;
  `espnfinal.check` compares the two, and a difference raises a GitHub warning and `meta.espn_mismatch`.
  Rows already graded on ESPN's score are **not** regraded automatically: that is a records change
  and needs Ryan's OK. Any failure leaves games ungraded, as before. Pinned by
  `tests/test_cfb_espn_finals.py`.

## Players, injuries and availability (moved from "How changes get made", I10, Dec 19, 2026)

- **Price touchdowns from `td_px`, never from `proj` (Outstanding tracker L19, Jan 2027).** Both boards write each
  player's `rec_td` and `rush_td` to three decimals in `td_px`; `propmarket.board_players` uses it, so Props, the
  outlook, Parlays and the shadow columns do too, and so does the quarterback "Rush TD" column. `proj` is rounded to
  one decimal for showing: 0.3 + 0.3 can be anything from 0.5 to 0.7 touchdowns. `td_any` was always unrounded.
- **College player projections, defense against each position.** `cfbmodel.players.walk_forward`
  ends with `nflmodel.dvp` applied to `players.DVP_PAIRS`, fitted on the seasons it projected
  before each one (it projects `DVP_FIT_SEASONS` seasons before `first_test` for that and drops
  them). The rating uses players who appeared (`active := appeared`), not the NFL's expected-and-
  active rule; keep that if the two modules are ever merged. The factor is `dvpf_<stat>` on the
  projection rows and `why.dvp[<stat>]` in the board JSON; the matchup tooltip row that shows
  it lives in `site/template.html` (shared with the NFL page, which has no `why.dvp` yet, so the
  row only renders on the college board).
- **PFF data (college and NFL) lives in the private repo rhyman7/pff-data, never here.** This repo is public
  and its root is the live site; PFF's data is licensed to Ryan's PFF Pro account. Don't commit PFF
  rows (or a file that reproduces them row by row) anywhere in this repo, and don't put them in
  `docs/`, an issue, a PDF or an alert. Test scores, fitted weights and projections computed from
  them are fine. `tests/test_pff_private.py` fails if PFF files are committed. Moved out on Nov 4,
  2026; the files remain in this repo's history from #190 (left as is).
  - NFL tables (Nov 5, 2026): pff-data's `nfl/` (`pff_data.load(table, seasons, league="nfl")`).
    The man/zone tables are read only by `experiments/coverage_scheme_test.py`; the board does not
    use them (tested, not kept: PLAYERS.md "Man and zone coverage").
  - **Used on the NFL board** (Nov 5, 2026): `nflmodel/pff_routes.py` adds route share (decayed,
    last game, trend) and targets per route to the New projections (`players_ml.ROUTE_F`, through
    `players_ml.add_features`; PLAYERS.md "PFF route share in the New projections"). The **Update
    board** Action checks out only `nfl/**/*_receiving_summary.csv.gz` into `.pff-data/`; a new
    workflow that builds the NFL board must add the same step. pff-data pulls that table daily at
    10:35 UTC, before Update board. Without the data `players_ml.feats_for` drops the route
    columns and the board is what it was before; the build log says "PFF route inputs: on/off".
    The route columns never go into the board JSON or any file under `docs/` or `data/`.
  - **Used in the college margin model** (Nov 6, 2026): `cfbmodel/pff_returning.py` matches this
    season's CFBD roster to last season's PFF college players (offense and defense summaries) and
    adds `d_pffret`, transfer-aware returning production (CFB_FEATURES.md). Update college board
    checks out `ncaa/**/*_defense_summary.csv.gz` for it; without the data `d_pffret` is 0. Only
    the team-level difference reaches the board, never a PFF grade.
  - **Used in the NFL game model** (Nov 5, 2026): `nflmodel/pff_qb.py` gives each quarterback a
    prior from his PFF pass grades (`passing_summary`, 2014 on), which the rating engine's
    EPA-per-dropback rating shrinks toward in place of the flat `QB_REPLACEMENT` (engine argument
    `qb_prior_model`; FEATURES.md "Quarterback value from PFF grades"). Update board checks out
    `nfl/**/*_passing_summary.csv.gz` too, and pff-data's daily NFL pull includes that table.
    Without the data the prior is −0.13 for everyone, exactly the old model; the build log says
    "quarterback prior: PFF grades" or "flat -0.13". Only the derived quarterback values (EPA
    scale) reach the board, never a PFF grade.
  - **NFL passing-yards projection** (Nov 13, 2026, provisional; January recheck): `nflmodel/pff_passing.py`
    adds the quarterback's PFF passing grade and the opponent's PFF coverage grade (`team_overview`) to
    the player table (`players.build`), used in `players.CAL_EXTRA["pass_yds"]` (FEATURES.md "The college
    PFF pairs on the NFL projections"). Update board checks out `nfl/**/*_team_overview.csv.gz` too.
    team_overview is **not** on pff-data's daily NFL pull unless it is added there: if it falls more than a
    week behind, the opponent coverage column is 0 for every row (the calibration refits without it) and
    the build log says so; if the passing table is stale, both columns are 0. Build log: "PFF passing
    inputs: ...". Never written to docs/ or data/.
  - Reading it: `cfbmodel/pff_data.py` (`pff_data.load(table, seasons)`) looks in `$PFF_DATA_DIR`,
    then `.pff-data/` (git-ignored), then `../pff-data`. An Action that needs it checks it out with
    the **PFF_DATA_TOKEN** secret (a fine-grained token: read-only Contents on rhyman7/pff-data
    only): `actions/checkout@v5` with `repository: rhyman7/pff-data`, `token:
    ${{ secrets.PFF_DATA_TOKEN }}`, `path: .pff-data`. Never `git add` that folder; the Update
    Actions add only named paths, keep it that way.
  - **Used on the college board** (Nov 4, 2026): `cfbmodel/pff_roles.py` adds route share and snap
    share to the player table (`players.build`) for the receiving calibration (`players.CAL_EXTRA`).
    From Nov 13, 2026 `cfbmodel/pff_skill.py` adds three more (yards per route run, the quarterback's
    passing grade, the opponent's coverage grade) to the passing and receiving calibration
    (provisional; January recheck). The **Update college board** Action checks out only the tables
    it needs (`receiving_summary`, `offense_summary`, `defense_summary`, `passing_summary`,
    `team_overview`) into `.pff-data/`: a new PFF input needs its table added there; every college rebuild (kickoff,
    line alerts) runs through that Action, so a new workflow that builds the college board must
    add the same step. With no data, or PFF more than a week behind the board's latest games,
    every PFF column is 0 and the board is what it was before. No PFF column goes into the board
    JSON, the card or any file under `docs/` or `data/`.
  - The pull (`pff_pull.py`, the **PFF pull** Action, the `PFF_API_KEY` secret) and its rules are
    in pff-data's CONVENTIONS.md. No PFF key is stored in this repo.
  - `scripts/pff_identify.py` (stamps season and week on hand exports from the website by matching
    box scores) writes into the pff-data checkout (`hand/`), never here.
- **Official availability reports (college board): `docs/cfb/availability.json`**, written only
  by the **College availability** Action (`cfb-availability.yml`, `cfbmodel/availability_log.py
  --conferences`, standard library only, no pip step; every two hours Wednesday to Friday,
  hourly on Saturdays). The four power conferences publish NFL-style availability reports for
  conference games (SEC, ACC, Big 12, Big Ten: Wednesday to Friday evenings and a Game Day report
  90 minutes to two hours before kickoff), the MAC for every game and the American for conference
  games (a Game Day report three hours out); players not listed are available. All six come
  through one vendor app (app.hdintelligence.com, public JSON; the MAC's "Miami" is renamed to the
  board's "Miami (OH)"). The Mountain West publishes its own on themw.com and isn't read; the
  Pac-12, Sun Belt and CUSA publish none (Nov 2026). **Postseason (fix G4, Dec 16, 2026):** the
  College Football Playoff's own reports (every Playoff team since 2025-26: initial report three
  days out at 8 PM ET, daily updates, a final report 90 minutes before kickoff) come from the same
  vendor calls with organization `CFP` and are read as conference `CFP`. Bowls outside the Playoff
  are reported only where a conference reports them (the MAC did for Buffalo on Dec 15, 2026, about
  60 minutes before kickoff; the American did not), so other bowl teams stay on Covers. **Timing:**
  besides the cron, the Watchdog starts this Action 85 and 55 minutes before every college board
  kickoff, any day, August to January (`watchdog.avail_kick_slot`), so Game Day and Playoff final
  reports reach the board before kickoff (Buffalo's, Dec 15, was first seen five and a half hours
  after it). The file holds each team's newest report
  while its game is still ahead: `{source, fetched, today, teams: {school: {conf, abbr, report
  (Initial | Update | Game Day), published, posted, game_date, game_time, opponent, players:
  [{name, pos, number, status, season_out}]}}}`, statuses in the conferences' own words,
  "Exempt" rows (deep-roster players exempt from reporting) left out. **The board build uses it
  over Covers** (`cfbmodel/designations.load`, from Nov 9, 2026): for every team in it, the
  report's designations replace the team's Covers rows (a Covers row that says out for the season
  stays unless the report lists him; a live report listing nobody means everyone is available),
  mapped Out O, Doubtful D, Questionable Q, Probable P, Game Time Decision Q, Out (1st Half) P,
  with `src` the conference; the Teammates-out box names the source. **Questionable and Game Time
  Decision on an official report** (not Covers') are shaded by the chance to play
  (`designations.PLAY_CHANCE`: Questionable 0.66, Game Time Decision 0.64; Nov 9, 2026 test, kept,
  Project doc `claude/questionable-gtd-test-results-2026-11-09.md`): `players.shade_for_availability`
  keeps that share of his receptions, receiving yards, carries and rushing yards and gives the rest
  to undesignated teammates in proportion; passing and touchdowns stay as projected given he plays.
  His board entry carries `play_chance` and `proj_played` (full projection given he plays), a
  teammate's `avail_plus` (what he gained). **College props price from `proj_played`**
  (`cfbpropboard.with_target_share`; a prop is void if he sits). Refit the chances at the January
  recheck, not mid-season. The file is ignored once
  `fetched` is more than 5 days old. When the reports in it change (not just its stamps), the
  Action starts a quick **Update college board** run so Game Day reports reach the projections
  before kickoff (Ryan's call, Nov 9, 2026); it skips that on Saturdays 13:00-23:59 UTC, when the
  Market lines Action already rebuilds the college board hourly, and when an Update college board
  run is already queued or running. Don't edit it by hand. The CFB dashboard (rhyman7/cfb) reads
  the same vendor app into its own `data/availability.json` with the same rules.
- **College availability history: `data/cfb/availability/<season>/`**, written by the same
  Action: `conf_log.csv` and `conf_archive.json` (every version of every conference report,
  season to date), `covers_log.csv` (every change in the Covers.com designations the board used)
  and ESPN's college injury feed (`latest.json`, `log.csv`; empty for college on the Nov 3, 2026
  dry runs, kept in case it fills). History for the recheck of kickoff-time availability against
  the 2026 live prop log; `experiments/availability_grade.py` grades the archived designations
  against who played (PFF snaps where the private data is checked out, else box-score stats); the
  manual **Availability grade** Action (`availability-grade.yml`) runs it with PFF and prints
  aggregate tables only (no artifact, no commit). Its `--out` row file is never committed when PFF
  was used. Don't edit these files by hand. The box-score absence features stay in
  `cfbmodel/availability.py`; the two modules are unrelated.
- **CFBD player data: `data/cfb/cfbd/`** (`recruits_`, `portal_`, `returning_`, `roster_<season>.csv`),
  written by the manual **CFBD player data** Action (`cfbmodel/cfbd_pull.py`, `CFBD_API_KEY`).
  Inputs to experiments only (role prior, Nov 3, 2026: not kept); the board does not read them.
- **Starter conflicts (Dec 10, 2026; `claude/plan-nfl-qb-starter-conflict-2026-12-10.md`).** Two things are
  raised and neither changes who the board starts. (1) **The books against the board:** a quarterback with
  a DraftKings or FanDuel passing-yards main line whom the board gives no passes gets the reason `starter`
  on every one of his prop rows (`propmarket.starter_conflict`, a line in the build log). The Props section
  hides his props and says "Starter unclear: the books have passing lines for X (TEAM), and the board has Y
  starting" in its own strip above the table (`#props-alert`, `.props-alert`; moved out of the footnote on
  Dec 10, 2026, Ryan approved the mockup; hidden when there is no conflict); his rows are left out of the Props record, calibration and line moves (`propboard.summary`) and of the Parlays legs (fix H12, Dec 15, 2026). The prop log
  still stores the numbers, so a test that reads it should drop rows whose `why_not` has `starter`. (2) **The
  board against itself:** the QB check (`qbcheck.own_conflicts`) lists teams where the game card's
  quarterback is not the one the player projections give the passes to; with (1) it goes into
  `data/qb_check/latest.json` (`own`, `books`), the check's log and its issue text. **To the phone, once
  each (Dec 10, 2026, Ryan's choice):** the QB check keeps the conflicts it has already seen in
  `latest.json` (`conflict_key`) and sends the ones it sees for the first time through ntfy (`conflict_new`,
  `qbcheck.push_text`, the "Push new starter conflicts to the phone" step of `qb-check.yml`; the
  `NTFY_TOPIC` secret, the same topic as the line-movement alerts). A conflict that goes away and comes
  back is sent again. The push changes no override and nothing on the board. A `starter` row in
  `data/overrides.csv` settles either. Not a model change: no row in `data/whats_live.json`.
- **Hand overrides (NFL board): `data/overrides.csv`.** One row per player per game:
  `starter` sets that game's starting quarterback for the game model and makes him the
  quarterback who takes the team's passes in the player projections (whoever started the
  team's last game, and whatever the injury report says), `out` takes a player out of the
  player projections. A `starter` row also sets his roster status to active for that game and
  shows its `status` column (e.g. Questionable) as his label, so a quarterback just activated
  from injured reserve isn't shown on it, and the out-players safety test passes (Dec 19, 2026). **An `out` row for a core offensive lineman also reaches the game model**
  (Nov 11, 2026; `injuries.override_keys`, `load_injuries(overrides=)`): he counts as unavailable
  in `d_chg_ol` for that game, as a game-day inactive does in the seasons the model is fitted on.
  Until then the live board only knew Out / Doubtful and the reserve lists, so news after Friday's
  report (a Questionable lineman ruled out, the inactives 90 minutes before kickoff) never reached
  it. Offensive line only: the other position groups feed the shadow test, whose inputs are fixed.
  The fit is unchanged (played games are never touched), so this is a data input, not a model
  change. Each build writes `data/cache/ol_core_<season>.csv`: the five linemen the model counts
  for each team's next game (`name` as the snap counts spell it, `player_id`, `share`, `out`,
  `reason`). A lineman row must use that file's `name`, since the match is by name.
  **Offensive-line names are matched loosely across the source files** (Nov 11, 2026, Ryan's call
  after a flat pre-set test; `injuries.alias_map`, FEATURES.md "Offensive-line input: linemen the
  name match loses"): a lineman the snap counts, roster and report spell differently (a dropped
  "Jr.", "DJ" for "Delmar") used to count as missing every week. A data correction, not a model
  gain (decision 0.2, Dec 4, 2026): it stays on and is not rechecked as a model change. The other position
  groups still use the exact match (`ALIAS_GROUPS`); widening it changes the player projections'
  and the shadow test's inputs and needs its own test with a props check.
  **Late news rows are entered by four Claude scheduled tasks** ("NFL late availability": Saturday
  6:40 pm, Sunday 9:40 and 11:40 am, Sunday 3:05 and 7:05 pm, Monday and Thursday 7:05 pm ET), which
  read the official inactives, team announcements and reports by Adam Schefter, Ian Rapoport or Tom
  Pelissero, add `out` / `starter` rows marked "(auto, news)" through a pull request they merge,
  and start Update board. Their wording is `scripts/tasks/nfl_late_availability.md`; they touch
  nothing but this file, except (Dec 6, 2026) the `gameday` list of `data/injury_overrides.json` in
  rhyman7/nfl: once a game's official inactives are out they mark each player the NFL dashboard tags
  Questionable or Doubtful as Active (tag dropped) or Inactive (tag shown as O), merge that PR and
  start Fetch injuries there. All four tasks read the file; none carries its own copy. Kickoffs those times miss get a one-time run of the same wording about 75
  minutes before kickoff (Nov 12, 2026: ten for the rest of the 2026 regular season: Munich,
  Thanksgiving eve and day, the Friday after, Saturday Dec 19, Christmas; the list is in the Project
  doc `claude/late-availability-task-prompt-2026-11-11.md`). Week 18's
  Saturday 1:00 and 4:30 pm games and the seven playoff kickoffs the four miss got theirs on Dec 23, 2026
  (second review F3); the playoff times are estimates, so those runs start 30 minutes early and wait for the
  inactives. Check them against the league's times each week in January (same Project doc). Use `out`
  only for confirmed news the nflverse schedule or the
  official injury report hasn't picked up yet, and put the source and date in `source`. Rows
  only touch games not yet played, so they lapse by themselves; delete stale rows when you
  see them. Hand edits go through a PR like any other change; after merging, run **Update
  board** so the board picks them up. One Action writes this file: the **QB starter check**
  (`qb-check.yml`, `nflmodel/qbcheck.py`; Mon-Sat, scheduled for noon ET; any scheduled run goes
  ahead when the last check is 18 hours old or more, since GitHub often starts scheduled runs many
  hours late: until Dec 11, 2026 the gate wanted "noon ET or later", runs that started after
  midnight were skipped, and no check ran Dec 9-11) commits nfelo's pick as a `starter` row marked
  "(auto, qbcheck)" where nfelo and the board disagree, then starts Update board. It never
  replaces a hand-entered starter row and never starts a quarterback with an `out` row for
  that game, so when nfelo's list is behind the news, a hand `starter` row (or `out` row) wins.
  It commits `data/qb_check/` and `data/overrides.csv` straight to `main`.
- **Covers.com designations (college board): `docs/cfb/designations.json`.** The source for
  teams without a live official report (above). The daily college
  check task writes it from Covers.com's NCAAF injury page
  (https://www.covers.com/sport/football/ncaaf/injuries) and merges it through a PR like any
  other change, then starts **Update college board** so the board uses it; the Actions never
  write it. Only the college page requests it (`DZ_FILE`, set true by `make_cfb_template.py`; review item B16,
  Dec 19, 2026: the NFL page used to request it and get a 404). Shape: `{source, url, checked: "YYYY-MM-DD", players: [{team, name, pos, d,
  injury, updated, season}]}`: `team` is the board abbreviation, `name` the board's name for
  quarterbacks, backs and receivers (Covers' own, e.g. "J. Smith", for linemen and defense),
  `d` one of O, D, Q, P, `season` true when he is out for the season. What it does
  (`cfbmodel/designations.py`, upcoming games only): Out and Doubtful players get no
  projection and their usage goes to teammates, a starting quarterback out is replaced by
  the next one in the game model, and all of them are listed under "Out" on the team card;
  Questionable and Probable are only shown as a superscript after the name; linemen and
  defenders change no numbers. Each designation covers only the team's next game (every
  game if `season`), and the pipeline writes it into that game's player status, so the
  superscript shows on that week's row only. A designation the player has played through (a game for his team after its `updated` date) is ignored, since Covers keeps old entries; a newer one, posted after that game, stands. The page and the pipeline ignore the file once `checked` is
  more than 3 days old, and `tests/test_cfb.py` checks it. Ryan approved this one exception
  to "model inputs belong to the Model project" (Oct 21, 2026). The NFL board shows the same
  superscript from its own official-report status.
- **NFL Questionable players: `proj` is what he does if he plays**, and everything that prices
  (props, parlays, best bets, alternates, outlook) reads `proj`. Since Nov 9, 2026 the board also
  gives each RB/WR/TE on this week's report as Questionable a display-only `proj_ev` and
  `play_chance` (`nflmodel/qshade.py`, constants in `data/questionable_shade.json`, written only
  by `experiments/nfl_questionable_test.py --shade --write-constants` at the January recheck):
  receptions, receiving yards, carries and rushing yards x (1 − λ(1 − chance)). The page swaps it
  in for display (`adoptNew` in site/template.html keeps `proj_played`); teammates don't change.
  Never write the shaded numbers into `proj`, and key the shade to this week's report
  (`report_lvl`), not the roster listing's game status, which carries last week's until the new
  report. The board's Questionable / Probable superscript is kept only when this week's report
  says so (`players.this_week`, Nov 9, 2026); Out and Doubtful stay as listed, since the
  projections treat those players as out until the new report.
  PLAYERS.md "Questionable players: a shade on top of the clean multiplier".
- **Questionable starting quarterback flag (NFL, Nov 9, 2026; `qshade.qb_flags`).** When the game
  model's quarterback (`away_qb` / `home_qb`) is on this week's report as Questionable after a
  limited or no Friday practice, the game gets `qb_flag`: a "QB questionable" tag on its tile and
  a warning in the game page's Quarterbacks section. It changes no number and is not a bet rule;
  the daily QB check switching the starter clears it. Rates (2016-2026, the starter from the
  team's last game listed Questionable): started 91% after a full practice (no flag), 54% limited,
  43% none.
  The Questionable multiplier (`players_ml.questionable`) is fitted only on earlier Questionable
  players who got on the field: the pipeline passes `snaps=R["snaps"]`. Don't fit it, or anything
  else about who played, on roster status "ACT" alone: before 2019 the weekly rosters don't mark
  game-day inactives, so 19-24% of "active" skill-player rows then had no snap. Any NFL player test
  that asks about players who might sit must project without the inactive list (the usual backtest
  knows it from 2019; `experiments/nfl_questionable_test.py` shows how).
- **Quick and backtest NFL builds give the same player board (fix T4, Dec 15, 2026).** The boosted
  step (`players_ml.walk_forward`) runs from `pipeline.boosted_first()` = `C.HOLDOUT_FROM` on every
  build, not only when the backtest input is ticked. DvP (`dvp.fit(ml, ..., range(HOLDOUT_FROM,
  season))`) and the Questionable multiplier are fitted on that frame's earlier seasons, so before
  this fix the Tuesday build fitted them on the boosted projections and every other build on the
  linear ones (week 15: 438 of 4,087 player numbers and 74 of 1,589 logged prop lines moved by
  more than 1 point between the two; `claude/t4-tuesday-vs-quick-builds-results-2026-12-15.md`).
  It adds about 90 seconds to a quick build. Don't make anything a build fits depend on
  `with_backtest`; the backtest input only adds measurements. Pinned by
  `tests/test_pipeline_boosted_first.py`.
- **Starting quarterbacks (college board): the CFB dashboard's weekly list.** Each build
  downloads `overrides/qb_starters.json` from rhyman7/cfb (the CFB dashboard's daily task
  checks every FBS team's expected starter on every run) and keeps a copy in
  `docs/cfb/starters.json`; if the download fails, the saved copy is used. What it does
  (`cfbmodel/starters.py`, upcoming games only): when a team's next game is in the list's
  week, the listed quarterback starts that game and the team's later games this season in
  the game model, takes the team's passes in the player projections, and the team's other
  quarterbacks get no designed runs. A listed quarterback with no pass this season counts as
  replacement level only when the list marks the change confirmed or reported. Injury
  designations are applied after it, so a listed starter who is Out or Doubtful is still
  replaced. A list for another season or week changes nothing; `tests/test_cfb.py` checks
  the rules and the saved copy. In the postseason the list's week is 20 and the games frame's raw
  week is 1: `resolve` compares the list with `config.board_week` (fix, Dec 22, 2026; until then the
  list was skipped for every bowl and playoff game). Ryan approved this second exception to "model inputs belong
  to the Model project" (Oct 22, 2026). Don't edit the copy by hand: fix the list in
  rhyman7/cfb and re-run **Update college board**. The daily value-board check may make that
  fix itself (Ryan's call, Oct 24, 2026): when news confirms that a team's listed starter is out
  or a different starter is named for a game in the next 3 days, it changes only that team's
  entry in rhyman7/cfb's `overrides/qb_starters.json` through a PR there, then re-runs
  **Update college board**. Its task prompt has the rules.

## Stakes and the bet sheet (moved from "How changes get made", I10, Dec 19, 2026)

- **No stake outside the price, opener and wind tiers (Nov 26, 2026; Ryan's call).** A model-tier or
  untiered side used to pick up a small stake whenever one book's line or price beat the number
  stakes are sized from (the market's own, where the haircut is 0): an edge under the price tier's
  1% bar. `sheet.model_no_stake` (run after the bucket stakes and the CLV guard, before
  `cap_week`) sets those stakes to 0 on the bet and on every book quote, on both boards. A
  model-tier side that had one is marked `tracked` and `ledger.flagged` still records it, at no
  stake, so the Live record's "Model edges" line goes on: on Nov 26 it was 50-35 on the college
  board with closing line value +1.5% ± 0.9% (85 graded) and 6-6 on the NFL board. Making that
  kind a staked bet would be a new bet type and goes through the pre-set test rule. The Closing
  line value table says "Recorded, never staked" for it. Rows already in the ledger keep the
  stake they were written with. Derivative sides with no tier are cleared the same way since
  Jan 2, 2027 (Outstanding tracker L20), without a `tracked` mark: the boost box had said "the
  card's stake applies" on them.
- **NFL win chance, version C (Dec 3, 2026; Ryan's call on a trade-off). Switched off Dec 4, 2026
  (decision 0.2, fix D4; `NFL_WIN_ADJ = False`, waiting in `data/whats_live.json`).** With
  `config.NFL_WIN_ADJ` on, `bets.curves(source="proj")` refits the board's home win chance (ties set
  aside) with the market's power no-vig chance in log-odds, `logit p = a + b·logit(fair_ml) +
  c·logit(board)`, using `config.WIN_ADJ_WEIGHTS[season]`, which `bets.fit_distribution` puts on the
  NFL `dist` as `win_adj`. Each season's weights are fitted on 2010 through the season before, so
  the backtest stays walk-forward; a season not in the table uses the latest earlier one until the
  refit, which is done once a season before Week 1 (the recipe is in the config comment). It skips
  final-week games, games with no moneyline, the `model` and `line` sources, and college (the
  college `dist` never carries `win_adj`). **The edge haircut is measured on the moneylines priced
  without it** (`backtest.pre_win_adj`), because C's smaller moneyline claims would otherwise
  raise the NFL factor (0.09 → 0.31 on the Dec 3 cache) and with it every NFL stake the factor
  sizes. Changing that is Ryan's call. Tests and research scripts that need "the board before C"
  drop `win_adj` from the dist (`experiments/nfl_ml_logodds_test.py`) or set `NFL_WIN_ADJ = False`.
- **Stakes (both boards).** Quarter Kelly, capped at 3% a bet, 5% a game, all sides
  together (`config.MAX_GAME_STAKE`, `sheet.cap_games`: every stake in the game, bucket stakes
  included, is scaled down by one factor), and 10% a week, everything the sheet flags that week together
  (`config.MAX_WEEK_STAKE`, `sheet.cap_week` after the bucket stakes and before the ledger;
  `meta.week_cap` per week, `week_scale` per game; the sheet note says when it bit). **Stake order
  (fix H8b, Dec 14, 2026; review F-22's latent item):** the slate build sizes stakes; then
  `bucket_stakes`, `clv_guard`, `opener_hold` (NFL, I1), `price_hold` (college), `no_book_no_stake`, `model_no_stake`, `plain_post_at` (ceilings only); then
  the game cap (`sheet.cap_games`, on `taken_stake`, so bucket stakes count); then `cap_week`; then
  the ledger. Before, `slate.cap_game` ran inside the slate build, before the bucket stakes existed
  and before stakes later set to 0 were removed. 0 games affected live or in the 2026 archive (143
  NFL, 817 college). `tests/test_sheet.py`. **A small stake no longer blocks the
  bucket's (second review F43, Master M25; Ryan's option B, Dec 30, 2026, `claude/fix-decisions.md`):**
  on a wind or opener bet `bucket_stakes` keeps the larger of the side's own stake (a book price a
  little better than the sharp line) and the bucket stake, never the sum. When the bucket's is larger
  the side's own stakes are set to 0, so every reader sees an ordinary bucket bet. NFL openers are
  still held at no stake (I1) and follow the rule if their gate opens. It comes back to Ryan if that
  kind's CLV averages below zero on 50+ graded bets. With `config.EDGE_HAIRCUT` on, the stake is sized from the model
  probability shrunk toward the market's by the share of claimed edge that has shown up in
  the last eight seasons' graded bets (`backtest.edge_haircut`, `meta.haircut`); the EV and
  probabilities shown are never shrunk. On the NFL board that share is 0 as of Oct 29, 2026,
  so no NFL stake is sized until it moves (FEATURES.md, "Edge tests, late October 2026");
  later refits measured 0.10 ± 0.27, so since Dec 9, 2026 the NFL factor is capped at 0
  (`nflmodel/config.HAIRCUT_CAP`, Ryan's call, as `cfbmodel/config.HAIRCUT_CAP` does for college):
  the measured share is still in `meta.haircut`, `meta.haircut_factor` is the capped one and
  `meta.haircut_note` gives the page its sentence. Lifting the cap is Ryan's call;
  turning the switch off is Ryan's call. **The haircut fails closed** (`pipeline.haircut_factor`):
  it is only measured on a full-backtest run, and a quick refresh with no measured factor on
  hand (the first refresh after a change, or a lost `meta.haircut`) sizes no model stake at
  all rather than every stake at the full claimed edge. After merging anything that touches
  the graded bets, run **Update board** and **Update college board** with the backtest
  input ticked so the factor is measured again. A price bet (below) is sized against the
  sharp line, so it carries a stake whatever the factor; opener and wind bets
  get a `bucket_stake` from their bucket's own record
  (`sheet.bucket_stakes`: quarter Kelly on Pinnacle's chance for the side at the book's own
  line and price, from `ev_line`, plus the bucket's edge over a fair line, its win rate
  shrunk halfway to break-even less 0.5; the book is the one with the best `ev_line`, written
  as `bucket_book`, and the ledger records the bet there; once the line has moved toward an
  opener bet the rate is the bucket's `close_win_pct`).
- **The bet sheet (both boards): `nflmodel/sheet.py`.** Every bet on a game entry carries
  `tier`, `gap`, `opener_gap`, `opener_src`, `move` and `why` (the docstring has the rules).
  The tiers are what the page's Bet sheet groups by: `price` (a retail price beats
  Pinnacle's no-vig number by `PRICE_MIN`, 1%, with no model; only for prices from −400 to
  +400, see the price band below), `opener` (the model 2+ points
  off the opener, 3+ in college and on totals), `wind` (NFL only: an under in 10-19 mph), and
  `model` (anything else +EV on a spread or total). **Moneylines are never a bet outside the
  price tier**: on the graded bets since the holdout seasons they have lost at every claimed
  edge. **The price band** (`nflmodel/bets.FLAG_ODDS = (-400, 400)`, both boards, written down
  Dec 21, 2026; the value itself is older): a quote's `ev_line` (its edge against the sharp
  book's own no-vig number) is set only for prices from −400 to +400. A longer price never
  gets `beats_sharp`, so it can't be a `price` bet, can't be the price bucket's book and isn't
  counted in the "Beat Pinnacle" tile, even when its model edge (`ev_rec`) is positive. It is a
  rule about which bets are flagged, so it changes only by Ryan's dated decision in
  `claude/fix-decisions.md`. It is looked at again after the Jan 12, 2027 NFL moneyline
  +300 cap test (`claude/plan-nfl-moneyline-longshot-cap-test-2026-12-03.md`).
  **College spreads are never the opener tier** (they lost against the opener on the
  holdout seasons below 5 points; college totals are). **The opener tier is judged at the
  current line** (Oct 31, 2026): a side stays in it while the line has moved no more than
  `sheet.MOVED` (half a point) toward it, or the gap at the current line still clears the
  threshold; once the market has taken it, it drops to the model tier with `missed: True`
  and the page says "Missed". A wind under drops the same way once the total has fallen
  `sheet.WIND_MOVED` (1.5) since the open, and wind unders say "Bet now". The opener is the
  data's opener first (nfelo, cfbfastR: the number the bucket was backtested on), else
  Pinnacle's first stored quote when the market log caught the open (its first snapshot no
  later than the day the board first saw the game), else the board's first line. Each game also carries `kickoff` (UTC), `sharp_path`
  (Pinnacle's spread and total by snapshot, `market.path`), and `alts`/`teasers`
  (`nflmodel/alts.py`: P(cover) at every half point within 7 of the line and with 6 or 7
  points added, on the market curve and the projection) and `derivs` (`nflmodel/derivs.py`:
  every book's team totals and first-half lines priced off the curves, bet-shaped records
  with `deriv: true`; a retail price that beats Pinnacle's own derivative quote by
  `PRICE_MIN` is a `price` tier bet, nothing else in them is a bet, and the page lists them
  in the game's Derivatives table); `meta.inputs` says when the board,
  the book prices, the injury report (NFL) and the designations (college) were last read.
  `meta.half` is the first-half curve's fit (`derivs.fit_half`, on the half-time scores in
  `data/cache/half_scores_<season>.csv` and `data/cfb/cache/half_scores_<season>.csv`, which
  the data loaders write and the Actions commit with the rest of the cache).
  The page's timing verdicts (bet now / no timing call / wait or size down) are in `timing()` in
  `site/template.html`; keep them consistent with the sheet's wording if either changes. No verdict
  comes from the side alone (review item B2, Dec 18, 2026, Ryan's OK): favorites and overs more
  than 36 hours out, and underdogs and unders more than 24 hours out, say "No timing call" (plain,
  neither green nor amber). Until then they said "Bet now" and "Can wait", an untested claim that
  the Nov 30 test (`claude/dog-timing-test-results-2026-11-30.md`) found backwards on spreads.
  A timing verdict comes back only from a pre-set test (review item N1).

- **Stakes also read in $10 units (review item I19, Dec 22, 2026; Ryan chose option A).** `unitsText` in
  `site/template.html` (`UNIT = 10`) gives the same stake in units to a tenth, from the Bankroll box:
  "$13 (1.3%), 1.3 units" in the tables (`stakeText`), on its own line under the stake on the Best bets
  card and PDF (a longer cell squeezes the Why column), "$13 1.3 units · 1.3%" on the
  bet cards (`egStake`), and in the top tile and the game page's verdict. Under 0.05 of a unit reads "under
  0.1 units". **Never round it to a whole unit:** a rounded stake would be a staking rule, which takes Ryan's
  dated decision. The kickoff alert still gives the stake as a percentage (it can't see the Bankroll box).
  Football only: the basketball boards show no stakes. `tests/test_stake_units.py`.

## Game-model inputs, pulled lines and the college postseason (moved from "How changes get made", I10, Dec 19, 2026)

- **College game-model inputs (`cfbmodel/extra.py`, from Nov 4, 2026).** `data/cfb/cache/`
  holds, per season, `play_extra_<s>.csv` and `drive_raw_<s>.csv` (written by `data.load_season`
  from the same play-by-play download as `team_games`) and `def_missing_<s>.csv` (from the
  cfbfastR box scores); the Update college board Action refreshes the current season's with the
  rest of the cache. `data/cfb/coach_changes.csv` is **hand-kept**: every FBS head-coaching
  change with its date (team as the games file names it, `COACH_ALIAS` in `extra.py` for the
  few that differ). When a head coach is fired, resigns or an interim is named during the
  season, add the row in a PR the same week; the mid-season-change feature reads it, and no
  scheduled task writes it. Offseason hires can wait for the season's first rows.
- **A pulled line is not a quote (both boards, Dec 3, 2026; Ryan approved the plan, choice A).**
  `market.store` writes a quote only when it changes, so a book that took a game off its board
  left no trace and its last stored quote was used for ever (the outside review's F-19).
  `data/market/presence_<league>.csv` (`market.store_presence`, written by `market.snapshot`
  before the quotes are stored; append-only, committed with the rest of `data/market` by the
  Market lines Action; no extra API calls) holds one row per event, book and main market
  (`h2h`, `spreads`, `totals`) each time its state changes: `present` 1 when the book shows the
  market, 0 when the game is still listed but the book does not show it. A key whose last row
  is 0 (`market.pulled`) is dropped by `market.drop_pulled`: in `quotes_for` (the boards, the
  kickoff and line-move alerts; with Pinnacle gone the game falls back to the consensus anchor,
  so it can carry no price bet) and in `_closing` as of each game's kickoff (the close then
  comes from `CLOSE_FALLBACK`, DraftKings then FanDuel; no closing line value when all are
  gone). One snapshot without the book is enough (`PULL_AFTER`). A key with no row yet counts
  as present, so nothing changed before the log's first entry and no earlier game is regraded;
  the history backfill's closing snapshots show no book had pulled a game at the close from
  Oct 31 to Dec 2, 2026 (60 NFL, 319 college games). A game the API stops listing is never
  marked. Derivative and alternate snapshots are fetched for some games only and are not in
  the log. `quotes_at` (Pinnacle moved our way, display only) does not read it.
  `tests/test_market.py` holds it.
- **College postseason week (fix H1, Dec 13, 2026).** Bowls and playoff games are week
  `config.POSTSEASON_WEEK` (20) everywhere the week is shown or keyed: the board's `week` and
  `id` (`board.board_key`: `2026_20_CIN_ALA`), the archive file (`2026_w20.json`), Recommended
  (so `cfb_spread_open`'s week >= 5 gate admits them), and the touchdown tracker's box scores.
  Always go through `config.board_week(week, postseason)`; never write a games-frame `week`
  straight to the board. The games frame keeps ESPN's raw week (1 for every postseason game),
  because ESPN (`seasontype=3`) and CFBD (`seasonType=postseason`) number the postseason that
  way: `pipeline.upcoming_weeks` splits the unplayed weeks into regular and postseason and
  `pipeline.lines_for` asks each source for both. Before H1 the bowls were labelled week 1, in
  `2026_w01.json`, and the line calls asked for regular-season week 1. **Sanctioned relabel:**
  `cfbmodel/relabel_postseason.py` renamed the 38 bowls' records once (`2026_01_X` to
  `2026_20_X`, week 1 to 20) in the Recommended picks, ledger and ledger status, Best Bets, the
  parlay and forecast logs, and moved their archive entries from `w01` to `w20`. Bets, prices,
  times and results were untouched. It ran at the first college build after the merge (marker
  `data/cfb/relabel_postseason_done.json`, which keeps the id map) and then for `data/market` at
  the first market alerts run (marker `data/market/relabel_postseason_done.json`). Don't run it
  again or extend it to other seasons; 2027's bowls are labelled 20 from the start.
- **College postseason order (fix H15, Dec 14, 2026).** Because every postseason game is week 20,
  the college player model's running clock `t` (`cfbmodel/players.py`) gives each postseason game
  its days since the season's first postseason kickoff ÷ 100 on top (`_post_order`, under 0.6, so
  it stays inside week 20). That orders a team's bowl and playoff games by kickoff everywhere `t`
  is used: `asof`, the previous-game lookups and the history lookups. `nflmodel/dvp.ratings`
  breaks ties within a week by `t` where the table has it (stable sort); the NFL is unchanged,
  since its playoff weeks are already distinct. Before H15, 8 of 29 past team-seasons with 2+
  postseason games were read out of order (row position), so a CFP team's later game could miss
  its latest one; the Dec 3 small fix (6) had covered defenders-missing only. Plan:
  `claude/plan-h15-cfb-postseason-order-2026-12-14.md`.
- **Later Playoff rounds read the earlier ones (fix F16, Dec 23, 2026).** H15 covered the player
  projections; the game model still gave every postseason game the same `order` (season x 100 + 20), so a
  quarterfinal, semifinal or title game was rated as if no Playoff game had been played.
  `data.playoff_step` now adds 1 to `order` from the first kickoff of each Playoff round after the first
  (21, 22, 23; the title game is 21 in the four-team seasons), by the round names in
  `data/cfb/postseason.csv`. A bowl takes the step of the day it is played. The step only decides which
  games are read: the board's week, ids and files stay 20 (`config.board_week`; `pipeline` caps
  `order_now % 100`), and `CFBRatingEngine.CLOCK_LAST_WEEK` keeps a game's age as it was, so older games
  don't fade faster. Never show `order % 100` as a week. The NFL is unchanged. An input fix, not a model
  change (not rechecked as one). Before-and-after: Project doc
  `claude/plan-f16-cfb-playoff-round-order-2026-12-23.md`.

## College bowls: left out of every record, test and backtest (Dec 20, 2026)

Ryan's decision (Project doc `claude/fix-decisions.md`, "Bowls out of every record, test and backtest";
plan `claude/plan-bowls-out-of-record-2026-12-20.md`). Too many players opt out or play limited snaps for
a bowl to measure the model fairly. College only; the NFL and basketball are not affected.
- **Which games:** `nflmodel/bowls.py`. `data/cfb/postseason.csv` lists every college postseason game
  since 2014 (`game_id` = ESPN id, the boards' `data_id`; `season`; `kind` bowl or cfp; the schedule's
  `note`), from the cfbfastR schedule. A postseason game is a Playoff game when its note contains
  "College Football Playoff", "CFP" or "Semifinal" (the 4-team era's semifinals carry bowl names, so
  "starts with College Football Playoff" is not enough before 2024): 3 a season 2014-2023, 11 from 2024.
  Every other postseason game is a bowl. Conference championships and Army-Navy are regular season.
  The college build adds the current season's games in December and January (`bowls.refresh`; a failed
  download changes nothing); Update college board commits the file.
- **Records:** bowl picks are still logged and graded (the logs are append-only, nothing is rewritten),
  and left out of every record, total, win rate, return, unit figure and CLV average, and off the record
  pages entirely (no "not counted" line): the Live record (`ledger.summary`, rows too) and so the CLV
  guard; the release stats (`sheet.price_release_stat`, `opener_release_stat`); the Best Bets record and
  its first-appearance line (pending count too); Recommended (every track, the rolling total, the list);
  the Parlays record, where only an **all-bowl** parlay is left out (a parlay with any non-bowl leg
  counts as is, Ryan's choice) and every same-game pair in a bowl; the college Props page's week and
  season record and calibration (the bowl props themselves still show); the touchdown tracker (week 20
  ranks Playoff players only, one entry per round, each with `round`); the archive's weekly record
  (`archive.no_bowls`: `docs/cfb/archive/index.json`; missed on Dec 20 because the college build has its own
  `cfbmodel/archive.py`, applied there Dec 31, 2026: each index row names its `bowls`, which Past weeks
  doesn't list and the Matchups view still does); and the Weekly Review (bowl games are left off
  the week-20 pages, players included).
- **Tests and backtests:** see "Model tests: the keep rule". `cfbmodel/backtest.py` drops bowls from the
  summary, the opener report and the wind report; its postseason bucket and cumulative label read
  "Playoff". The board itself still prices and shows bowl games. The Kalshi resting-order forward test
  (`experiments/kalshi_habits_forward.py`, scored Jan 11, 2027) drops them too (added Dec 23, 2026).
- **The Prop Ladder** (rhyman7/prop-ladder) and the dashboards' Best Overall record (rhyman7/cfb) follow
  the same rule in their own repos.

## The ledger and the Best Bets record (moved from "How changes get made", I10, Dec 19, 2026)

- **The ledger (both boards): `data/ledger.csv`, `data/ledger_results.csv`, and the same
  under `data/cfb/`** (`nflmodel/ledger.py`). Every bet the sheet flags (a stake on the shown
  basis, or a price, opener or wind tier) is written down the first time it is flagged, at
  the retail book, line and net price it would be taken at, and never changed; results are
  appended once the game is played (W/L/P, units at the price taken, and closing line value
  against Pinnacle's last quote before kickoff through the key-number curve). **Raw close beside
  the curve (fix B2, Dec 4, 2026):** every graded game-line row also carries `close_book` (the
  book whose quote is the close: Pinnacle, else the fallback) and `close_novig`, that book's own
  no-vig chance for the bet's side at its own closing line with no curve (`ledger.raw_close`:
  power method on moneylines, proportional on spreads and totals, as `bets.curves` anchors them).
  `close_prob` and `clv` are unchanged and still go through the curve; `close_novig` is a record
  only (nothing picks, stakes or grades on it). The same two columns land in the Best Bets and
  Recommended results, which grade through `ledger.grade_frame`. `ledger._append_results` adds
  any new results column to an older file's header before appending. The rows graded before the
  fix were filled, and their moneyline `close_line` (the game's closing total) cleared, once by
  `scripts/backfill_close_novig.py` (run Dec 5, 2026 by a one-time Action in the board-commits
  queue, since removed; 1,264 rows filled, 244 moneyline close_line values cleared);
  `tests/test_close_novig.py` holds it. **When the close was taken (review item I5, Dec 19, 2026,
  Ryan's OK):** the live ledger's results (`data/ledger_results.csv`, `data/cfb/ledger_results.csv`,
  `ledger.LEDGER_RES_COLS`) also carry `close_at`, the closing snapshot's time (the quote's
  `updated`), since the close is the last stored snapshot before kickoff however old. Recommended
  and the Best Bets record keep `RES_COLS` (no `close_at`). The rows graded before were filled once
  by `ledger.fill_close_at_once` at each board's first build after the merge (done markers
  `data/close_at_fill.json`, `data/cfb/close_at_fill.json`): only the blank cell, and only where
  today's lookup gives the same close the row was graded on (same `close_book`, `close_novig`
  within 0.0001); every other value is checked unchanged. Each release rule's statistic
  (`sheet.price_release_stat`, `opener_release_stat`, so `meta.price_rule`, `opener_rule`,
  `deriv_rule`) also reports `fresh`: the same CLV ± SE on rows closed within
  `ledger.CLOSE_FRESH_MIN` (60) minutes of kickoff, and `timed`, how many rows have a close time. **Real kickoffs, and a close timed by when it was last seen (second review F24, Dec 29, 2026; Ryan's OK on the before-and-after):** a row's `kickoff` is the time saved when the bet was first logged: a midnight placeholder for 49 of 310 college games, and stale for any game moved later (7 NFL games). Each pipeline now hands the ledger the schedule's own kickoffs and the league's market snapshot times once per build (`ledger.set_clock`, before any record is read). `ledger.summary` reads the schedule's kickoff (`real_kickoffs`: by data id, then game id, else the saved time) to decide `kept` and `withdrawn` and writes it as each row's `kickoff` in data.json; `sheet._with_fresh` reads it too, and times the close by the later of `close_at` and the last snapshot before kickoff (`fresh_age_min`, `market.snapshot_times`), because the market files store a price only when it changes. It assumes a snapshot covers every game on the board; a line the book had pulled is already dropped by `closing_quotes`. No ledger, status or results row is edited and nothing new is stored. On the day: college "on the sheet at kickoff" 35-29 (+2.50 units) became 33-31 (-1.36); college price fresh close -0.71% on 111 became -0.26% on 131; the NFL tile did not move. `kept`, `withdrawn` and `fresh` are reported only: no stake, hold or release rule reads them (`by_tier`, `by_market`, `by_week` and every rule's n, CLV and SE were identical before and after). If the clock can't be set the build warns and the records fall back to the saved kickoffs. `tests/test_close_at.py`.
  **Reported only: no rule stakes, holds or releases on it**; changing which closes a rule counts
  is Ryan's dated decision. `tests/test_close_at.py`.
  **Claimed EV is the edge that made the bet (fix H6, Dec 14,
  2026).** The record's "Claimed EV" used to be every row's model `ev`, so the NFL price tier
  claimed +0.15% while the price edge that qualified those bets averaged +1.8% (outside review
  F-12, `claude/antigravity-review-second-opinion-2026-12-12.md`). Each new row now carries
  `claim_ev` and `claim_basis` (`ledger._claim`): `price` for a price bet or a BetMGM-only side, the
  logged quote's `ev_line`; `bucket` for an opener or wind bet the model sized nothing for, the
  bucket's edge at the logged book (`sheet.bucket_ev`, from the `bucket_lift` that
  `sheet.bucket_stakes` now writes on every opener and wind bet, the same chance its stake is sized
  from); `model` otherwise, the model's `ev`. `ev` itself is unchanged. The two columns were added
  to the existing ledgers by `ledger.widen_header` (header names plus two empty fields on each older
  line, as text; no value reread), the only way a column may be added to an append-only file. In
  `ledger.summary`, a price row logged before the columns gets its claim rebuilt at read time,
  once graded, as `clv - disc` (the CLV of its price at Pinnacle's flag-time quote, through the
  same curve: the `ev_line` the board saw, up to the snapshot it read; `claim_derived`); the files
  are not changed. Opener and wind rows logged before Dec 14 have no bucket claim (the bucket rate
  at the time is not stored) and keep the model's `ev`. Each kind's `claimed_ev` averages only
  rows claimed on its own basis (`ledger.TIER_BASIS`, with `claimed_n`, and `model_ev` beside
  it); the mixed rows (overall, by market, by books, kept) average every row's own claim. The
  Best Bets record's tiles and tables still average the model's `ev` (no `claim`); its per-bet
  column shows each entry's own saved claim (Master tracker M6, below). Nothing stakes, picks or
  grades on `claim_ev`. `tests/test_claimed_ev.py` holds it. Derivative rows
  (market `Team total`, `1H Spread`, `1H Total`, `1H Moneyline`) are graded on the team's points
  or the half-time score and carry no closing line value yet. Append-only:
  the Update Actions write them, never edit or delete a row by hand, and a local build run
  must not commit its rows (they would be sandbox prices). From Oct 31, 2026,
  `ledger_status.csv` beside each ledger (append-only, written by `ledger.track` inside
  `record`) logs each time a row leaves the sheet or comes back before kickoff, so the record
  reads both ways: `kept` (still on the sheet at kickoff) and `withdrawn`; each summary row
  has `kept`. The record is also split by where the bet would be placed (`by_books`, `ledger.by_books`, Nov 11, 2026): `mine` is DraftKings, FanDuel and, since Nov 26, 2026, Kalshi, where Ryan bets (applied to every row, so the Kalshi rows flagged earlier moved from `other`; `ledger.MY_BOOKS`; `ledger.SPORTSBOOKS` is the two sportsbooks, for teasers and props; `kickoff.MY_BOOKS` is `ledger.MY_BOOKS`, with Kalshi), `other` is BetMGM; both records' tables on the Model record page show the two rows, and the Best Bets record carries the same split. **College closing line value** (Nov 11, 2026): `cfbmodel/pipeline.close_by_id` keys the closing quotes by the whole-number ESPN id before grading; until then they were keyed "401856733.0" and no college row had a `clv`. One sanctioned correction: `scripts/backfill_cfb_clv.py --write` filled `close_line`, `close_prob` and `clv` (those three columns only) on the 151 college ledger results and 86 Best Bets results graded before the fix; `tests/test_cfb.py` fails if most graded college rows lack one. `data.json` carries the summary as
  `ledger` (records overall, kept, withdrawn, by tier, by market and by week, plus every row) and the Model
  record page leads with it as **Live record**; `tests/test_sheet.py` checks the files.
  **Rows with no book price are listed, not counted (both boards, Dec 3, 2026; Ryan approved
  the plan).** When no sportsbook quotes a flagged side, `_taken` writes the row down at the
  anchor's line with `book` "consensus" (`ledger.NO_BOOK`). That is an average nobody could bet,
  and nine college opener rows logged that way sat 2 to 12 points from the close and showed
  closing line values of +22% to +75%, which lifted the college opener figure from +0.65% to
  +5.9% (found by the outside review, `claude/antigravity-review-second-opinion-2026-12-02.md`,
  F-04). `ledger.counted` marks them and `ledger.summary` computes every record (`all`, `kept`,
  `withdrawn`, `by_tier`, `by_market`, `by_books`, `by_week`) over the counted rows only, so
  `sheet.clv_guard` and the bet cards' "Live since" line read the same; `not_counted` is the
  record of the rest. Each row carries `counted`; the rows stay in the ledger files (append-only,
  unchanged) and in the Model record's bet list, where the Book column reads "No book price, not
  counted". The page's own sums (the Closing line value section, the +EDGE Model record cards
  and running total) go through `ledgerCounted(L)` in both templates, never `L.rows` directly.
  The Best Bets record is not changed by this. `tests/test_sheet.py` holds it.
  **A price bet needs Pinnacle's line (both boards, Dec 3, 2026; Ryan chose option A).** The
  price tier is a book's price against the sharp book's own no-vig number. On a game Pinnacle had
  not quoted, `ev_line` was measured against the consensus line and the side was still tiered
  and staked as a price bet: 129 of 162 NFL price rows and 315 of 461 college ones, flagged a
  median 10 and 6 days before kickoff, claiming +2.5% and +5.2% and closing at +0.7% ± 1.9% and
  +0.6% ± 0.8% (`claude/antigravity-review-second-opinion-2026-12-02.md`, X1). Now
  `sheet.annotate` clears `beats_sharp` (and sets `no_sharp`) on every main-line side of a game
  whose `anchor` is the consensus (`sheet.sharp_anchored`), so it cannot be the price tier; it
  can still be an opener or wind bet under those rules, and a moneyline is then nothing.
  Derivative sides are untouched: their `ev_line` only exists against Pinnacle's own derivative
  quote. In the record, the past rows are their own kind, `price_cons`
  (`ledger.PRICE_NO_SHARP`, set in `ledger.summary` from the row's `anchor`; the files are
  unchanged): "Price, no Pinnacle line (ended Dec 3)" on the Model record page, so "Price beats
  Pinnacle" and its stake rule (`sheet.clv_guard` reads `by_tier`) hold only bets that beat
  Pinnacle. The page lists the record's kinds from `LEDGER_KINDS` in both templates. The Best
  Bets record has no `anchor` column and is not split.
  **No stake on a side no sportsbook quotes (both boards, Dec 3, 2026).** `sheet.no_book_no_stake`,
  run before `model_no_stake`, sets `stake` and `bucket_stake` to 0 and marks `no_book` on any
  main-line bet with no `books`; such a side was sized at the consensus or Pinnacle price, where
  no bet can be placed. Only when the board has book quotes at all: with no market feed nothing
  changes. The ledger still records the row (not counted).
- **Pinnacle moved our way (both boards, Nov 30, 2026; Ryan approved the mockup).** Display only.
  `data/ledger_discovery.csv` and `data/cfb/ledger_discovery.csv` (`ledger.fill_discovery`,
  append-only, written by the Update Actions right after grading): one entry per graded Spread,
  Total or Moneyline row, `disc` = CLV at Pinnacle's own close minus CLV at Pinnacle's quote at
  the row's `flagged_at` (`market.quotes_at`, from the stored snapshots; no Odds API calls), both at
  the bet's line and price through the key-number curve. Pinnacle only, no DraftKings/FanDuel
  fallback; a row with no Pinnacle quote at either time is logged `ref` "none" and not revisited.
  The summary adds `disc_n`, `disc`, `disc_se`, `disc_toward` to every record; the Live record
  table shows the "Pinnacle moved our way" column and one note sentence only when `all.disc_n`
  is above zero. It never touches stakes, tiers, the bet sheet or the CLV guard. A separate file,
  not new columns on `ledger_results.csv`, because `recommended.py` appends with the same
  `RES_COLS`. **Committed by the Update Actions (fix A9, Dec 4, 2026).** Until then neither
  `update.yml` nor `update-cfb.yml` added the files, so each run rebuilt the whole log from the
  stored snapshots on the runner and threw it away: the column showed, but the append-only
  record never existed. Both Actions now commit them with the rest of the ledger. A write
  failure is no longer swallowed: the pipelines print a `::warning title=Discovery ledger ...`
  annotation (it shows on the run's summary page) and the traceback, and the rest of the ledger
  still builds; stored quotes that can't be read (`market.quotes_at` returns None) get the same
  warning. Keep any new ledger file in the commit step's list when you add one.
- **Pinnacle since flagged (both boards, Nov 30, 2026; Ryan approved the mockup).** Display only,
  screen only (`.pinmv`, hidden in print). Each build, after `ledger.record`, `ledger.pin_moves`
  puts `pin_move` (`ev`, `pts`, `since`) on every sheet bet that is in the ledger and that Pinnacle
  quoted both at the row's `flagged_at` and now (`ledger.open_rows`, `market.quotes_at`; stored
  snapshots, no Odds API calls). Same measure as `disc`, with Pinnacle's current quote in place of
  its close, at the ledger's line and price (which can differ from the sheet's current line). The
  bet sheet's pick cell and the +EDGE bet cards show one line under the game ("Pinnacle since
  flagged Mon 9:44 AM ET: 1 pt toward us, +2.1%"), green toward, orange against. Nothing reads it:
  stakes, tiers, timing tags and the ledger are unchanged.
- **The Best Bets record (both boards): `data/bestbets.csv`, `data/bestbets_results.csv`, and
  the same under `data/cfb/`** (`nflmodel/bestbets.py`, Oct 31, 2026). Only the bets on the
  Best bets card (`bestbets.on_card`, the page's `ON_CARD`: every tiered bet that carries a
  stake, `sheet.taken_stake` / the page's `takenStake`, but the NFL model tier; the stake rule
  from Dec 17, 2026, Master tracker M45, Ryan's choice A: tracked kinds such as derivative and
  held price bets, the college model's $0 edges and openers no book prices well enough stay on
  the board with their label but are not on the card, in its PDF, kickoff alerts or this record.
  A bet comes back on its own once it carries a stake; rows graded before keep their $0 entries), as the card stood at each game's kickoff: each build appends an entry when a
  card bet is new, changes book, line, price or stake, or leaves the card (`on_card` 0), for
  games not yet kicked off; the record reads the last entry before kickoff. Graded by
  `ledger.grade_frame` like the ledger. Append-only, written by the Update Actions only.
  `data.json` carries it as `best_record` (all, by week, by tier, by market, rows, `pending`);
  the Model record page shows it as **Best Bets record** under the Live record, and the Best
  bets card's header carries the record so far.
  - **A game that moves to another week counts once (Dec 31, 2026, Outstanding tracker L4, Ryan's OK on the
    before-and-after; the ledger too).** The college board's game id carries the week, so a moved game gets a
    new id and its bets are logged again under it. The only case so far is Ole Miss at Oklahoma, filed under
    Week 12 for six hours on Nov 14, 2026. Both records now follow a game by `data_id`. Best Bets:
    `bestbets.record` writes a bet under the old id off the card at the next build, `bestbets._moved` leaves
    out an id the game has since left (for logs with no such exit), and `bestbets.first` finds the first
    listing across ids. Ledger: `ledger.one_bet` keeps the first flag of a game, market and side in
    `ledger.summary`, the release stats (`sheet.price_release_stat`, `opener_release_stat`) and
    `gatepush.staked_since`, and `ledger.track` follows the moved game. No saved row was changed. Any new
    reader of the ledger goes through `ledger.one_bet`. College Best Bets with a stake went from 26-21 to
    25-20; the NFL was unchanged. `bestbets.final` and `pending` also read the schedule's kickoff
    (`ledger.real_kickoffs`, F24), which moved no bet. `tests/test_moved_game_l4.py`.
    **The other places it was held twice (same day, Ryan's OK).** College archive: `archive.snapshot` takes a
    moved game out of its old week's file; a copy whose own kickoff time has passed stays, and `archive.grade`
    never grades it (`moved_copies`: the copy saved last is the game). The Week 12 copy was removed and one row
    was added to `data/cfb/ledger_status.csv` (its Over 48.5 left the sheet) by `scripts/drop_moved_copy_l4.py`,
    marker `data/corrections/2026-12-31-l4-moved-game.json`. College Props page: `cfbpropboard.one_game` puts a
    moved game's logged lines under one id when the page is built; the log is not changed.
  - **Claimed EV (Dec 17, 2026, Master tracker M6, Ryan's OK).** Each entry also saves
    `claim_ev` and `claim_basis` from `ledger._taken` (the Live record's rule, fix H6: price edge,
    bucket edge or model EV, at the card's quote). Older entries were widened with empty fields
    (`ledger.widen_header`); no old value changed, and none is rebuilt: the edge at the card's
    price was never stored (a price bet's would only repeat its CLV). A card bet whose last
    entry has no `claim_basis` gets one new entry at the next build (`bestbets._same`), so the
    cards on at the change carry it; the record still reads the last entry before kickoff, so
    nothing it counts moved. The **Every Best Bet** table's column is **Claimed EV** with its
    basis (`bbClaim`); entries without one show the model's EV, dim, in brackets. The tiles and
    weekly table are unchanged. `tests/test_bestbets_claim.py` holds it.
  - **The headline counts bets with a stake (Dec 19, 2026, review item B9, Ryan's OK).**
    `best_record` also carries `staked` (rows with a stake) and `no_stake` (the rest: until M45 the
    college card listed the model's $0 edges, 207 of 253 college rows at the change). The tiles and
    the Best bets PDF's record line read `staked` (falling back to `all` on an older file); the
    weekly table adds a "Bets with a stake" and a "No-stake bets (on cards before Dec 17)" row;
    the Every Best Bet list keeps every row, a no-stake one reading "no stake". `all`, the by-week,
    by-kind and by-market blocks and the record files are unchanged. `tests/test_bestbets_staked.py`.
  - **Also graded at first appearance (Dec 19, 2026, review item I11, Ryan's OK; reported, not judged).**
    `bestbets.first` takes each record bet at its first entry with `on_card = 1` (book, line, price,
    `first_at`; tier and stake stay the final entry's). `bestbets.grade_first` grades those with the
    same scores, closes and key-number curve into its own append-only file, `data/bestbets_first_results.csv`
    and `data/cfb/bestbets_first_results.csv` (both on the workflows' `git add` lists). The first build
    grades every past bet from the closes it already reads; no credits. `best_record.first` holds
    `staked`, `all` (each with `clv_se_game`, clustered by game) and `median_hours`; the page shows one
    line under the tiles and the Best bets PDF one line under its record line (`bbFirstLine`). The
    record, its files and every rule are unchanged; using this view for a rule is Ryan's dated
    decision. `tests/test_bestbets_first.py`.
- **The spread and totals card shows every model input.** A game page's "How the spread is
  built" rows add up to the raw model spread and total (`matchup.breakdown()`,
  `cfbmodel/board.py`). A feature added to `MARGIN_FEATS` or `TOTAL_FEATS` needs a row
  (`MARGIN_ROWS`/`TOTAL_ROWS` in `nflmodel/matchup.py`, `uncovered()` on the college
  board) or the tests fail; the tests also check that Adjusted lies between market and model.
- **Out means no projection, on both boards.** A player Out, Doubtful or on injured reserve
  for a game never has a projection for that game: the pipelines leave him out (his usage
  goes to teammates) and list him under "Out" on the team card, the page drops any player row
  whose status says otherwise, and `tests/test_cfb.py` checks both boards' `data.json`. The
  superscript comes from the board data, not from fetching `designations.json` (that file
  only adds the injury and date to the tooltip), so it always matches the projections.

## Schedule times: UTC first, both Eastern times (Dec 15, 2026, open item D12)

- GitHub crons run in UTC, so a fixed UTC hour lands an hour earlier in Eastern time from the
  first Sunday of November (EST) and back an hour in March (EDT). The football season spans both.
  A cron comment, a task file or a doc that gives a time for a scheduled workflow says the UTC time
  first, then the Eastern time in both halves (e.g. "12:43 UTC: 8:43 a.m. EDT, 7:43 a.m. EST").
  A bare "ET" time is right only when the schedule covers both halves (the QB check's 16:00 and
  17:00 UTC are both noon ET).
- Ryan's call (D12): wording only. No cron hours were added to hold ET windows in both halves. The
  NFL Sunday market-line runs end at 20:50 UTC (3:50 p.m. EST); the 4:05/4:25 kickoffs get their
  last lines from Kickoff refresh (35 and 20 minutes before), which the Watchdog keeps alive
  (fix A4). An extra 21:50 UTC run would land after those kickoffs in EST.
- Workflows whose ET window shifts: `market.yml` (Saturday and Sunday game-day runs),
  `update-cfb.yml`, `cfb-availability.yml` (Tuesday to Friday afternoon runs; the Watchdog's
  ET-based availability window backs them up). A Claude scheduled task whose schedule names its
  time zone (`CRON_TZ=America/New_York`) doesn't shift; one written in plain UTC does.

## Scheduled tasks' instructions (`scripts/tasks/`)

- **A Claude scheduled task's wording lives in this repo, not in the task.** The task's own prompt
  is a few lines: get the repo, read the file, follow it. So changing what a task does is an
  ordinary pull request on the file, reviewed like code, and nobody retypes a long prompt.
  - `scripts/tasks/daily_check.md`: **Value Boards daily check** (moved here Nov 25, 2026).
  - `scripts/tasks/nfl_late_availability.md`: the **NFL late availability** tasks.
  - `scripts/tasks/weekly_review.md`: the two **Weekly Review** tasks.
  - `scripts/tasks/weekly_digest.md`: the **Weekly digest** task (Tuesday 2:40 pm ET, Nov 25, 2026):
    one message a week on what changed in the model, the tests run, how the picks did and what
    needs a decision, for football and, since Dec 22, 2026 (review item I23), basketball (its own
    section, read from bb-value-board); it runs August through April. It reads the repos, saves the
    digest to Ryan's private **Weekly Digest** page (https://claude.ai/artifact/6VRRLYBbC66u7pqTT74sve, past weeks in its top-bar date picker) and
    writes nothing to any repo. It doesn't cover Ryan's own bets (Dec 2, 2026, his call).
  - `scripts/tasks/drift_check.md`: the **Monthly drift check** (review item N8, Dec 23, 2026), football and
    basketball. Read-only: it looks for retired rules, paths, names and settings still in use in the repos'
    rule files, the task files and prompts, Ryan's skills and the live Project docs, and reports them.
    `scripts/drift_check.py` does the part a script can. **When you retire a rule, a path or a name, add a
    line to `scripts/drift_rules.json` in the same pull request.** It holds no ids and no private data.
- **Web addresses are the one exception.** In scheduled runs WebFetch only opens an address written
  out in the task's prompt or returned by a search; an address read from a file is not trusted. The
  Value Boards daily check fetches Covers team pages, so its prompt ends with the full Covers list
  (the same 138 addresses as the end of rhyman7/cfb's WEEKLY_PROMPT.md, which is the copy to edit).
  If a Covers address changes, change it there and in the prompts of the Value Boards daily check
  and the CFB dashboard daily update.
- A task's file never lets it change the model or its betting logic (the keep rule, below).
- **A task that stops early says so (Dec 18, 2026).** It writes the exact error where Ryan will look (its
  message to him, or a dated line at the top of the doc it writes). A task whose result Ryan needs has push
  notifications on, and new tasks run on Opus 5.5 (Ryan, Nov 25, 2026). Changing a task's wording, schedule
  or on/off state needs his OK. Three tasks failed with nobody told between Dec 13 and Dec 17, 2026.

## Model tests: the keep rule

- **Rule from Nov 11, 2026 (Ryan; replaces the Nov 4, 2026 "any improvement, however small" rule,
  which itself replaced "holdout better by 2+ standard errors").** A model change is kept only if:
  1. the rule and its measures are written into the test script (and a Project plan doc) before the run;
  2. it is better on **every** accuracy measure the test reports, on both the tuning seasons and the
     holdout, and worse on none: projection RMSE (or the game model's average miss), and Brier at the
     real DraftKings/FanDuel lines where lines exist, props included;
  3. every holdout measure's improvement is at least **1 standard error** (paired by game or by player-game).
     Written out Dec 18, 2026 to match the model-test skill and the plans. A recheck uses the bar under
     "One bar in January" below: better on every measure, the main one by 1 paired SE.
- **College bowls are never scored (from Dec 20, 2026, Ryan).** Every model test, backtest, holdout and
  recheck leaves college bowl games out of what it scores, in every season; College Football Playoff
  games stay in, every round. The model is still fit on bowl games (scoring only). Use
  `nflmodel.bowls.drop_bowls(frame, "game_id")` (ESPN ids; `is_bowl`, `is_bowl_key` for board keys
  such as `2026_20_KENN_TLSA`). A plan written before Dec 20 that scores college games gets a dated
  addendum saying so before its window is read; results already written are not rerun (the list of
  those whose college seasons included bowls is in the Project doc
  `claude/plan-bowls-out-of-record-2026-12-20.md`). The forecast and prop logs keep every row; a read
  leaves the bowl rows out. NFL and basketball tests are unaffected.
- **Anything kept is provisional.** It is rechecked on the first games it has not seen, at the next
  season-end recheck, and stays on only if it passes the bar under "One bar in January" below:
  better on every measure there, the main one by at least 1 paired SE. Anything less, or a window
  under about 100 scored units, moves it to waiting. (Until second review F44, Dec 29, 2026, this
  line still said "removed if it is worse there", the bar "One bar" replaced on Dec 7.) Why: the 2019-on holdout has been used by well over a hundred tests,
  so a fresh season is the only real out-of-sample check left, and gains smaller than their standard
  error are as likely noise as signal (the Nov 4-6, 2026 college additions were 0.011 to 0.016 points
  better on the tested seasons and 0.015 worse on 2026). The January recheck judges everything kept
  since Nov 4, 2026 on the 2026 season alone.
- A mixed result (better on one measure, worse on another), or better everywhere but under 1 standard
  error on the holdout, is not kept. It goes to Ryan as a trade-off.
- **Trade-offs wait; they don't go live (from Dec 3, 2026, Ryan, decision 0.3).** A mixed result, a
  result under 1 SE on the holdout, a flat result, or a piece split out after the results were seen
  is recorded in `data/whats_live.json` with `"status": "waiting"`. Its switch stays off. At each
  board build, the shadow log records the board's number with it on, so the recheck can score it on
  games it never saw. It goes live only if its pre-set recheck passes the keep rule. Pieces already
  live on Dec 3 stay as decided in `claude/fix-decisions.md` (0.1, 0.2) until their own January
  rechecks; they are not moved to waiting retroactively. Bug fixes and input corrections are not
  trade-offs. There is no "apply anyway": `python scripts/whats_live.py --check` fails if a row
  applied on or after Dec 3, 2026 calls itself a trade-off or doesn't say `"kept": "rule"` or `"fix"`
  (it said "after" until Dec 7; a row applied on Dec 3 before the decision carries `"before_0_3": true`).
  A waiting piece with no code switch, whose two numbers are both already logged on every row (the
  college Props headline, fix E8 P3, Dec 5), has no whats_live row: its January row in
  `claude/january-recheck-clean-windows.md` scores it offline.
- **One bar in January (from Dec 7, 2026, Ryan).** Every live row in `"applied"` is judged at its
  recheck by the same bar as a waiting row: it stays on only if it passes the keep rule on the window
  it is judged on (better on every measure, the main one by at least 1 paired SE); anything less, or
  under about 100 scored units, moves it to waiting (switched off, its shadow column keeps logging)
  for 2027. Its old "comes off if worse" text now only names the measures. Not the OL name match
  (relabelled a data fix) or the `"fitted"` values. The Friday weight is also judged against weight 0
  (the market alone), on games from Dec 10, 2026 only. `whats_live.json` `recheck.bar` says the same.
- **Named fallback for a window too small to judge (Dec 13, 2026, Ryan, decision H-D2/G1).** A live
  row under about 100 scored units falls back to its documented `off`, unless its row's `rule`
  names a different fallback, decided in writing before the recheck runs. Only `nfl-friday-weight`
  names one: it keeps its live value (0.156) until its 2027 recheck, with its shadow columns
  logging, because both the 2019-25 walk-forward and the clean post-Nov 19 games favour it over
  0.290. A new named fallback needs Ryan's OK before the run, never after seeing which way it cuts.
- **Judge each piece on its own when the change splits (Nov 29, 2026, Ryan).** If a change can be
  switched on for one stat, position or league without the others (it has a per-piece switch, or
  can be given one), the plan says so before the run, lists the pieces, and gives each piece its own
  measures. Each piece is then kept or not under the rule above on its own measures: a piece that
  passes is a clean keep (provisional like any other), not a trade-off, even if another piece fails.
  The props check counts for the piece it touches. A change that cannot split (one weight, one
  setting that moves everything) is judged whole. A piece split out after the results are seen is a
  trade-off, so it waits (above): the seasons that picked the piece cannot also confirm it (the
  Nov 17 role-change pieces and the Nov 29 RB rushing-yards lead are examples).
- **A bundled test lists each part on its own (from Dec 29, 2026, Ryan).** A test whose candidate
  changes more than one thing (two or more inputs, settings or steps that could each be switched on
  without the others) is a bundle. Its plan, saved before the run, lists each part as its own
  lettered version (that part alone against the current model) beside the whole bundle, and gives
  each its own measures and, where it can reach a prop, its own props check. A bundle is not run
  until its plan does. Each listed part is taken through the tuning seasons and the holdout on its
  own, like a piece above: "one version chosen on tuning" still applies between different forms of
  the same part, not between parts. A listed part that passes the keep rule alone is a clean keep
  (provisional like any other) even if the bundle or another part fails. The plan also says, before
  the run, what goes live when more than one version passes. If it doesn't: the whole bundle is kept
  when it passes; if it fails and exactly one part passes, that part is kept; if it fails and two or
  more parts pass, they are a trade-off and wait, because their combination was never scored and
  the pieces' effects don't add up. If the parts cannot be separated, the plan says so and the
  change is judged whole. A part pulled out after the results are seen is still a trade-off and
  waits. This is about parts of a change, not measures: a part must still pass every one of its own
  measures, and a measure dropped after the results are seen makes a trade-off. Plans saved before
  Dec 29, 2026 are not rewritten. Cost accepted: each listed part is one more read of the holdout.
- **The sealed 2027 window (from Dec 29, 2026, Ryan; Second review tracker Q11, Review tracker N6).**
  The 2019-on holdout has been read by about 190 tests, so a pass on it proves less each time. To
  get one clean read a year:
  - **What is sealed:** every NFL and college football game in **week 10 or later of the 2027
    season**, playoffs included (college bowls are out of every test anyway). Weeks 1-9 are not
    sealed: the Nov 2 and Nov 3, 2027 reads use weeks 1-8.
  - **What "sealed" means:** no new test, look, scan, lead-hunt or check reads those games' results
    (scores, player stats, or lines against outcomes) until the judging read. That holds for every
    chat and every scheduled task.
  - **Not affected:** building, grading and publishing the boards, the records, the Weekly Review
    and the logs; and any one-time read whose rule and window were saved before Dec 29, 2026, or
    that sits in a What's live row's own recheck rule (the season-end rechecks, the shadow test's
    check 3 of 3, the college altitude test). Each of those is a single read by a rule fixed
    beforehand, which is the point of the seal.
  - **The five:** at most five tests are judged on the sealed window. Ryan names them **by Aug 1,
    2027**, each with a plan saved by then: one version per test, chosen on seasons up to 2026 only,
    with its measures and props check. A listed part of a bundle counts as one of the five. Ideas
    wait until then on the candidates list in the Project doc `claude/sealed-2027-football-holdout.md`.
  - **The judging read:** once, all five together, after the 2027 season is graded (with the
    season-end rechecks). A test passes only if it is better on every one of its measures on the
    sealed window, each by at least 1 standard error; under about 100 games or lines it is too
    small to judge. A pass is a provisional keep and still needs Ryan's OK and an apply plan.
  - **Everything else is unchanged.** A test outside the five still runs under the keep rule on
    the older seasons, and anything it keeps is provisional and rechecked as before.
  - Football only. Basketball is decided at the April 2027 rechecks. Ryan can change or end the
    seal by a dated decision; once a sealed game has been read outside this rule, say so in
    `claude/fix-decisions.md`, because the window is no longer clean for that question.
- Every model test includes a props check where relevant.
- **The board's player fit is not the tests' fit (found Nov 19, 2026; `claude/board-fit-vs-test-fit-2026-11-19.md`).**
  The boards call `players.walk_forward(ptable, first_test=season)`, which ties the calibration history to the
  season being built: the previous season only in the NFL, the previous two in college (where the
  defense-against-position step is then fitted on one earlier season). Tests score the full walk-forward (up to
  six seasons). Over 2021-26 the two were level on accuracy. **NFL passing yards with six seasons**
  (`nflmodel/players.OWN_HISTORY = {"pass_yds": 6}`, up to six seasons, never before 2013, as in the tests;
  `experiments/passing_history_test.py`) was applied Dec 3, 2026 on Ryan's call (a 5-of-7 trade-off) and
  switched off Dec 4, 2026 (decision 0.2, fix D4): `OWN_HISTORY = {}`, waiting in `data/whats_live.json`. Don't add a stat to `OWN_HISTORY`, or change either pipeline's
  `first_test`, without a pre-set test; college passing yards was tested the same day and stays on two seasons.
  **Dec 5, 2026: each stat has its own `OWN_HISTORY.update(...)` line**, so each row's flip edits only its
  own: passing touchdowns six seasons, live (kept under the rule, `nfl-pass-td-history`); completions six
  seasons, waiting (`nfl-completions-history`); attempts (a trade-off, closed) and interceptions (not kept)
  stay on one season (`experiments/passing_stats_history_test.py`). The first line,
  `OWN_HISTORY: dict = {}`, is passing yards' (its waiting flip edits that line).
  A passing-yards test's "current" is therefore the board for the NFL; for every other stat the tests' fit is a
  yard or so from the board's.
- **NFL posted-player prop offset (Dec 4, 2026, fix E5): waiting, `config.POSTED_OFFSET = False`.**
  `nflmodel/postedoffset.py` raises the projection used to price a WR/RB/TE's props when either stat of the
  piece has a two-sided DraftKings/FanDuel main line (version B2: half the 2023-25 result-minus-projection
  of such players). The offsets are fixed: never refit them on 2026, and don't change them, the pieces or
  the "posted" test before the recheck. It is read in two places only, `propmarket.price` and
  `scripts/shadow_columns.extract`; the Players tab, Typical and the outlook keep the board's projection.
  Row `nfl-posted-offset` in `data/whats_live.json` holds the recheck rule (games from Dec 10, 2026: weeks 14-18).
- **Murphy decomposition beside every Brier score (Nov 30, 2026, Ryan).** Test results report each
  Brier measure's reliability (calibration error, lower is better), resolution (separation, higher
  is better) and uncertainty, current and candidate, from `nflmodel/scoring.py` (`murphy`,
  `murphy_pair`; the same file is `nbamodel/scoring.py` in rhyman7/bb-value-board). It is
  descriptive: it says whether a change helped calibration or separation, and the keep rule still
  judges only the pre-set measures with paired standard errors.
- **Player-projection tests are scored at bet time too (Nov 11, 2026).** Any change whose input is
  who is expected to play (shares, team sums, usage handed to teammates, availability) is scored on
  bet-time projections (`players.build(pregame=True)`, the pricing-snapshot lines) as well as on the
  game-day table, and must pass on both. The game-day table knows the inactives (from 2019); the
  board, mid-week, does not and counts about one more receiver per team. Scaling receivers to fit
  the quarterback was better on every measure on played games and worse on every measure at bet
  time (PLAYERS.md, `experiments/team_totals_test.py --bettime`).
- **The board's fit reads what the board feeds it (Dec 5, 2026, fix C9).** A calibration or volume fit
  used on the live board is fitted on the same kind of input the board gives it for an upcoming game.
  The college board calibrates its share-based stats on the expected set (`cfbmodel/players.FIT_EXPECTED`,
  `walk_forward(..., fit_expected=...)`), not on the box-score set; passing keeps the box-score fit
  because the board names the starter. A new live input or fit checks this; a mismatch found later is a
  fix (Ryan's OK if it moves a board), not a trade-off. The NFL board's version is fix E5's question.
- Still run the 2017-2025 walk-forward (or the NFL equivalent) before anything is kept, report results
  plainly including when nothing is kept, and still give Ryan a short plan and wait for his go-ahead
  before a kept change goes on the live boards. Recording a trade-off as waiting needs his OK too,
  but it changes nothing on the boards.
- Changes kept under the earlier rules stay until the January recheck; they are not re-judged now.
- **Staking and pick rules, and the records (Dec 18, 2026, Ryan).** A rule that decides which bets are
  flagged, staked or shown as picks is not changed from results. It changes only by Ryan's dated decision in
  `claude/fix-decisions.md`, with the condition that would reverse it set at the same time, and it is judged
  on closing line value at his books against Pinnacle's close first, return second (H-D1, H-D3, the
  derivative release rule and B8 are the pattern). Ledgers, pick logs, results and archives are append-only:
  a correction is a one-time, dated change Ryan approves first, with a before-and-after.

## What's live (`docs/whats-live/`, Nov 25, 2026)

- **One list of every provisional change:** `data/whats_live.json`. Each row has what the change
  does, where its setting lives (a constant in a `.py` file or a key in a data file), how to turn it
  off, the stretch it is judged on and the rule that decides it.
- **Every row has a `status`: `live` or `waiting` (Dec 4, 2026, fix D3; decision 0.3).** Three lists:
  - `applied`: provisional model changes live on the boards (`"status": "live"`). A row applied after
    Dec 3, 2026 also says how it was kept: `"kept": "rule"` (passed the keep rule) or `"fix"` (a bug
    fix or input correction). A trade-off can't be applied.
  - `waiting`: trade-offs recorded but not applied (`"status": "waiting"`, `since` = the day it was
    recorded). Ryan may also put a change that passed the rule here in place of applying it, when the
    seasons that passed it are the ones that suggested it (first: `nfl-rec-td-position-weight`, Dec 28,
    2026); its `basis` says so. The switch is off, the flip turns it on, and the shadow column logs the board with it
    on until the recheck. When the recheck passes, the pull request that switches it on moves the
    row to `applied` with `"kept": "rule"`; when it fails, the row is removed.
  - `fitted`: fitted values the boards use that are due a check on new data (the totals cap, the
    college rung reading, TD margin and prop widths). They are live (`"status": "live"`) and are
    not model changes. Before Dec 4, 2026 this list was called `waiting`; the name now means the
    trade-off state only. `python scripts/whats_live.py`
  reads each setting's current value from the code and writes `docs/whats-live/index.html`
  (`/fb-value-board/docs/whats-live/`, not linked from the boards, `noindex`). Its top note links to basketball's page (`/bb-value-board/docs/whats-live/`, Dec 9, 2026), which links back. The page is
  generated: never edit it by hand.
- **In the +EDGE look (Nov 30, 2026; mockup approved by Ryan).** The script writes the page with
  `data-look="edge"`. On screen only: navy cards, league tags, each change's setting and rule as two
  boxes, a "When each went live" timeline up to the recheck date and a league filter over the cards
  (both `.wl-x`, built in `edge_extras()`, hidden in print). Print is the page as before.
- **Applying a provisional change means adding its row in the same pull request**, with the rule
  as written before the test, then running the script and committing the page. Recording a
  trade-off means adding its row to `waiting`, with its switch off, the same way. When a recheck
  decides a change, remove its row (or move it between `waiting` and `applied`) in the pull request
  that acts on the decision. Changing a listed setting's value needs the page regenerated too.
- **`python scripts/whats_live.py --check`** fails if a listed setting is no longer in the code, if
  a line under `nflmodel/` or `cfbmodel/` says "provisional" without naming its row, if a row's flip
  (below) no longer applies, or if the page is stale. Since fix D3 it also fails if a row's `status`
  doesn't match its list, if a `waiting` row has no flip to turn it on (`flip.skip`), if a row is
  listed twice, or if a row applied after Dec 3, 2026 has no `"kept": "rule"`/`"fix"` or a basis
  that says trade-off. The Smoke test Action runs it on every pull
  request. It is not a pytest test on purpose: the board builds run pytest, and a stale list must
  never stop a board from building.
- **Model-constant coverage (Dec 17, 2026, audit item U15):** `python scripts/whats_live_coverage.py --check`
  (Smoke test Action, every pull request) fails unless every module-level setting (an UPPER_CASE
  name assigned at the top of a file) in `nflmodel/` and `cfbmodel/` is accounted for:
  - by a What's live row that names the setting **and** its file (in `settings` or `code`); or
  - in `data/whats_live_exempt.json`, as a whole file (`files`) or one setting (`settings`,
    `"path:NAME"`), with a reason. The reasons are `plumbing`, `staking` (a staking, bet-selection
    or record rule Ryan decided), `fix`, `display`, `research` (logs and records only),
    `row:<id>` (machinery of a row that already names its switch) or `baseline:<hash>`.
  - `baseline` means the setting was in the model before provisional changes were tracked (Nov 4,
    2026, PR #198) and its value hasn't changed. The hash is of the value as written, so changing a
    baseline setting fails the check until it gets a row or another reason.

  A new model setting fails until it is sorted. A model change gets a row, never an exemption.
  Settings kept in data files (`data/prop_params.json` and the like) are outside this check; rows
  name those keys as before. Without the check, a live piece could go unlisted, as three college
  basketball pieces did until bb-value-board H26 (PR #105). The first sort found no football gap.
  Not a pytest test, for the same reason as `whats_live.py --check`; its logic is tested on made-up
  inputs in `tests/test_whats_live_coverage.py`.
- **Mark provisional code with its row (Dec 3, 2026, fix A4):** a comment or docstring that says
  "provisional" carries `[whats_live: <row id>]` on the same line or the next two. Before this,
  naming a file once covered every provisional change in it, so a second change in a file another
  row already named went unlisted.
- **Every row has a `flip`, and the reach check proves it changes the board (Dec 3, 2026, fix A4).**
  `--check` only proves a setting can be found: it passed for two weeks while the college stacked
  margin never reached the board. `scripts/whats_live_reach.py` applies each row's `flip` (text
  edits, JSON key edits or a file deleted: the row's "off" written so a script can do it), rebuilds
  the board offline from the same inputs (`flip.boards`: `nfl` and/or `cfb`, each with its Props
  section) and fails if nothing under `docs/` changed. Clock times are blanked first, so two builds of
  the same inputs match. A `waiting` row is off, so its flip turns it on. When a flip can't be the
  exact "off" (a fitted value, old values not kept) `flip.note` says what it does instead; a row with
  no way to flip it has `"flip": {"skip": reason}` and is reported SKIPPED, never passed. Rows marked
  `"needs": ["pff"]` only do anything with the private PFF data and are SKIPPED without it.
  `flip.fresh` lists saved files the offline build would otherwise reuse (the OL name match feeds
  this season's saved injury groups): the row gets its own baseline and both builds rebuild them.
  `flip.reach: "shadow"` (Dec 4, 2026, fix E5) is for a setting that acts only where prop chances are
  priced against live odds (`propmarket.price`, which needs the Odds API) and in the shadow columns:
  an offline rebuild of `docs/` can't show it, so the check also hashes what
  `scripts/shadow_columns.extract` logs (the model's chance and mean at every Props line) and the row
  REACHES if that changes. Such a row gets its own baseline. Use it only when the setting really can't
  reach `docs/` offline; first row: `nfl-posted-offset`.
  A row whose flip names both boards also gets its own baseline (both boards built together):
  merging two one-board baselines compared the other board's committed files with rebuilt ones (fix
  H14, Dec 14, 2026; review F-25).
  `flip.quiet` is for a setting that can do nothing in some weeks (the NFL Questionable shade and the
  college Questionable/GTD chance act only on players listed that week): no change is then QUIET,
  listed but neither passed nor a failure.
  - A flip's edits to the same file stack, in order (fixed Dec 4, 2026, fix D4: before that each edit
    started from the file on disk, so only the last edit to a file took effect; the multi-edit flips of
    `cfb-pff-skill` and `cfb-pff-route-share` were applied only in part by the reach check and the
    shadow columns until then).
  - Adding or changing a row means writing or updating its flip in the same pull request.
    `python scripts/whats_live_reach.py --static` checks every flip still applies (seconds; part of
    `--check`). The full run is about 2 minutes a row: `--rows id1,id2` for the rows you touched.
    It needs a clean git tree (it restores `docs/` and `data/` with git between builds) and the
    downloaded files in `data/raw/` (one `python run.py --no-backtest` fetches them).
  - The **What's live reach** Action (`whats-live-reach.yml`) runs `--static` on pull requests that
    touch the models, the list or the data files. The full check (six shards, about 40-50 minutes)
    runs on a pull request only when it carries the **`reach` label**, and on Mondays in season and by
    hand (Ryan, Dec 17, 2026, Master tracker M5: 73 full runs Dec 4-17 caught no real problem, and the
    daily Shadow columns run rebuilds every flip anyway). Add the label to any pull request that adds
    or changes a What's live row or its flip, or changes how a listed setting is read. It
    commits nothing and is separate from the board builds: a red run never stops a board, but a
    FAILED row means the setting does nothing on the board, so fix the code or the row before
    merging.
- The list holds changes that are **live**. Tests not kept, leads and forward-only records stay in
  the January recheck documents. The changes kept Nov 4 to 10, 2026 under the earlier "any
  improvement" rule are itemised as their own rows (basis "Kept Nov 4-10 ..."; Dec 3, 2026, fix A5),
  and the group card says so.

## Shadow columns (`shadow-log` branch, Dec 4, 2026; fix D1)

Every provisional row in `data/whats_live.json` gets a **shadow column**: the board's numbers rebuilt
with that row switched, logged next to the live numbers, so its recheck can score it with and without
on games nobody had seen when it was decided (decisions 0.2 and 0.3 in `claude/fix-decisions.md`).
- **What:** for each row, the board with its `flip` applied (**off** for a live row, **on** for a row
  with `"status": "waiting"`), plus `all_off` (every live row's flip at once; waiting rows stay off).
- **`all_off` and `combo` (fix G2, Dec 15, 2026).** `all_off` holds only the rows the January recheck
  judges (`shadow_columns.judged`): not the `fitted` values and not data fixes (`kept: "fix"`, the OL
  name match), the same exclusions as `recheck.bar`. Before the G2 merge it also flipped those
  (NFL 19 flips, now 17; college 12, now 10), so read `all_off` only from the first Shadow columns run
  after the merge (`shadow_read.py --after`). `recheck.combo.rows` names a set of judged live rows that
  are logged together as one more column, `combo`, stacked the way `all_off` stacks them. Today it
  holds the five rows sure to go off in January by count, whatever their verdict:
  `cfb-side-total-correlation`, `nfl-qb-same-game-links`, `nfl-pass-td-history`,
  `nfl-car-share-no-floor` (Ryan, option a), plus `nfl-qb-rush-attempts-kneels` (Ryan, Dec 16, 2026,
  open item D15: its post-H13 window is about 35-55 lines). The January run scores `all_off` and `combo` against
  live with the single verdicts' measures, on the same window, and reports them beside the verdicts
  as combinations (reported, not judged): the pieces' effects don't add up. It names any row it
  switches off that `combo` doesn't hold. The reach check fails when `combo` names a row that isn't a
  judged live row with a flip. A board with no named row gets no `combo` column.
  Rows with `flip.skip` get no column; `needs: ["pff"]` rows are skipped without the PFF data. Numbers
  logged, only for games not yet kicked off (a game's last row is its pre-kickoff number): game raw
  model margin and total, blend weight, board margin and total, win chances, the market line (live
  only) and kickoff; every projected player stat and the anytime-TD chance; for RB/WR/TE listed
  Questionable, the shade's `play_chance` and each shaded stat as `ev_<stat>` (fix H14, Dec 14, 2026:
  until then the row `nfl-questionable-shade` had no usable column); the model's chance over
  (`p_over`) and mean (`mu`) at each line in this week's Props section, repriced from the rebuilt
  board (the model at today's projection, not the frozen chance logged when the line appeared); the
  Parlays legs' `pm` and `w`; the Parlays same-game links (`corr`, every run, no kickoff).
- **A truer off than the flip:** a row's `shadow.off` (edits and/or a file copied from the shadow-log
  branch, `copy_boards` to scope a copy) replaces its flip for the shadow and for `all_off`. A copied
  file stamped `based_on` the board's file fails its column once the board's file is refitted. No row
  has one since fix D4 (Dec 4, 2026): `role-change-spread` had one (emptying `rolechange.APPLIED` only
  steers refits, so it moved 0 numbers), and it now waits. Its "on" flip writes the eight fits with the
  term back into the prop files (`json_set`) and restores `APPLIED`, so a setting that lives in a
  fitted file needs its fits in the flip, not just the switch.
- **When two flips can't stack:** a row's `shadow.all_off` replaces its flip inside `all_off` only.
  `cfb-pff-returning` has one: `cfb-margin-set`'s flip removes the text its flip looks for (the
  first run's college `all_off` failed on Dec 4, 2026).
- **Pieces fitted through 2026:** a row's `shadow.variants` adds versions fitted without 2026, so the
  recheck can score a version that never saw it. Only `role-change-spread` needs one: the NFL prop
  widths (and its term) are fitted on 2019-2026, so `@2025-on` / `@2025-off` swap in the same refit
  on 2019-2025 with and without the term (`params/` on the shadow-log branch, made by
  `experiments/shadow_params_2025.py`, the Action's `params` input; rerun it when
  `data/prop_params.json` is refitted). Checked Dec 4, 2026: every other
  provisional fit stops at 2025 or earlier (QB underdogs 2017-25, side-total correlation 2015-25, QB
  links 2013-18, QB rush shift 2017-25, passing-TD map 2024, WOPR 2014-25, college role change
  2017-24; win chance C and the Friday weight are walk-forward). A new provisional row fitted on the
  current season needs a variant in the same pull request.
- **Where:** `scripts/shadow_columns.py` (reuses the reach check's flips and offline builds: no Odds
  API call, no credits), run by the **Shadow columns** Action (`shadow-columns.yml`) daily at 13:31 UTC
  (after the morning board, college and props builds) and Saturdays at 17:31 and 21:31 UTC, in 4
  shards per board. It commits only to the **`shadow-log` branch**: `<league>/<season>_w<WW>.csv.gz`
  (long format `built, col, kind, key, qty, value`; live in full, every other column only where it
  differs), `runs.csv` (one line per run and board, including how well the shadow's live build
  matched the published board), `runs_columns.csv` (each column's result per run) and `params/`.
  Separate from the board builds: it never writes `docs/` or `main`, and a red run never stops a board.
  A `prep` job downloads the inputs once for every shard: the raw data, and for college the live
  inputs (ESPN/CFBD lines, wind forecasts, starting QBs) recorded once by
  `scripts/shadow_cfb_build.py` and replayed by every college build. The reach check's college
  build runs `--offline`, which drops those inputs and matched the published board on only 83% of
  numbers (Dec 4 first run); shards that fetched on their own also drifted apart (91%). Even with
  the same inputs, runners can differ in the last rounded digit (Dec 4, 7 PM UTC: about 1 college
  number in 12, by 0.01 pt or 0.1 yd), so each column is stored against the baseline built on its
  own runner (`live@<k>` where it differs from shard 1's `live`, plus a `shard` row), and
  `shadow_read.py` compares it with that baseline. The two Dec 4 runs before this were re-based on
  shard 1's baseline and carry that small drift in shards 2-4.
- **When it runs, and the kickoff guard (second review F6, Dec 23, 2026).** GitHub started the 13:31 UTC run 4 to 8
  hours late (17:53, 21:46 and 19:58 UTC on Dec 20-22), so of the 44 NFL games from Dec 4 to 21 only 7 had a build
  within 6 hours of kickoff. The **Watchdog** now starts it: the daily run of both boards from 40 minutes after
  13:31 UTC, and a run of one board 65 minutes before each NFL and each college Playoff kickoff (never a bowl; no
  Odds API credits). That is late enough for the inactives, which are merged about 75 to 55 minutes before kickoff.
  A late scheduled daily run cancels itself when that day's already worked (the `gate` job). The run-name ends
  "(both)", "(nfl)" or "(cfb)", which is how the Watchdog tells what a run covers: keep it.
  *The guard:* a build drops a game's market line at its kickoff, so a column built after it differs from live for
  that reason alone. `merge` leaves out of a run any game that kicked off before its last shard finished (named in
  `runs.csv` `notes`), and `shadow_read.py` then uses the run before. Runs before Dec 23, 2026 had no guard.
  *In a recheck:* `shadow_read.py` prints how old the builds were at kickoff; report that line beside the verdict.
  "Game-day" numbers before Dec 24, 2026 were mostly half a day old.
- **Drift control (Dec 7, 2026).** Each shard builds one more column last, `noop@<k>`: the baseline
  again with nothing switched. It should differ from the baseline nowhere; any number it changes is
  drift (an input that moved between builds in the run), and `shadow_read.py` marks those numbers
  `drift` in that shard's columns (`--drop-drift` leaves them out; a recheck reports the count). The
  drift found Dec 5 (8 NFL game totals and about 16 QB passing projections moving in columns that
  can't touch them) was the wind and rain forecast, fetched again by every NFL build: with
  `SHADOW_NET` set (shadow builds only), `nflmodel/weather.py` saves the first build's forecast to
  `SHADOW_NET/nfl_weather.json` and every later build in the shard reads it. Board builds don't set
  `SHADOW_NET` and always fetch. Runs before Dec 7 have no control: restrict them to the rows the
  switch can touch (Project doc `claude/shadow-drift-finding-2026-12-05.md`).
- **`match_published` in `runs.csv`** compares the shadow's live build with the board as last
  committed. It is high right after a board build (99.6% for NFL at 12:29 PM ET on Dec 4) and lower
  when the inputs have moved since (60% at 2:15 PM ET, when the board was 4 hours old; totals and
  receiving projections differed most, most likely updated weather and injuries). It measures input
  freshness, not a broken shadow: live vs a column is
  always the same inputs on the same runner. It is not run after each hourly market refresh (a full pass is about 40 rebuilds); the raw model
  number and the weight are logged so a recheck can re-blend at any line, including the close.
- **Reading it:** `scripts/shadow_read.py` (`git worktree add ../shadow-log shadow-log`): live vs one
  column per game, player, prop or leg, with snapshot rules `last` (last build before kickoff),
  `friday` (bet-time) and `hours:N`. It does not join results; the recheck does.
- **College receivers are priced with their reception share (Outstanding tracker L18, Jan 1, 2027).** `extract` passes the college
  board through `cfbpropboard.with_target_share`, as the Props page and the Parlays legs do; without it every receiver's share was 0 and
  his chances were squeezed toward 0 or 1. Runs from Dec 4, 2026 until that fix logged receiving-yards and WR/TE anytime-TD chances
  (`p_over`) wrong in every college column. A build listed in the branch's `corrections.json` has been priced again from its own logged
  projections (`experiments/l18_reprice_college_shadow.py`, once, with Ryan's OK). `mu`, the `player` rows and the NFL log were right.
- A new provisional row gets a column automatically once its flip works (`whats_live_reach.py
  --static`). A row in the `waiting` list (`"status": "waiting"`, fix D3) gets an "on" column; moving
  a live row there (fix D4, Dec 4, 2026: NFL win chance C, NFL passing history, role-change spread)
  flips its column from off to on. `fitted` rows are live and get "off"
  columns like `applied` rows.
- Coverage starts when the Action first runs (Dec 4-5, 2026): NFL weeks 14-18, college championship
  week and bowls. Games before that are scored the old way (backtests, the forecast log); the
  January recheck documents say which window each row uses (fix D2).

## One site: the shared bar and the dark look (Nov 26, 2026)

- +EDGE is one site with one bar and one look (plan: Project doc
  `claude/plan-one-site-redesign-2026-11-25.md`). Pages load the bar as
  `<script src="/site-bar.js" data-shell="2"></script>`; its sections and pages are `SECTIONS` in
  rhyman7.github.io's `site-bar.js`. A page does not carry its own links to other sections.
- **Dark, with the dashboards' graphite and Archivo:** page `#131416`, panels `#1b1d21`, raised
  `#24272c`, rules `#353a42`, text `#f2f1ee`, secondary text `#9da2ab`, good `#4ade80`, bad
  `#f87171`, caution `#fbbf24`. Headings are Archivo, condensed (`font-stretch`), not Big Shoulders
  Display. Moved so far: Recommended, What's live (through `scripts/whats_live.py`), Parlays
  (`site/parlays.html` and its copy in `docs/`), the Weekly Review (already dark) and the manual
  (dark on screen since Nov 26; its print rules and PDF stay black on white. Its screenshots were
  re-shot dark, with the shared bar, for the sixth edition the same day).
  The two value boards moved the same day (below).
- **The value boards (Nov 26, 2026).** `site/template.html` has one colour set, the graphite above,
  in `:root`; it no longer follows the device's light or dark setting. The field keeps its turf and
  chalk. `--display` is Archivo, written `extra-condensed` inside each `font:` shorthand (the
  shorthand takes the keyword, not a percentage). A general `@media print` block right after `:root`
  puts the light colours back, so every print view and the best-bets and leans PDFs stay black on
  white.
- **The boards' own bar is the fallback only.** With the shared bar on (`html.wgb-shell-on`) `.bar`
  is hidden and the shared bar's second row lists the sections; the board's bar shows only when
  `/site-bar.js` does not load (a page opened from disk). A new board section is added to both the
  template and `SECTIONS` in rhyman7.github.io's `site-bar.js`.
- **"This Week's Matchups" is off the menu but its addresses still work** (`#matchups`,
  `#matchups/<id>`, `#matchups/<season>_w<week>...`): the dashboards' game packets print from them
  and Past weeks links each game and week to them. Do not remove the view without moving both.
- **Print views and documents stay black on white:** the Recommended weekly report
  (`body.report`), anything under `@media print`, and the PDFs. A page that turns dark resets its
  colour tokens to light inside those.
- Parlays' own green header with links to the boards is gone: the shared bar does that job.

## Week names and times on the boards (second review F35, Dec 29, 2026; Ryan's OK, option A)

- **Week names come from one helper, `wkName(w)` in `site/template.html`** (the college template is
  made from it). It gives the matchup dashboards' names: NFL weeks 19-22 are "Wild Card",
  "Divisional", "Conference" and "Super Bowl" (rhyman7/nfl `common.js` `PLAYOFF_NAMES`), and college
  week 20, the postseason, is "Bowls & Playoff" (rhyman7/cfb `app.js` `weekName`). Every other week is
  "Week N". It is used everywhere a board names a week: titles, the week pickers, game notes, the
  matchup view, print headers, and past weeks in the record and archive tables. Never write
  `"Week " + n` on a board; `wkIn(w)` is the same inside a sentence ("the Wild Card round"). If a
  dashboard renames a round, change the helper in the same task. The numbers 19-22 assume an 18-week
  season, as the dashboard does.
- **The Weekly Review, Picks record and Parlays pages use the same names** (L7, Jan 2, 2027; Ryan's
  OK). Each is a plain page, so it carries its own copy of the helper, `wkName(lg, w)`, in
  `review/index.html`, `docs/recommended/index.html` and `site/parlays.html`; `wkMid(lg, w)` is the
  one for the middle of a sentence. A renamed round changes there too. The weekly pick reports and
  their PDFs take the names from the Picks page. The Picks chart's axis uses the dashboards' short
  names (WC, DIV, CONF, SB). Web addresses and file names keep the week number.
- **No board page shows UTC.** The data files keep UTC (`meta.generated`, `inputs.market`,
  `frozen_at` and the rest); `etStamp(s)` prints them in Eastern, "Dec 29, 1:55 PM ET", and a date
  with no time as "Dec 29". Every stored time a board prints goes through it. This is about what a
  page shows: schedules in rule files still follow "Schedule times" above.
- **`site/make_cfb_template.py` copies several template lines word for word.** When one of those
  lines changes in `template.html`, change the maker's copy too, or it stops with "expected 1 of
  this".
- Not covered by F35: the Parlays, Picks record and Weekly Review pages still write "Week N".

## The shared page frame on the boards (Nov 28, 2026)

Step 4 of the one-page-frame plan (Project docs `claude/plan-one-page-frame-2026-11-28.md` and
`claude/plan-value-boards-frame-2026-11-28.md`; Ryan approved the mockups and chose to keep Stake
on the bet line and to keep the sheet's groups). The rules are rhyman7.github.io's `DESIGN.md`
and the styles `/site.css`, which the template links before its own `<style>` so its own rules
can adjust them. **Display only: nothing here changes a number, a pick, what is listed or its
order.** Built in three pull requests; this section covers the first.

- **The frame.** On screen `.wrap` is the site's width (1280px, 22px sides; 16px on a phone,
  `--gutter`). Every rule of the frame sits in one `@media screen` block right after the line that
  hides the phone-only pieces, above the phone block, so the phone block can still override it.
  **Print is not touched.**
- **Games (`#hero`).** The title block (`wgb-title`: "Value Boards · NFL", the `h1#title` that
  `renderHero()` sets to "NFL value board, Week N", one sentence, the link to the manual), then
  one controls row (`.hero-controls`: Week, Price bets from, Bankroll, and on the right Download
  the best bets and Print view), then the summary (`.words`).
- **The summary is the same at every size:** three numbers (`#lede-stats`, each with a line under
  it: how many bets, across how many games, which pick and book) and one line (`#lede-short`);
  the paragraph (`#lede`) opens from "Read the full summary". `renderHero()` fills all of them
  from the same values. **Second number, "Beat Pinnacle" (Dec 18, 2026, Ryan's option A; was
  "Clear break-even"):** the sides whose price at DraftKings, FanDuel or Kalshi beats the sharp
  book's no-vig line (`beats_sharp` with `sharp_ev > 0`, from `slate.bet_books`), with how many
  clear the 1% a price bet needs under it. The paragraph opens with the same count and the best
  such price, then says in one sentence how many sides the model's own numbers clear break-even
  on, and that no stake is sized from them. It no longer counts the model's claims as the tile's
  number (with the haircut at 0 nothing is staked from them), and the anchor sentence no longer
  repeats the beats-sharp count.
- **The section buttons (`#jump`) are a row of tabs on a computer** and the sticky strip on a
  phone, as before. They are built from each section's heading, so a new section still gets one.
- **Week, Price bets from and Bankroll moved from the Games view into `#hero`.** Their ids are
  unchanged. The two Model leans buttons stay in the Bet sheet's head.
- **The other views** (Players, Props, Past weeks, Team ratings, the manual) open with their
  first heading as the title block: a `wgb-eyebrow` and the heading as `h1.wgb-h1` inside
  `.section-head.page-head`; ids are unchanged. Model record has a title block of its own above
  Live record. A game's own page, Best bets, Model leans and the matchup views are unchanged.
- **One line per bet (pull request 2, Nov 28, 2026; Ryan chose to keep Stake on the line and to
  keep the sheet's groups).** On screen each bet sheet row shows pick, where, EV per $1, the
  timing verdict as a pill (`td.v`; green only for "Bet now", `.verdict.go`), Stake and a
  **Details** button (`moreBtn()`, `td.more-cell`); Details opens the row's three long columns
  (`tr.open`) under it. Line movement does the same with its teaser leg and record. Rules:
  - **The cells are the table's own, laid out as a grid, on a computer and on a phone.** Nothing
    is added or left out; the print table is the plain table. The verdict used to open the
    "Line and timing" cell and is now its own cell before it, so the sheet has eight columns
    (Pick, Where, EV per $1, What the model's number is made of, When, Line and timing, Record of
    this kind, Stake) plus the button cell.
  - **Placing is by position** (`:nth-child(n)`), in two blocks of `site/template.html`: the
    phone block near the top and "One line per bet" (761px and up) after the sheet's base rules.
    **A column added, removed or reordered in the bet sheet or line movement means updating both.**
  - Each group keeps its heading and order; its note folds to one line with "Read more"
    (`.tier-note`, `.tier-more`). The Bet sheet's and Line movement's own notes fold to two lines.
  - The check for a change here: dump every row's cell text (hidden cells too, without the
    button) from the page built from `main` and from the branch; the rows must match exactly.
- **College:** the eyebrows and titles are swapped by `site/make_cfb_template.py` ("the shared
  page frame's title blocks").
- **Checks for a frame change** (besides "Checks before merging"): read the text of the bet
  sheet, line movement, best prices, the game cards and the players, props and ratings tables
  off the old page and the new one and compare them (they must match exactly, on both boards);
  render `best-bets.pdf`, `model-leans.pdf` and the matchup views the game packets print from,
  from `main` and from the branch, and compare page by page (identical).
- A browser print of a game's own page is not one of those: its charts are drawn for the
  screen's width, so on the wider frame they print a little shorter.

### The side pages (step 5, Nov 28, 2026)

Recommended, Parlays, What's live, the manual and the Weekly Review sit on the same frame.
**Display only, and screen only: every rule is inside `@media screen`, so nothing printed
changes** (the manual PDF, the Recommended weekly report and the Weekly Review's printed pages
were compared page by page before and after and are identical).

- **Recommended** (`docs/recommended/index.html`), **Parlays** (`site/parlays.html`, copied to
  `docs/parlays.html`; keep the two identical) and **What's live** (`scripts/whats_live.py`,
  which writes `docs/whats-live/index.html`; change the script, not the page) link `/site.css`
  before their own `<style>` and open with the title block (`wgb-title`, `wgb-eyebrow`, `wgb-h1`,
  `wgb-lede`). Recommended's rules are scoped `body:not(.report)` so the weekly report
  view is untouched. Parlays' "How to read this page ↓" link goes to its own How tab (`#how`; the page
  listens for the address changing). What's live headings are sentence case.
  **Titles (two-part redesign step 4, Dec 16, 2026):** each eyebrow names the half the site bar files
  the page under: the boards "Value Boards · NFL/CFB", Model record and Past weeks "Results · NFL/CFB",
  Parlays "Picks", Recommended (the Picks record) "Results". No "New here?" link to another page (the
  bar's Learn tab holds the Manual); a jump to the page's own help reads "How to read this page ↓".
- **The manual** (`docs/manual/index.html`) keeps its reading column (760px) inside the site
  width, left aligned; its cover is the title block, and the "Learn" label is hidden in print.
  Since Nov 30, 2026 it is in the +EDGE look (`data-look="edge"`; Learn mockup approved by Ryan),
  screen only: navy colours, tiles under the cover (edition, chapters, screenshots, the PDF; read
  from the cover and the first "What is new" box), the contents as chapter cards grouped by topic
  that link to each chapter (chapter headings get ids `ch-N` on screen), and the earlier editions'
  notes folded. The contents list stays in the page for print; "Contents" reads "Chapters" on
  screen only. Print is pixel-identical (all 66 pages compared against main). A new chapter needs
  no change unless it should go in a different group (`GROUPS` in the page's last script).
- **The Weekly Review** (`review/index.html`) uses its own rules rather than `/site.css`. Each
  page function returns the breadcrumb (the section label), the heading and the one-sentence
  lede first, then `weekStrip()` as the controls row (the review's links and the week strip,
  without the "Weekly Review" name, which the site bar and breadcrumb already carry). A game
  page gets a screen-only heading (`h2.pg.scr`, "AWAY at HOME, Week N") above the scorebug.
  The landing page is left aligned with a "Results" label. `.scr` marks anything shown on
  screen only; the print rule hides it with `.topbar`.


### The sweep (step 7, Nov 28, 2026)

- **Browser tab titles: "Page · +EDGE"**, sentence case. The boards are
  "NFL value board · +EDGE" and "College value board · …"; a game is
  "AWAY at HOME · NFL value board · …"; best bets is "NFL best bets, Week N · …". The strings
  are in `site/template.html` and `make_cfb_template.py` swaps each one for the college board,
  so **a title changed in the template must be changed in its `sub(...)` line too**. Parlays,
  the manual, the Weekly Review and this repo's landing page follow the same pattern.
- **Every page has a main landmark.** Parlays, What's live and the manual carry `role="main"`
  on their wrapper; the Weekly Review's `.page` divs do too, and its page heading (`h2.pg`) is
  marked `role="heading" aria-level="1"` (the tag stays `h2` so the print rules still match).
- The Weekly Review's small labels (`.tag`, `.league-tag`, `.wk-label`) are 13px in the lighter
  grey on screen; print is as before. Its landing page links to the two boards by name, not to
  "Weekly Value Boards".


### The sweep, round 2 (step 7, Nov 28, 2026)

Ryan's choices: labels and notes up to 13px, buttons and controls to 44px on a phone, filters
that stay in view, and a Back to top button (which comes from the shared `site-bar.js`).
**Display only and screen only: every printed view and PDF was compared and is unchanged, and
the document views (`.bb-doc`: best bets, model leans) are not touched.**

- **Boards (`site/template.html`, block "The sweep, round 2"):** column heads, the "typical" and
  "floor" lines, tags, result chips, game-card labels and notes are 13px (`!important`, because
  their own rules are spread through the file; add a new small label class to that list).
  Numbers keep their size. On a phone the switches, sort buttons, section tabs, boost and teaser
  boxes, "Read more" buttons and fold-out summaries are 44px tall. On a computer the Players
  and Props filter rows stick to the top while the table scrolls.
- **Side pages:** Recommended (not the weekly report), What's live (in `scripts/whats_live.py`),
  the manual, the Weekly Review and Parlays each carry a short block doing the same for their
  own small labels; Parlays' selects, inputs, tabs and button are 44px on a phone.


## The +EDGE look (Nov 29, 2026)

Step 4 of the site redesign (Ryan approved the value board mockup on Nov 29, 2026). Both boards opt
in with `data-look="edge"` on the site bar's tag in `site/template.html` (the hub's `site-bar.js`
then sets `html.edge-look` and `/site.css` brings the navy tokens), the same switch the matchup
dashboards use. **Display only and screen only.** Nothing changes a number, a pick, what is on the
bet sheet or its order, a stake, the generator, `data.json` or any Action.

- **Where it lives.** One CSS block ("The +EDGE look") at the end of the template's main `<style>`,
  and one script block of the same name just above `rerenderGames` at the end of the page script.
  `renderGames()` ends with `edgeGames()` and `renderMoves()` ends with `edgeMoves()`. Every function
  in the block is named `eg...`, uses `var` or `function` (not `let`/`const`, because `renderGames`
  can run before the end of the script), and returns at once when `html.edge-look` is not set. The
  college template gets it through `make_cfb_template.py` as usual.
- **Colours.** On screen, `html.edge-look` remaps the page's own tokens (`--page`, `--surface`,
  `--raised`, `--rule`, `--ink*`, the field's `--turf*`, and `--flag` to the logo green). Print keeps
  the light tokens from the general `@media print` block. The chart note says "green dot" on screen
  and goes back to "yellow dot" for print (`egDot`, on `beforeprint`/`afterprint`).
- **Games view.** On screen the sections run: bet sheet, line movement, Model against the market,
  Games, then Teasers, Price a boost and Best prices as folds that open from their heading (the
  `#jump` pills follow the same order and open a fold). On a computer (1100px and up) line movement
  is a sticky rail beside the rest. The DOM order is unchanged, so print is too.
  - **Bet sheet:** one card per bet (`#eg-bets`), in the sheet's groups and order, with the chance,
    Fair odds, EV per $1, the book it is taken at (the sheet's Where column), the timing verdict and
    the stake. `#sheet` (the table) is hidden on screen and still prints. **A card agrees with its
    stake (review item B3, Dec 18, 2026, mockup approved by Ryan):** `stakeEdge()` gives the chance
    and EV the stake was sized from. A bucket-staked opener or wind bet shows "Bucket chance" (the
    sharp line's chance at the book plus `bucket_lift`) and the bucket's EV at that price
    (`sheet.bucket_ev`, the Best Bets `claim_basis` "bucket"), labelled "bucket record" with
    Pinnacle's EV beneath; a price bet at the book that beats Pinnacle shows "Pinnacle chance" and
    EV vs Pinnacle; model-sized bets keep "Model chance" (called "True prob" until Dec 19, 2026, review item B16) and record-adjusted first with the model's
    claim under it. The bet sheet table and the Best bets PDF's EV column use the same number for
    bucket bets. A staked bet the line has moved 1+ point against says "Line moved against", not
    "Wait, or size down" (whether that should cut the stake is review item I1). The hero's third
    tile and the phone summary are "Top bet on the card": the staked card bet with the best edge
    it was staked on, never a model-only claim (until Dec 18 it was "Best, model's claim").
  - **A bet's details** open from its card: the four numbers, the verdict and stake, every book's
    price, how the line has moved (the bet's `slate.moves` row), the alternate lines from the game's
    `alts` (`*_proj`, market-adjusted; price and EV only at the posted line) and the model's
    inputs (`why`), with a link to the game's own page.
    **The panel's chance, fair odds and EV are the card's (second review F14, Dec 29, 2026; mockup shown
    to Ryan):** `egDetails` reads `stakeEdge()` exactly as `egBetCard` does, so a bucket-staked bet
    leads with "Bucket chance" and a price bet with "Pinnacle chance", and the model's own chance,
    fair odds and EV sit as the small line under each. Until F14 the panel showed the model's alone,
    so a staked wind under read +9.4% on its card and -1.9% in red in its panel, beside "Bet now".
    A bet with no stake basis (`stakeEdge` null) keeps "Model chance". The "Alternate lines" card in
    the panel is still the model's, and says "market-adjusted". Change the card and the panel together.
  - **Line movement:** each bucket side as a track from the opener through now to the model, with
    the teaser leg and the bucket's record under it. The edge table is hidden on screen; "Other
    sides" stays as it was.
  - **Game cards:** the team block in its colours with the nickname, and a win-chance bar.
- **Team blocks** come from `meta.colors`: the primary lettered in the secondary; a near-black
  primary (NE, SEA, LV) shows the secondary instead, because it vanishes on navy.
- **Checks for a change here:** print `#games`, `#bestbets`, `#leans`, `#matchups` (Print all) and
  `#ratings` from the page built from `main` and from the branch with the same `data.json`, and
  compare page by page. The documents and the matchup views must be identical. A browser print of
  the Games view differs only in the field chart's size, which is drawn for the screen's column
  width (as on a game's own page).

### Picks record and Parlays (Nov 30, 2026)

Ryan approved the "Picks" mockup on Nov 30 ("Go"). Both pages opt in the same way (`data-look="edge"`
on the site bar's tag). **Display only and screen only**: no number, rule, track or price changes.
Both take `edge-look` off `<html>` on `beforeprint` and put it back on `afterprint`, so every
printed page is as before (checked page by page against `main`).

- **Picks record** (`docs/recommended/index.html`): the record view only. `reportPage()` takes the
  look off (a week's report is a print document), and `recordPage()` puts it back. `egRecord()` adds
  a running-total chart ($10 on every graded pick in kickoff order, a bet on two tracks once; Both,
  NFL, College), the tracks as cards (a ring toward 100 graded picks, closing line value first, and the track's own
  running total) and the weeks as bars with their report and PDF; `drawOpen()` adds open picks as cards by
  day. The tables they stand in for stay in the page as `.eg-print-only` (hidden on screen, printed).
  The weekly report PDFs are rendered from the file, where the site bar does not load, so they are
  never in the look.
- **Closing line value labels name their unit, and the top tile skips started games (second review F48, Dec 29, 2026; Ryan's OK).** On both boards and the Picks record a closing line value that is a return reads "CLV per $1" or "Closing line value per $1" (tiles, table headers, the track cards); the one figure in points, the "Against opening lines" tile and its table column, reads "Closing line value, points of line". Section headings and running text keep the bare name. A new CLV label names its unit the same way. The Prop Ladder's Results page gives it in points of chance and says so in its own box. "Top bet on the card" and its one-line summary read only games still to play (`toPlay`, by kickoff); with none left they say "nothing staked on games still to play".
- **Parlays says "Chance of cashing" (second review F20, Dec 29, 2026; Ryan's choice).** The cards' first tile and the "Rank by" chip used to read "True prob"; they now use the phrase the page already had for the same number. Not "Model chance": most leg chances come from market prices. The tiles are flex columns so the numbers line up when that label wraps on a phone.
- **Parlays suggests no stake without a boost (second review F30, Dec 30, 2026; Ryan's dated decision).** `stakeUnits()` returns 0 when no boost is entered, and the card and the Builder say "none without a boost" (`stakeText()`). Boosted stakes are sized as before. Reason: the finder's unboosted best 2- and 3-leg picks claimed about +11% (NFL) and +13% (college) and had returned -11% and -5%. It comes back to Ryan if, in either league, those picks graded since then return more than zero by at least one standard error (`return_se`) over 100 or more graded; `parlaylog.stake_hold` keeps the count in `record_<league>.json` under `stake_hold` and the build log says when it is met. Nothing turns it back on by itself.
- **The Parlays record's ± counts suggestions that share a game together (F30).** `parlaylog.return_se`: two rows are linked when any game is in both; the wider of that error and the plain one is shown. The return, grades and logs are unchanged.
- **Parlays** (`site/parlays.html`, copied to `docs/parlays.html`; keep them identical): the tabs as
  chips; League, Legs, Book, Rank by and the leg kinds as chips that set the form's own controls
  (`egSetup()`, `egSync()`), the rest of the form behind "More filters" (boost settings always
  show); each parlay card gets True prob, Fair odds and the price (`egCardTop()`), a track of the
  price against Needs, "EV per $1" (the card's Value) and a True prob bar on each leg; a slip bar
  opens the Builder. New pieces are `.eg-only` (never printed).

### Results: Weekly Review, Model record and Past weeks (Nov 30, 2026)

Ryan approved the "Results" mockup on Nov 30 ("go"). **Display only and screen only**, the same opt-in.

- **Weekly Review** (`review/index.html`): takes `edge-look` off on `beforeprint` like Picks. The
  home cards drop the league logos (also in print: the no-logos rule) for a plain badge and a
  season sparkline. A week page leads with `egWeek()`: four tiles, the notes ("Read the rest"),
  one card per game with the model, the market and the result on one number line (`egLine`), a
  filter, the season bars and "Who was closer". The old tiles and rows stay as `.eg-print-only`.
  The week strip gets a green or red mark from the spread-side record.
- **Model record** (`site/template.html`, `egModel()` in the +EDGE script block, `#eg-model`): a
  verdict from the ledger's closing line value against two standard errors, four tiles, the
  running units of every graded flagged bet (or only those on the sheet at kickoff), one card per
  kind with its CLV ± one standard error and the stake rule's tag, the Best Bets weeks as bars and
  the backtest's margin miss. The tag comes from `clvStakeRule()`, the same function the CLV table
  uses (`CLV_N`, `CLV_Z`); keep it shared. Live record, Closing line value and Best Bets record
  fold under their headings (`egFold`); the backtest sections are as they were.
- **Past weeks** (`egWeekMarks`, `egHistWeek`, `egHistPlayers`, called from `historyView`): a dot
  on each graded week, the games as cards (`#eg-hist`), the 14 biggest player misses on the main
  yardage stat as projection-against-actual tracks (`#eg-hp`, "Show all" for the rest). Both
  tables sit behind "Show ... as a table" (`.eg-tblwrap`, opened by `.eg-more[data-eg-tbl]`) and
  print as before; the season sections fold.
- Checks: the boards' `#model` and `#history` print identically to `main`; the Weekly Review's week
  and game pages too, and its home page differs only by the logos.

## Site structure

- `docs/index.html` and `docs/cfb/index.html` are **generated**. Don't edit them by hand;
  edit the template and rebuild:
  - NFL: `site/template.html`, built by `python run.py` (`--no-backtest` for a quick refresh)
  - College: `site/cfb-template.html`, which is itself generated from the NFL template by
    `python site/make_cfb_template.py`. Change `site/template.html`, then re-run that
    script; if it stops, fix the college substitution it names rather than editing
    `cfb-template.html` directly.
- The pipelines inject the week's data into the template in place of `/*__DATA__*/null`;
  keep that placeholder.
- `docs/archive/` holds each week's predictions frozen at kickoff. Never rewrite past weeks.
  Grading adds the results: the final score, each bet's result, and under `actuals` the whole
  box score (every player with a touch; one not projected before the game carries his name,
  pos and team), with `full` listing the games whose actuals are complete. The Update Actions
  fill `full` in for any graded game still missing it. `index.json` carries each week's record
  and, as `pmiss`, the player projections' average miss and bias by position and stat
  (`nflmodel/archive.player_misses`), which the Past weeks page's **Season to date** sections
  read, so the page never has to load every week's file for the season view.
- Both boards share the same sections and anchors, in this order:
  Manual `#manual` | This Week's Matchups `#matchups` | Games `#games` | Players `#players` |
  Props `#props` | Past weeks `#history` | Team ratings `#ratings` | Model record `#model`.
  The site bar above the nav links to the other board (the nav's own link came out Nov 20, 2026).
- **The manual (both boards): `#manual` and `docs/manual/`** (Oct 31, 2026). The Value Boards
  manual lives once, in `docs/manual/` (`index.html`, its screenshots in `img/`, and
  `Value_Boards_Manual.pdf`), hand-made, not generated by a build: the Update Actions never
  touch it. Each board's Manual view loads it in a frame sized to its content on first open
  (`openManual()`; the college page points one folder up, `../manual/`), with buttons to
  download the PDF and open it on its own page. A new edition replaces those files through a PR. To make one (fifth edition, Nov 11, 2026): serve the repo root, run `python scripts/manual_shots.py` (it re-shoots every screenshot in `docs/manual/img/` from the built pages; one entry per image in `SHOTS`), rewrite the captions, the two "How I read" boxes and the dated sentences in `index.html` from what the new screenshots show, then render the PDF from the page with Chromium (`page.pdf(prefer_css_page_size=True, print_background=True)` after setting every image to load eagerly). Say on the cover which day the screenshots are from. **Sixth edition (Nov 26, 2026):** adds chapters 20 to 22 (the Recommended list, the Weekly Review, and the site, the menu and the phone app), corrects the Kalshi and college Props passages, and re-shoots all 28 screenshots from the dark boards with the shared bar in them (serve the hub's `site-bar.js` at the root and this repo under `/fb-value-board/`, then `--base http://localhost:<port>/fb-value-board`; the pictures were taken from pages built locally from `site/template.html` and the day's `data.json`, with Archivo installed so the font matches the live site). Captions, the worked examples and every dated figure were rewritten from that day's pages. Backtest figures in the running text that no picture shows were spot-checked, not all re-derived. **Dec 13, 2026 text update (H-D1, BetMGM not your book):** a "Changed since the sixth edition" box and corrected passages in sections 1, 3, 4, 8 and 14; screenshots not re-shot (they predate the "Not your book" tag); the PDF re-rendered from the page. A text-only update like this adds a dated "Changed since" box rather than a new edition. **Dec 16, 2026 (fix G11):** the boost fold on both boards (`site/template.html`, `.promo-tips`) carries a fixed rules-of-thumb note on where profit boosts, free bets and no-sweat bets are worth most (sources: `claude/profit-boosts-evidence-2026-12-03.md` and the Dec 10 review's E2 tables); the Manual's section 5 and its "Changed since" box say the same. It is static text, not a ranker: build the ranker only if Ryan says free bets or no-sweats come weekly (decision of Dec 15, 2026). **Dec 18, 2026 (review item B2):** section 3's verdicts table drops the side-alone "Bet now" and "Can wait" and adds "No timing call"; a line in the "Changed since" box; the PDF re-rendered from the page. **Dec 19, 2026 (review item B9):** section 14's Best Bets record paragraph says the headline counts bets with a stake; a line in the "Changed since" box; the PDF re-rendered from the page. **Dec 22, 2026 (review item I26):** section 5's boost calculator passage covers the book's line, team totals, first halves and props; a line in the "Changed since" box; the PDF re-rendered from the page. **Dec 29, 2026 (second review F20; Ryan's OK on the wording):** the Manual no longer teaches betting a held kind. Three lines lead the "Changed since" box (kinds tracked at no stake: college price bets since Dec 13, team-total and first-half price bets since Dec 17, NFL opener bets since Dec 19; the Kalshi ceiling's two prices, F15; the boost calculator with no boost entered, F29). Corrected passages: section 1 (the opener paragraph and "The one sentence to remember"), section 2 (the closing-line guard and Kalshi), section 3 (the opener row, Where, Stake, the "Bet now" verdict and a new "Tracked, no stake" verdict), section 4 (read the Stake tag first), section 5, section 8, section 15 (a "Price bets: tracked, no stake" row), section 18 (Sunday night to Tuesday), the Prop Ladder sentence ("model chance") and the Dictionary ("Kalshi ceiling", a new "Tracked, no stake" entry). Screenshots and their captions are not re-shot or reworded; the PDF was re-rendered from the page (70 pages). **Dec 30, 2026 (the board's teaser price):** sections 2, 4, 5, 7 and 18 and a line in the "Changed since" box; the PDF re-rendered (71 pages). **When a hold starts or a release rule passes, update these passages, the Dictionary entry and Start here's "Tracked" entry (rhyman7.github.io) in the same task.**
- **Best bets (both boards): `#bestbets` and `best-bets.pdf`** (Oct 30, 2026). The week's card
  on one document, built from the whole board by `renderBestBets()` in `site/template.html`:
  the Bet sheet's bets in tier order with book, price, EV, stake, why and when; the 6-point
  teaser legs that clear at the board's two-team price and the best pairs; the week's prop flags (NFL; book disagreements when none
  are flagged); the bucket records and the disclaimer. The Bet sheet's head links to it
  (**Download the best bets (PDF)** and **Print view**), the landing page's cards link the
  PDFs, and the view's own buttons are Download PDF, Print and Back. Printing uses the
  portrait `#bb-page` style, switched on by `route()` only for `#bestbets`, and the
  `html.bb-print` rules (black on white, nothing but the card). The PDFs
  (`docs/best-bets.pdf`, `docs/cfb/best-bets.pdf`) are rendered by `scripts/build_pdf.py`
  (Playwright Chromium, from the generated page on disk) in the Update Actions after each
  build and committed with `docs/`; a render failure never stops the build. They show the
  board's first listed week at a $1,000 bankroll; the Print button prints whichever week and
  bankroll the reader has selected. `#bestbets` is not a nav section (the nav order above
  stands); don't add it to the landing page's section lists beyond the PDF link.
- **Model leans (both boards): `#leans` and `model-leans.pdf`** (Oct 31, 2026). The model's
  opinions that are not bets, on their own document so the card holds only bets
  (`renderLeans()`): on the NFL board the model-tier sides (no stake while the haircut is 0;
  they are off the Bet sheet and the Best bets card, `ON_CARD` in the template), and on both
  boards every game's market, model and adjusted numbers with the board's lean. The Bet
  sheet's head has **Model leans, not bets (PDF)** and **Print the leans**; the landing page
  links both PDFs; `scripts/build_pdf.py` renders it beside `best-bets.pdf`. Printing uses
  the same `#bb-page` / `bb-print` rules. Not a nav section.
- **Record-adjusted EV (both boards, Nov 11, 2026; Ryan approved the mockup).** Every bet carries `ev_rec` and every book quote `ev_rec`: the EV at the chance the stake is sized from (`bets.stake_prob`, the model shrunk toward the anchor's no-vig number by `meta.haircut_factor`). Wherever the page shows an EV that comes from the model (`evPair` / `evRecOf` in `site/template.html`: model-tier rows on the Bet sheet and the Best bets card, Model leans, a game's price table, its headline sentence, the Games lede, the chart hover) the record-adjusted figure leads and the model's own claim sits under it as "model +x%". Opener and wind rows show both in small type, because their Record column is what leads. Price-beats-Pinnacle figures need no model and are unchanged, as are stakes, sorting, tiers, the ledger and `ev` itself. With the haircut off, on the raw-model basis, or on data without the field, the page shows the model's EV as before. Keep the wording honest: the note says the share is "not yet distinguishable from zero" while the factor is under two standard errors.
- **The boost calculator judges on the sharp number alone (both boards, review item I12, Dec 19, 2026; Ryan approved the mockup).** `renderBoost()` in `site/template.html` prices a boost against the anchor's no-vig chance only (at the book's own line since I26, next bullet): "+EV against the sharp number: bet up to the book's boost cap" or "no bet". The model's chance is shown in grey, "not used for stakes"; no Kelly stake is sized from it, because both boards stake the model at 0 (`HAIRCUT_CAP`). If a board's `HAIRCUT_CAP` is ever raised above 0, a model-sized stake here comes back only by its own dated decision (`claude/fix-decisions.md`, I12). `tests/test_boost_box.py`.
- **The boost calculator prices the book's own line, derivatives and props (both boards, review item I26, Dec 22, 2026; Ryan approved the mockup and option A).** Picking DraftKings, FanDuel or Kalshi fills in its line and price from the board; both can be typed over. Each option carries what its chance is measured against (`ref`), and **only "sharp" may say "+EV" or "bet up to the cap"**:
- **The boost calculator with no boost entered, and pushes (both boards, second review F29, Dec 29, 2026; Ryan approved the mockup and the push correction).** "Bet up to the book's boost cap" needs a boost in the box. With the boost blank and a price that beats the sharp number, the last sentence is the board's own stake at that book and line ("No boost entered: the card's stake applies ($6, 0.6 units)": the quote's stake, or the bucket's stake at the bucket's book), "No boost entered: tracked, no stake." when a release rule holds the bet (`noStakeWord`), or "No boost entered: no stake on the board at this price." The green chip needs a boost or a stake (F5). A price that is not +EV still reads "no bet", and a boosted one is unchanged. **Pushes:** the chances set pushes aside and a push refunds the stake, so the worth per dollar is multiplied by 1 minus the push chance at that line (`boostPush`: the board's own quote there; 0 for props, half-point lines and lines the board doesn't quote). About 9% off the figure at a spread of 3; the sign never changes. Display only: nothing reads the box. `tests/test_boost_box.py`.
  - `sharp`: spreads and totals from `g.alts` at the line entered (±7 points), moneylines, and team totals and first halves the sharp book quotes (`g.dladder`, `"q": true`).
  - `implied`: a team total or first half the sharp book doesn't quote. The full-game line's chance, "Estimate only".
  - `books`: a prop with both sides priced. The props file's `fo`, the same number the props table uses, "Estimate only".
  - `rung`: a prop with only one side priced (ladder rungs, touchdowns). "Rough estimate".
  `g.dladder` is written by `nflmodel/derivs.ladder` (both boards; market curves only, never the model's). It is page information: a failure prints a line and never stops a build, and it feeds no flag, stake or record. The week's props file is fetched only when Player prop is picked. Letting an estimate give a verdict needs Ryan's dated decision. `tests/test_boost_box.py`, `tests/test_derivs.py`.
- **Stale prices.** A price-tier row is greyed, and its verdict reads "Check the price",
  when the board's book prices (`meta.inputs.market`) are more than 3 hours old (`STALE_H`).
- **Same page pieces on both boards** (Oct 31, 2026): the Model record's "By part of the season" table (`backtest.by_week`, holdout seasons; NFL weeks 1-4, 5-9, 10-14, 15-18 and playoffs, measured on full-backtest runs) and the player card's "From chain to projection" box (`why.chain`, `why.recent`, and on the NFL `why.ml` for the stats the boosted step replaced) are in `site/template.html` for both boards, no longer college-only substitutions.
- **The Games view's order** (Oct 31, 2026): filters, **Bet sheet**, **Line movement**
  (`sheet.line_moves`: the opener-gap sides with opener, now, the share of the gap closed,
  status and the side's 6-point teaser leg; sides with no backtested edge folded under a
  details line), the boost calculator,
  **Teasers and alternate lines** (legs from `teasers`, the two-leg price entered by the
  reader; the per-game ladders are on each game's page under "Alternate lines and teasers"),
  then Model against the market, the game cards and Every price. The Model record view leads
  with **Live record** (the ledger), then the backtest with the holdout columns first. The
  Props view hides lines on players the board has ruled out and passing lines with no
  projection, and says how many. Every Props table column sorts (Nov 7, 2026), on what it shows: Game by
  kickoff, Stat in the dropdown's order, Range by its low end, DK/FD by the over price, Close by
  the move; a blank always sorts last.
- **Player outlook (Props section): `docs/props/outlook.json`** (`nflmodel/propoutlook.py`),
  written by **Update board** (from the data.json it just wrote) and by every props run, never
  by hand: each board player's median, 80% range and chance of reaching at least every number.
  The page's Range column and the outlook panel at the top of an open row read it; the panel
  says these are the model's chances, not bets, and gives the fair price. Keep that wording if
  the panel changes: the books have been the better forecast on props (PROPS.md).
- **Every-game floors (both boards): `players[].floor`** (`nflmodel/floors.py`, Nov 5, 2026),
  written by **Update board** and **Update college board** after the player projections, never by
  hand, for players already on the board only (no player is added for it). The most yards he
  reached in every game he played this season: current team only, a QB's starts only, early exits
  left out (NFL: snap share under half his median; college: touches under 40% of his median).
  Stats by position: QB passing and rushing; RB rushing, receiving and rush + receiving; WR and TE
  receiving; 3+ games. Flags (`floors.SHOW_FLAGS`, set by `experiments/floor_tag_test.py`): ⚠ tough
  defense, bigger underdog, new QB, wind; ▲ teammate out; blowout risk is off. Shown under the
  projections on Players, the Matchups team cards (this week only), the player card's "Every-game
  floor" box and the Props table's Floor column and ladder panel. **Display only**: it never feeds
  the model, the bets, the Bet sheet or the Parlays page, and the Props section never marks rungs
  under it (graded on 2025 rungs they lost about 9% per bet, PROPS.md "Every-game floors"). Keep the
  "information, not a bet" wording (`FL_NOTE` in the template) if the display changes. A floors
  failure never stops a board build.
- **The dashboards' Highest Floors pages** (Nov 7, 2026): rhyman7/nfl and rhyman7/cfb's Matchup Report
  (`scripts/build_report.py`) reads the floors from `docs/data.json` / `docs/cfb/data.json`: `players[]`
  `name`, `pos`, `team`, `game`, `status`, `proj.pass_att` and `floor.{pass,rush,rec,rr}` (`floor`, `g`,
  `avg`), plus the teams' `out` lists. Keep those fields or update the report in both dashboards.
- **Props `#props` is on both boards** (NFL from Oct 2026; college from Nov 7, 2026, Ryan's call),
  between Players and Past weeks. One section in `site/template.html`; `site/make_cfb_template.py`
  swaps in the college wording (not market-tested banner, the college pull times, the over-only
  rung note, "Off" for flagged bets). Only the Best bets card's props summary is still marked
  `/*NFL-ONLY*/` and cut from the college page (the script checks the number of blocks: update
  its count when adding one). Each page reads `props/` next to it, one file per week plus
  `index.json` and `outlook.json`:
  - **Times in these files are UTC (Dec 29, 2026, tracker item W11).** A row's `at`, a week's
    `priced_at` and the index's `updated` are written bare (`2026-12-28 13:43:36`; college to the
    minute) from the prop log's UTC clock. Each week file, pricing copy and index says so in
    `"times": "UTC"` (`propboard.TIMES`). The values keep their format: the pages read `priced_at`
    as UTC and print it in Eastern time, and `propboard.SHADE_FROM` compares it as text. A row's
    kickoff (`ko`) carries its own `Z`.
  - NFL: `docs/props/`, written by `nflmodel/propboard.py` on every props run from the
    append-only prop log. **Two views (Dec 9, 2026, Ryan's call):** the week files the page reads
    (`docs/props/<season>_w<WW>.json`, `"view": "latest"`) show each game's latest daily price run
    (its `flag` snapshot or a later `refresh`, whole, so the lines are the newest the books had; a
    flagged bet whose line is gone keeps its pricing row; a refresh line is settled from the
    player's graded stat, or, with no graded pricing row for that player and stat, from the box
    scores by `proplog.Settle`, fix H7). Their `summary`, `index.json`, the wind-under tag and grading stay on the
    pricing snapshot. `docs/props/pricing/<season>_w<WW>.json` holds the same weeks at the pricing
    snapshot only (`propboard.records(view="pricing")`, identical to the week files before Dec 9):
    the machine readers use it, so they stay where bets are decided. These are the Recommended
    list's prop unders (`recommended.PROPS`), the shadow columns (`scripts/shadow_columns.py`, incl.
    the E5 posted-player input). The dashboards' main lines (`dashfeed._lines`) read the page's
    files instead (Dec 9, 2026, Ryan's call: display only, and they then agree with the ladders, which
    already used the latest pull; a player's newest priced main line wins). Point any new reader that
    grades, records or tests something at `pricing/`, not at the page's files.
  - College: `docs/cfb/props/`, written by `nflmodel/cfbpropboard.py` in **Update college board**
    (after the build; a failure never stops it). It spends no Odds API credits: it reads the
    files the **College props** Action pulls (`data/props/history_cfb_live/`). The first time a
    line appears it appends one row to `data/props/cfb_prop_log.csv` with the books' prices, the
    books' vig-free chance (the Parlays page's college legs start from it; on two-sided main lines
    the page then adds the provisional model nudge, below) and the model's chance then
    (college projections on `data/cfb/prop_params.json`, reception share standing in for target
    share, `cfbpropboard.with_target_share`). The row is never rewritten. **Upcoming games show
    their newest prices (Dec 16, 2026, Ryan's call, open item S8):** for a game not yet kicked off,
    the week file's rows come from the game's newest snapshot, every line it holds now, with our
    chance from the current projections (`cfbpropboard.latest`; the file then carries
    `"view": "latest_upcoming"` and `priced_at`, and the page says so under the table). A played game
    keeps its first-seen rows. The `summary`, `index.json` and anything that grades or records read
    the log (first-seen prices) only. Still no extra credits. Close comes from the
    game's file after kickoff; results from the archive's `actuals`. Not market-tested, so
    `flags_on` is false and nothing is flagged. Display only: it never feeds the model, the bets,
    the Bet sheet or the Parlays page.
  Never edit past weeks by hand; the files are rebuilt from the logs.
- **The wind-under tag on the NFL Props section** (Dec 2, 2026, Ryan's call; tracked, not a bet; PROPS.md
  "The wind-under tag"; `nflmodel/windtag.py`): main-line QB passing yards and WR/TE receiving yards in games
  `docs/data.json` lists as outdoors or open, once the latest wind forecast logged on game day
  (`data/wind_log.csv`, fetched on the kickoff's Eastern date, before kickoff) is 10-19 mph
  (`slate.WIND_LO/HI`). `propboard.build` logs each newly tagged prop once in
  `data/props/wind_tag_log.csv` (append-only; the mph it was tagged at stays), adds `wu` to its row in the
  week file and the record per piece to `index.json` (`wind_tag`). The page shows a light-blue tag, a line
  above the table, a "Wind unders (tracked)" choice in the Stat filter and the record box. It never feeds
  stakes, the Bet sheet, Parlays, the model or the college board (college rows carry no `wu`, so the
  shared code shows nothing there). A failure is printed and never stops the props board. Read once,
  after the 2027 season, under the rule in `windtag.py`; don't change the band or the stats before then.
- **NFL Friday weight for current-line games** (Nov 19, 2026, provisional, Ryan's call on a trade-off;
  FEATURES.md "Bet-time information"; Project docs `claude/bettime-information-results-2026-11-19.md`,
  `claude/plan-nfl-friday-weight-2026-11-19.md`, `claude/nfl-friday-weight-test-results-2026-11-19.md`):
  `nflmodel/bettime.py`. With `config.FRIDAY_WEIGHT = True`, NFL games priced at the current line (not early
  lines, not the final week) use `w_margin` = the weight the board's model earns on a Friday reconstruction
  of the previous 8 seasons (last week's quarterback unless the Friday report or a returning starter says
  otherwise; `injuries._season(bettime=True)`, no game-day inactives). The model, its fit, early lines,
  totals and the college board are unchanged; the player projections are built before this step and keep
  the game-day weight, as with early lines. Measured on Update board runs with the backtest, and whenever
  `data.json` has none for the season; carried in `meta.blend.friday` otherwise. The reconstruction is
  cached per past season in `data/cache/bettime_qb_<season>.csv` and `injury_groups_bt_<season>.csv` (the
  first build of a new season downloads that season's injury reports and rosters once, about a minute).
  A failure keeps the game-day weight. Rechecked in January on the forecast log's logged inputs (Project doc
  `claude/january-recheck-additions.md`); `FRIDAY_WEIGHT = False` puts the board back as it was. If
  January's window (about 63 games) is too small to judge, it stays on at 0.156 until the 2027 recheck
  (named fallback, decision H-D2/G1, Dec 13, 2026), not 0.290.
- **College market-residual margin: switched off** (applied Nov 19, 2026 on Ryan's call on an 11-of-12 trade-off;
  **off since Dec 3, 2026**, Project doc `claude/fix-decisions.md` decision 0.1, fix A3; CFB_FEATURES.md
  "Market-residual margin"; Project docs `claude/plan-fresh-eyes-structure-tests-2026-11-19.md`,
  `claude/fresh-eyes-structure-test-results-2026-11-19.md`): `cfbmodel/model.market_residual`.
  `cfbmodel/config.STACK_MARGIN = False`, so the college adjusted spread is the blend weight, as before Nov 19. With
  it True, the adjusted spread for games priced at the current line would be the line plus a ridge fit of
  (result - line) on `MARGIN_FEATS` and the line, no intercept, each training season weighted 0.5 ** (age /
  `STACK_HALF_LIFE` = 4), penalty `STACK_ALPHA` = 500; raw model, breakdown, totals and early lines unchanged. It
  is listed in `data/whats_live.json` `waiting` (`"status": "waiting"`) and goes on only if a pre-set recheck on college games kicked off
  after Nov 19, 2026 passes the keep rule; don't switch it on, or change the penalty or half-life, any other way.
  The page wording follows `meta.blend.stacked` (`site/make_cfb_template.py`), which the build sets from the fit.
  The code that carries it through the anchor stays (PR #516, Dec 3, 2026): `walk_forward` keeps `stack_base` and
  `stack_c_line` (residual = base + c x line), `slate.with_market` applies them at the anchor's line instead of
  the weight, and `pipeline.run` passes the anchored margin and total to the player projections; with the flag off
  both columns are blank and nothing changes. Pinned by
  `tests/test_model.py::test_college_stack_survives_the_pinnacle_anchor`. Nov 19-Dec 3 every game with a line
  showed the plain blend on its card; only the player projections carried the stack (CFB_FEATURES.md).
- **College QB rushing chance shift** (Nov 13, 2026, provisional; FEATURES.md "Correcting the college QB
  rushing chance", `experiments/cfb_qb_rush_calibration_test.py`): `data/cfb/prop_params.json` carries
  `"chance_shift": {"rush_yds|QB": 0.30}`, a logit shift on the chance of the over that
  `props.PropModel.probs` applies after the correction, for that stat and group only. Every college prop
  chance goes through `probs`, so the Props page, the Parlays legs and nudge, the outlook ranges and the
  floors read it alike. The NFL parameters (`data/prop_params.json`) have no shift. A refit of the college
  file (`experiments/cfb_propdist_test.py --save`) carries it over; don't change the value without a new
  pre-set test. Rechecked in January on the full 2026 season. The Props page's logged rows keep the
  chance they were first priced at; lines first seen after the change carry the shift.
- **Role change in the prop spread** (Nov 17, 2026; **switched off Dec 4, 2026, decision 0.2, fix D4:
  waiting.** The fits below were refitted without the term (`experiments/d4_role_change_off.py`) and
  `rolechange.APPLIED` is empty; `rolechange.ROLE_ON` keeps the list. What follows describes it on. FEATURES.md "Prop spread that widens
  after a role change", `experiments/role_change_spread_test.py`, `nflmodel/rolechange.py`): each player's
  role change u (his share in his last appearance against his decayed share; carries, and targets in the
  NFL / catches in college) widens or narrows the distribution through one term, `CountFit.d` (counts) and
  `YardsFit.e` (yards). It is on only where it passed: **NFL WR/TE/RB receptions and receiving yards**
  (`data/prop_params.json`) and **college RB carries and rushing yards** (`data/cfb/prop_params.json`),
  listed in `rolechange.APPLIED` while on; every other fit has the term at 0 and prices as before. The boards write
  u to `why.role_chg_car` / `why.role_chg_rec` (`players.board(..., table=ptable)`), `propmarket.board_players`
  reads it and `props.role` hands it to the fits, so the Props pages, Parlays legs, outlook and floors all
  see it. A refit keeps it: `experiments/props_calibration.py --production` and `--role-change`, and
  `experiments/cfb_propdist_test.py --save` and `--role-change`, refit those fits with the term (each
  started from its fit without it). Don't switch it on for another stat without a new pre-set test. The
  pieces not applied (college receiving, NFL rushing) and the applied ones are rechecked in January on
  2026 alone (Project doc `claude/january-recheck-additions.md`). `PropModel.save` keeps top-level keys it
  does not own (e.g. `shade`) since Nov 17, 2026; before that a refit through `save` dropped them.
- **WOPR standing in WR/TE receiving yards** (Nov 18, 2026, provisional, Ryan's call on a 14-of-15
  trade-off; FEATURES.md "NFL: receivers whose WOPR is high for their projection",
  `experiments/wopr_standing_test.py`, `nflmodel/woprstanding.py`): after the boosted and Questionable
  steps and before defense-vs-position, a wide receiver's or tight end's receiving-yards projection
  (10+ yards) is multiplied by `1 + b x z`, z being how far his WOPR sits from the usual for his
  projection. The line, its spread and b are constants in `data/wopr_standing.json`, written only by
  `experiments/wopr_standing_test.py --write-constants` (fitted on game-day projections before 2026).
  Don't change the constants, the 10-yard cut-off or the clip without a new pre-set test; refit only
  at the January recheck. Receptions and running backs are untouched. `woprstanding.APPLIED = False`
  (or removing the file) puts the board back as it was.
- **College quarterbacks on big underdogs** (Nov 19, 2026, provisional, Ryan's call on a 7-of-8 trade-off;
  CFB_PLAYERS.md "What earns its place", `experiments/chatgpt_player_changes_test.py`): `cfbmodel/players.underdog_qb`
  takes `yards_per_point` x (projected losing margin beyond `margin`) off a quarterback's passing yards, from
  `from_season` on. The three constants live in `data/cfb/qb_underdog.json` (2.871, 7, 2026: the 2017-2025 fit
  the test scored 2026 with). It runs last in `players.walk_forward`, so no fit and no earlier season sees it;
  `pass_yds_pre_dog` and `dog_adj` keep the projection before it and the yards taken off. Don't change the
  constants or extend it to other stats or to favourites without a new pre-set test; refit only at the January
  recheck. Removing the file puts the board back as it was.
- **College prop legs on the Parlays page** (`parlays.cfb_book_legs`): priced off DraftKings and
  FanDuel. From Nov 13, 2026 (Ryan's call, provisional) two-sided main lines in passing yards,
  passing TDs, rushing yards and receiving yards carry the model nudge: the books' no-vig chance
  moved `CFB_W_MAIN` (0.2) toward the model, at most `CFB_PULL_MAX` (3 points), legs more than
  `CONFLICT` apart left at the books'. That is exactly the version tested
  (`experiments/cfb_props_nudge_test.py`, FEATURES.md "The model nudge on college main lines": 19 of
  20 measures); don't change the weight or cap without a new pre-set test. Value is scored on the
  books' number (`wv`), never the nudged one. Ladders and anytime TD are not nudged. It is rechecked
  in the January 2027 pass on the full 2026 season's live lines (Project doc
  `claude/january-recheck-additions.md`) and removed if it is worse than the books there.
- **College passing-TD correction: off since Dec 13, 2026 (fix H2, review F-10; waiting).** The Dec 1
  map `pass_td|QB` (`experiments/cfb_pass_td_calibration.py --save`) was fitted on 2024 alone with
  `y_min=0.001, y_max=0.999`, so it turned any raw chance at or below 0.223 into 0.1% and at or above
  0.777 into 99.9%; the docs had described only its 2-point effect in the middle. It is removed from
  `data/cfb/prop_params.json`, so college QBs use the college `pass_td` map (the Dec 1 baseline). The
  old map is kept only in the flip of `data/whats_live.json` row `cfb-pass-td-correction` (waiting,
  `json_set` with `"create": true`). Don't run `cfb_pass_td_calibration.py --save` or carry the map
  over in a refit: it comes back only as a refit version that passes plan T1 (no bounds, identity
  outside the fitted range, or a logit shift), with Ryan's OK. Any isotonic map with fixed floors and
  ceilings must say what it does at the tails.
- **Parlays page joint chance: never above a pair inside it (both leagues, Dec 3, 2026; a
  correctness fix from the outside review, F-02 and F-12, not a model test).** `jointGroup` in
  `site/parlays.html` priced any group of three or more legs holding a nested TD pair
  (`tdNested`: a quarterback's TD passes with a teammate's anytime TD) by the pairwise product,
  even on the slip, and that product could exceed the chance of two of its own legs: 75 of the
  164 live NFL quarterback-plus-two-teammates stacks and 19 of 42 college ones, by up to 2.4
  points. Now the slip always runs the simulation; a nested pair enters at the correlation that
  reproduces its own joint chance (`rhoFor`, capped at `RHO_MAX`); the search keeps the pairwise
  product; and both are held under every single leg and every pair (`capByPairs`). When the pair
  correlations cannot all hold at once the off-diagonals are pulled toward zero 10% at a time
  (up to 25 times) instead of once, so a valid four-leg group is no longer refused with "The
  books do not allow this combination" (196 of 1,144 both-quarterback groups were). No two-leg
  chance changes. `tests/test_parlays.py` runs the page's own code in node (skipped where node
  is missing) and checks `docs/parlays.html` is the same file.
- **Parlays page simulation generator (fix H9, Dec 14, 2026; review F-05).** `normals` in
  `site/parlays.html` drew from an LCG whose multiply passed 2^53, so it lost bits and cycled every
  10,466 draws: 5,605 distinct rows of 20,000, and three independent 50% legs priced at 11.9%
  instead of 12.5% (3+ leg same-game slips about 1-6% low, relative). It now uses mulberry32 with
  the same fixed seed (12345), so prices stay stable between loads; any generator used for pricing
  must keep its arithmetic in exact 32-bit integers (`Math.imul`, `>>> 0`). At the change, live 3-
  and 4-leg same-game slips rose about 2-3 points; 2-leg prices (no simulation) are unchanged.
  Across 200 seeds the simulation is unbiased; with seed 12345 a single slip can sit up to about
  2 simulation SEs (±0.5 pts at 12%) from the exact answer. `tests/test_parlays.py` (h9).
- **Parlays page pushes: a push returns the stake, never counts as a win (fix H10, Dec 14, 2026;
  review F-06).** "Chance" (`P`) is the chance no leg loses (a pushed leg drops out). The card's
  value was already right (each leg's expected multiplier `(w·d + h)/(w + h)`), but Fair (`1/P`),
  Needs, the leg table's Fair (`1/(w + h)`), the Needs colour and the Builder's typed-price value and
  stake counted a push as a win. Now: a leg's fair price is `(1 − h)/w`; the parlay's Fair is
  `1/P × Π (1 − h)(w + h)/w` (exactly the product of the legs' fair prices across games; the same-game
  convention otherwise); Needs is `1 + (Fair − 1)/(1 + boost)`; a typed price's value is
  `P(all win) × (boosted payout − Fair)`, 0 exactly at Needs, and its stake uses the payout that gives
  that value. With no push chance every number is as before. Example at the change: DEL −3 at −102
  (w 45.5%, push 7.0%) showed Needs −110 though its value is −2.9%; now Needs +104. Same-game pairs
  record (`sgplog.graded`): `chance`/`product` are logged as P(both win | not a push), the footing
  `grade` uses (pushed pairs are left out); legs carry `h`. Three earlier rows with a whole-number
  leg stay as logged. `tests/test_parlays.py` (h10), `tests/test_sgplog.py`.
- **NFL moved-line correction reads the curve at the posted line (fix H11, Dec 15, 2026; review
  F-11).** A moved prop line is the outlook curve plus the nearest posted line's correction (its
  price chance minus today's curve there). Today's curve at the posted line was read at the nearest
  grid point (`round((Lp + 0.5)/step)`), so a 31.5-yd rushing line (step 5) read the curve at 30 yds,
  and a 1.5-yd line read it as 1.0. `parlays.curve_at` interpolates between the two grid points (1.0
  only below the first, 0.0 past the last). At the change (SF@LAC only): 13 of 61 legs moved, mean
  |change| 0.55 pts, largest +3.96 (Kaelon Black rushing overs); MOVE_MAX's even spread picks some
  different rungs. `tests/test_parlays.py` (h11).
- **NFL Parlays legs: starter conflicts left out; a rung at a main line adds its prices (fix H12,
  Dec 15, 2026; review F-17).** (1) `parlays.nfl_prop_legs` skips any prop row whose `wn` (why_not)
  names `starter` (`propmarket.starter_conflict`), as the Props section hides it; none were live at the
  change. (2) An over-only rung at the same line as a two-sided main line is still not a leg of its own
  (the main line's chance stands), but its books' prices join that over leg (`parlays.merge_prices`: a
  book missing is added, a book in both keeps the better price). Before, the rung was dropped whole. On
  the week 14 file read as of Dec 12, 16:00 UTC: 99 of 5,740 legs gained a price (50 books added) and 70
  a better best price (e.g. Shedeur Sanders over 29.5 rush yds, FanDuel −113 only, now with DraftKings
  +104); no chance moved. (3) `propboard.summary`'s line-move stats (`moved_*`) leave out
  starter-conflict rows, like the rest of the record. `tests/test_parlays.py` (h12),
  `tests/test_starter_conflict.py`.
- **Same-game pairs record** (`nflmodel/sgplog.py`, Dec 4, 2026, fix B5; records only). The Parlays
  record logs only different-game parlays, so the same-game links had no live record. Each time the
  leg files are written, `parlaylog.update` also logs, for this week's games still to kick off, one
  pair per game and kind of link (`gg` side+total, `gl` prop+game, `self`, `team`, `opp`; `qb` marks a
  quarterback in it): the pair the fitted link lifts most over the legs' product, joint chance at
  least 10%, from the record's own leg pool (DK/FD price, chance 35-95%). Key `sgp|<game>|<kind>`,
  logged once, never rewritten (`data/parlays/<league>_sgp_log.csv`); graded W/L/P from the weekly
  archive with `parlaylog.leg_result` (`<league>_sgp_results.csv`). **No stake and no units.** The
  joint chance is the page's own two-leg pricing ported line for line (`pair_rho`, `both_win`,
  `td_nested`); `tests/test_sgplog.py` checks it against `jointGroup` run in node, so **a change to
  the page's two-leg pricing must be made in `sgplog.py` too**. The summary (both won against the
  joint chance and the plain product, with Brier for each, per kind and for QB pairs) goes into
  `docs/parlays/record_<league>.json` under `sgp`; the page does not show it yet.
- **Parlays record: a prop leg is void only if the player didn't play (fix H7, Dec 14, 2026).**
  Every NFL prop settlement uses one rule, `proplog.Settle` (the prop log's grader, the Props pages'
  refresh lines, and `parlaylog.leg_result` for the Parlays record and the same-game pairs): in the
  box score, his number; not active, or active with no snap of any kind (`proplog.no_stats_status`),
  void; active and on the field with no stat line, a real 0; game or snap counts not in yet, not
  graded yet (a parlay waits, at most `NO_SNAP_WAIT_DAYS`). If the snap counts still don't cover
  the game after `NO_SNAP_WAIT_DAYS`, void (review item B17, Dec 19, 2026; before, a zero), as Prop
  Ladder and the books settle it. Before Dec 14 the record voided any leg
  whose player was missing from the archive's box score, so unders by players who played and caught
  nothing were dropped instead of won. College legs keep "missing from the box score: void" (no
  college snap counts; `parlaylog.settler` returns None). **Sanctioned correction:**
  `data/parlays/nfl_results.csv` and `nfl_sgp_results.csv` are append-only; their one correction is
  `scripts/regrade_parlay_voids.py`, run once by `parlaylog.update` on the first NFL record update
  after the merge (done marker `data/parlays/regrade_no_snap.json`). It regrades only rows holding a
  void leg and rewrites a row (result, units, leg counts; `graded_at` stays) only when it changes:
  51 NFL rows (33 single legs void to won, 11 parlay wins paid at full odds, 7 losses whose leg
  counts change) and 2 same-game pairs (void to lost).
- **NFL alternate rung labels** (`parlays.rung_label`, Dec 3, 2026): over 49.5 reads "50+". All
  1,422 NFL rung labels read one low ("49+") until then; the chance, prices and the logged keys
  were always the line's own, and the college labels were right.
- **College side-and-total pairs on the Parlays page** (Dec 1, 2026, Ryan's go-ahead after a pre-set
  test that passed): a college side with the same game's total uses college's own correlation,
  `data/cfb/parlay_corr.json` (`gg|fav|over|` with five buckets: 0-3, 3.5-7, 7.5-13, 13.5-20.5, 21+),
  written by `experiments/cfb_parlay_corr.py`. `parlays.correlations(..., "cfb")` lays it over the NFL
  game pairs; the page's `cfbBucket()` must keep the same edges as the script's `bucket()`, and falls
  back to the NFL keys when a college file hasn't been rebuilt. Prop-with-game pairs in college still
  use the NFL values. Refit only at the January recheck (rerun the script; it fits every finished
  college season). PROPS.md, "College side-and-total correlation".
- **Role inputs read on the sorted frame (fix H17, Dec 15, 2026; review F-18).** `players.asof` sorts by
  player and `t` and resets the index, so any mask built on its input must be rebuilt from its output.
  `roles.features` built `new_team` with the input's played/active mask reindexed onto the sorted frame;
  the New projections' input (`players.walk_forward` output) is not sorted, so 11.8% of 2019-25 rows and
  11.5% of 2026 rows carried the wrong flag (rate 9.9% vs 11.2% correct). Fixed by building the mask from
  the sorted frame. Parity check T3 (`experiments/new_team_parity_t3.py`, Project doc
  `claude/h17-t3-new-team-parity-results-2026-12-15.md`): 8 of 32 measures better by more than 1 SE, 4
  worse (largest: bet-time RB carries Brier at DK/FD lines 2023-25, +0.0030 ± 0.0011); Ryan's call (A):
  ship it, as a fix to how an input is read, and recheck bet-time RB carries props in January.
  `tests/test_new_team_mask_h17.py`.
- **One set of player projections** (Ryan's call, Oct 31, 2026). The New projections
  (`nflmodel/players_ml.py`) replace the current ones wherever `players_ml.ADOPT` covers the stat
  and position (RB carries and rushing yards; WR and RB receptions and receiving yards); every
  other stat keeps the current projection. `players.board` writes them into `proj`; there is no
  `proj_new` and no "New" column on Players, Past weeks, Matchups or Props. Older files that still
  carry both (archived weeks' `proj_new`, props weeks with `pno`/`pnu`/`mun`) are shown through the
  page's normalisers (`adoptNew`, `adoptNewProp`), which put the New values in place of the old ones;
  the logs themselves are never rewritten. Don't bring back a side-by-side column: test a new
  projection in `experiments/` and replace, as here, when it wins.
- **This Week's Matchups** copies the matchup dashboards' look on purpose (graphite colors,
  condensed Archivo, team-color blocks lettered in the secondary color, never black): the
  board of this week's games, and `#matchups/<game id>` with each team's card showing this
  game's projections, not season stats. While it is open, `data-mx` on `<html>` switches the
  page tokens to graphite; every other section keeps the board's own look. Its styles are
  all under `.mx`. If the dashboards' week board or team card changes look, bring these along.
- **Past weeks on the Matchups board.** The board's Week select lists the archived weeks
  before this one; `#matchups/<season>_w<week>` (e.g. `#matchups/2026_w07`) is that week's
  board and `#matchups/<season>_w<week>/<game id>` one of its games, read from
  `docs/archive/<season>_w<week>.json` (the Past weeks table's game names link there too).
  Nothing is rebuilt for it: the page shows the predictions as frozen at kickoff, and once the
  game is graded the final score and each projected player's actual line under the projection,
  in blue (`--act`). Season ratings and efficiency ranks are left off past weeks (they are
  today's, not that week's); the result badge and the margin/total comparison take their place.
  This week's board and `#matchups/<game id>` are unchanged, which the dashboards' packets
  rely on. Players in the box score who were not projected are listed too, tagged "Not
  projected", and count in the team's actual yards.
- Each matchup (`#matchups/<game id>`) has a **Print matchup** button, like the dashboards'.
  It prints both team cards side by side on one landscape letter page in black on white, with
  a printed heading (week, teams, kickoff, stadium, line) and the disclaimer. The print rules
  are the `@media print` block after the `.mx` styles and only apply while a matchup is open
  (the landscape `@page` lives in the `#mx-page` style, which `route()` turns on only for a
  matchup). Don't use a named `@page` for this: Chrome prints a blank sheet before and after
  a named page. Other sections print as before.
- The matchups board (`#matchups`) has a **Print all** button that prints every game on the
  board, one landscape page per game, in the same layout as Print matchup. It follows the
  board's team/conference filter (the label becomes "Print N shown"). The games are built
  into `#mx-print-all` only for the print (`html.mx-printing` shows them in place of the
  board) and cleared on `afterprint`. Both prints share `gameBlock()` and the `.mx-game`
  print rules, so a change to one game's printed layout applies to both. Ctrl+P on the board
  without the button still prints the board list.
- **Favicon:** the +E mark from the +EDGE logo as `favicon.ico` and `favicon-192.png` (browser tabs), and the full +EDGE tile as `apple-touch-icon.png` (the phone home-screen icon), all at the repo root. Ryan's call, Nov 28, 2026; they replaced the RH monogram. The drawings they are rendered from are in rhyman7.github.io `img/` (`edge-icon.svg`, `edge-app-icon*.svg`); redraw from those, never by enlarging a PNG. These are (the same three files in rhyman7/nfl, rhyman7/cfb, rhyman7.github.io and rhyman7/fb-value-board). Every page links all three in `<head>`, right after the viewport meta; a new page gets the same three lines. The boards are one and two folders below the root, so the template links `../favicon.ico` and so on, and `site/make_cfb_template.py` changes those to `../../` for the college board.

## Typical (Nov 18, 2026)

- **Typical** is the model's own 50/50 yardage for a player this week: the line at which the
  prop distribution gives an even chance of over and under at his projection
  (`nflmodel/typical.py`; both pipelines attach `p["typical"]` right after the floors). It is
  labelled "Typical" everywhere (Ryan's choice) and shown above the floor: the Players tab, the
  player's detail card and each game's matchup tables on both boards. The dashboards' feed carries
  it as `t`, and the matchup pages and report PDFs in rhyman7/nfl and rhyman7/cfb print it beside
  the board's projection. **Display only**: nothing reads it back.
- The Weekly Review's Players page scores it (about half of players should reach it).
- **Glossary hints (Nov 25, 2026).** In the Players note, the words "typical" and "floor" are
  `<span data-glossary="…">`, so the site's glossary hints (rhyman7.github.io `glossary.js`) underline
  them and show the Start here definition. The player card's "Typical" and "Every-game floor"
  headings are marked by the same script. The per-row "typical 233" / "floor 96" keep their own
  hover text and are not marked, so the table isn't underlined on every row.

## Weekly Review (`review/`, Nov 17, 2026)

Every finished game looked back on: what went right, what went wrong, what was chance, and what
can be improved. Live at https://rhyman7.github.io/fb-value-board/review/. **Display only**: it
reads the archive and play-by-play and never feeds the model, the bets or the boards.

- **Page:** `review/index.html`, hand-made (not generated by a build): landing page styled like
  this repo's landing page and +EDGE (CFB card left, NFL right, the same
  logos from `../img/`), then per league the dashboards' top bar and week strip, the week's
  game list, one page per game and a Season patterns page. Routes are plain hashes:
  `#nfl`, `#nfl-10`, `#nfl-10-ne-det` (away-home, lower case, URI-encoded), `#nfl-patterns`.
  Team blocks use `meta.colors` from the board's data.json, lettered in the secondary color,
  never black (the dashboards' `tcLetter`).
- **Staked bets (review item B5, Dec 18, 2026):** a game's `bets` list holds every bet the board
  showed a stake for, by `archive.shown_stake` (the largest of the model, book and bucket stakes),
  the same test the Best Bets record uses. Until Dec 18 `review.week_facts` counted `stake > 0`
  only, so every week after the haircut cap listed none (NFL weeks 8-14, college 10-15) and the
  drafted week note said "No bets were staked". `scripts/backfill_review_staked.py` (Ryan's OK,
  Dec 18; done marker `review/data/backfill_staked_b5.json`) rewrote, once, only the bet lists,
  the summary's `bets`/`units` and that note (marked "corrected Dec 18, 2026") in NFL weeks 8-14
  and college 9-15. College weeks 1-7 (the October replay) were left as written.
  `tests/test_review.py` checks the review files against the archives from those weeks on.
- **College postseason (U3, Dec 17, 2026):** week 20 (bowls and the CFP, fix H1) is reviewed as a
  rolling week: each Monday's run adds the games graded since, keeping reads already written, and a
  one-time run on Tue Jan 26, 2027 adds the title game. cfbfastR numbers postseason games week 1,
  so `review.week_pbp` takes a college week's play-by-play by the archived games' ESPN ids, and
  `reviewctx.Sources` puts the cache's games on board weeks, with `cfb_before` choosing a
  player's or team's earlier games by week and, inside week 20, by kickoff (never the game itself).
  Regular weeks come out byte for byte as before (week 15 checked). **From Dec 20, 2026 (Ryan) bowl
  games are left off the week-20 review** (`review.week_facts` skips them; College bowls section), so
  it reviews the Playoff games only. No week-20 review file had been written at the change. **The week's
  Best Matchups follows the same rule since Jan 2, 2027 (Outstanding tracker L22):** the dashboards keep a
  week-20 pick per team and game (`TENN|401874296`), so `reviewplayers.best_matchups` matches it on that game, leaves
  bowl picks out, and holds a pick back until its game is in the review. Before, no player was found and 25 of the 31 picks
  listed were bowls, counted in the season totals. Week 20 was rebuilt once: beat his average 94 of 189 became 93 of 186, over the
  O/U 26 of 52 became 26 of 49, met the projection 93 of 256 became 94 of 257.
- **Rest days (M7, Dec 17, 2026):** a team's `rest` is the days from its previous game's archive
  kickoff to this game's archive kickoff (`team_context`; the facts game carries only date and
  time, so it was blank for every college game before). On the NFL the nflverse schedule's rest
  days (`rest_official`) replace it, as before. College weeks written before the fix keep blank
  rest days until rebuilt.
- **Facts:** `python -m nflmodel.review <nfl|cfb> <season> <weeks...> [--pbp FILE]` writes
  `review/data/<league>/<season>_w<week>.json` from the archived week (`docs/archive`,
  `docs/cfb/archive`; graded games only) and the season's play-by-play (nflverse; cfbfastR,
  matched by the ESPN `game_id`), and rewrites `review/data/<league>/index.json`. A lean is the
  side of the market line the model's own number (`model`, not the blended `proj`) sat on.
- **Context** (`nflmodel/reviewctx.py`, Nov 18, 2026, Ryan's ask: think outside the box): each
  game also gets `flow` (quarters, drive outcomes, when the total went over, garbage-time points,
  the score that settled the cover), `context` (previous game and its cover / model miss, record
  against the spread, rest, bye, division or conference game, rematch, weather, slot, referee,
  coaches), `short` (players who came up short, with usage, share, snaps, injury report, script,
  defenders, previous game, season average, former team), `beat` (one line: Ryan cares less about
  these), `dnp`, `personnel` (defensive playmakers, players used far more than usual, regulars who
  didn't play) and `former_team`. NFL sources: nflverse schedule, snap counts, injuries, weekly
  stats and rosters; college: `data/cfb/cache` (games, player_games, player_info). Facts files are
  written compact (no indentation) to keep them small.
- **Players page** (`nflmodel/reviewplayers.py`, Nov 18, 2026, Ryan's ask): `#nfl-players`,
  `#nfl-players-10`, linked right of Season patterns. `review/data/<league>/<season>_w<week>.players.json`
  (written by the same `nflmodel.review` run) has one row per player and stat with the frozen
  projection, the actual and a status. Ryan's minimums (Nov 18, 2026, `reviewplayers.on_page`): a WR projected 20 yards or
  fewer, a TE 15 or fewer, a back's rushing 15 or fewer and a back's receiving under 10 are left
  off the page and not counted; a quarterback's projection under 10 yards is listed but not
  scored. The scorecard counts the rest for players who played their usual game: met = actual
  at or above the projection. Each row also carries **Typical** (`md`, `reviewplayers.typical`):
  the model's own 50/50 yardage for the player from the prop distribution (`props.PropModel`,
  today's fitted widths) at the frozen projection; each scorecard tile shows the share who
  reached it, where about 50% means the spread is right. The Met / Short tag stays on the
  projection. **Left early is never
  counted against the model** and has its own labelled scorecard: a quarterback who threw under
  60% of his team's passes; NFL, a regular (25%+ of snaps) under half his usual snap share (the
  floors' rule); college, touches under 40% of his usual with none after halftime (an estimate,
  labelled). NFL players with no offensive snaps are "Didn't play"; on the field with no stats
  is a real zero. College players with no box-score line are "No stats recorded" (no public
  snap counts, so unknown) and not counted in the main scorecard.
  **Shut-outs counted (college, Nov 18, 2026, Ryan's ask).** When the private PFF data is there
  (`PFF_DATA_DIR`, `.pff-data/` or `../pff-data`), `reviewplayers.pff_snaps` reads that week's
  offensive snap counts and each no-stat player is one of: **shut out** (played, at least half
  his usual snaps: a real zero), **limited** (under half the median of his earlier weeks, two
  weeks minimum: not counted, like left early), **sat** (no snaps), or **unknown** (a name two
  players share that week, or a team whose no-stat rows are 40%+ of its scored rows, which is a
  box-score gap; most of week 1). The page shows a second scorecard with the shut-outs added as
  zeros (`card.shutout`) and the four counts. **Only totals are written**: PFF's rows are
  licensed and this repo is public, so no player's row says which he was
  (`reviewplayers.PUBLISH_PLAYER = False`; changing it is Ryan's call). Without the PFF data the
  page is as before, with no second scorecard, so a review built without it loses that block.
- **Best Matchups page** (Nov 18, 2026, Ryan's ask): `#nfl-best`, `#nfl-best-10`, linked right of
  Players. The Players page filtered to the players on that week's Best Overall Matchups list in
  the dashboards' record (`data/best_overall.json` in rhyman7/nfl and rhyman7/cfb, read from
  raw.githubusercontent.com by `reviewctx.Sources`, or `--local best=FILE`): each team's pick as
  the list stood at its kickoff, on his list stat (QB passing; a back's rushing and receiving;
  WR/TE receiving). `reviewplayers.best_matchups` marks the rows (`bm`, his list number) and writes
  `best` (the picks and their scorecard, plus the record's own "beat his average" grade) into the
  week's `.players.json`; the index carries each week's `best` scorecard. Weeks without a record
  (before NFL week 7, college week 8) say so.
  **On the ladder** (Nov 18, 2026, Ryan's ask): did each pick clear the books' O/U, or one, two
  or three rungs below it? `reviewplayers.ladder` reads the record's `lad` (per book the main line
  and the next three alternate overs, at his kickoff) and `ly` (his yards on that stat; backs on
  the rushing ladder) into each pick's `lad`: the book shown (DraftKings where posted, else
  FanDuel), every line with over/under, and `deep` (first line cleared: 0 the O/U, 1-3 the rungs).
  `card.rungs` (`rung_card`): `ou` (every pick with a ladder against the O/U) and `n`/`hit` (picks
  with the full four lines: how many had cleared by the O/U, -1, -2, -3), at the book shown;
  left-early picks aren't counted. The page shows four tiles with the season so far, an "On the
  ladder" table (FanDuel's line under DraftKings' where different, and FanDuel's result when it
  differs) and two week-by-week columns. Ladders exist from NFL week 8 and college week 10 (when
  alternate lines were first logged); earlier weeks say so.
- **Chance ledger values** are fitted on 2023-25 by `experiments/review_chance_fit.py` into
  `data/review_chance.json` (points each item moved the margin past the closing line: fumble
  bounces, non-offensive TDs, missed field goals from 45 yards or closer). Refit with the script,
  don't hand-edit. A lean's verdict is "chance" when removing those items (or a starting QB
  leaving early) flips it.
- **Reads:** `review/data/<league>/<season>_w<week>.reads.json`. `python -m nflmodel.reviewdraft
  <league> <season> <weeks...>` writes a first draft from the numbers (`"by": "draft"`, shown as
  "First draft from the numbers"); the weekly review task rewrites every game in its own words
  and marks it `"by": "claude"` ("Written by Claude"), and the week's notes with `"week_by":
  "claude"`. The draft script never overwrites a game marked "claude" (unless `--force`). Keep
  each read to what the facts file and the archive show.
- **Who writes it:** the **Weekly Review** scheduled tasks (NFL Tuesday after the morning grade;
  college Monday), through a PR merged after the checks below. Each run reviews the newest
  graded week, then upgrades the oldest week still on drafts. "What can be improved" only names
  candidate tests; nothing changes the model without the keep rule.
- Linked from this repo's landing page (each card and a cross-link) and from +EDGE.

## Checks before merging

- **Smoke test (added Nov 25, 2026).** `python scripts/smoke.py` loads the pages listed in
  `smoke.json` in headless Chromium, from this checkout, and fails on a script error, a missing
  script or stylesheet, a table with too few rows, or "undefined"/"NaN" showing on a page. The
  **Smoke test** Action (`smoke.yml`) runs it on every pull request and on `main` when a merge
  changes page code; data-only commits don't start it. A red run on a pull request means don't
  merge. If a page is added, renamed or removed, or an element it checks is renamed, update
  `smoke.json` in the same change. The counts are set for the season; out of season, lower any
  that an empty schedule would trip. A week with no bets is not a failure: the boards' bet-sheet checks also
  accept the "Nothing to bet this week" note (`#sheet .sheet-empty`, Nov 30, 2026). `scripts/smoke.py` is the same file in rhyman7/nfl, rhyman7/cfb, rhyman7/nba, rhyman7/cbb, rhyman7/fb-value-board, rhyman7/bb-value-board and rhyman7.github.io: change it in all seven (second review F36, Dec 29, 2026: the three basketball repos added, and a `follow` may carry its own `follow` and be `optional`).
  The two boards are tested as `site/template.html` and `site/cfb-template.html` with the
  current `docs/data.json` inlined, the same way the build does it, so a template change is
  checked before the board is rebuilt.
- `python -m pytest -q` passes (required for anything touching `nflmodel/`, `cfbmodel/` or
  the pipelines). `pytest.ini` limits collection to `tests/`: the `experiments/*_test.py`
  scripts are run by hand, and a `test_*` function in one of them would otherwise break the
  Update board Actions' test step.
- If a template changed: `python site/make_cfb_template.py` and commit `site/cfb-template.html`
  with the template. Rebuild both boards locally to check them (`python run.py --no-backtest`,
  `python run_cfb.py --no-backtest`), but leave the rebuilt `docs/` pages out of the pull request:
  the board builds commit `docs/` several times a day, so a pull request carrying them goes stale
  and conflicts. After the merge, start Update college board, then Update board (they share the
  `board-commits` group), or let the next scheduled build publish the change. (Dec 21, 2026: the
  rule had said to commit the pages; #685, #687 and #688 didn't, and this is how it is done.)
- Serve the repo root (`python -m http.server`) and load the landing page and both boards'
  sections you touched at desktop and phone widths with no page errors.

## The boards on a phone (Nov 25, 2026; 760px and under, screen only)

Ryan approved the mockup (Design canvas "Value Board phone mockup") and chose the short summary
and the long columns behind a tap. Display only: nothing here changes a number, a pick or what
is listed. Wider screens and print must stay pixel-identical; compare old against new there.

- **Summary.** `#lede-stats` (three numbers: bets on the sheet, prices beating Pinnacle at his
  books, the top bet on the card; see the Games entry) and `#lede-short` (one line) show in place of the `#lede` paragraph, which opens from
  "Read the full summary". `renderHero()` fills all three from the same values.
- **The bets first (review item I15, Dec 30, 2026; Ryan approved the mockup).** On the Games page the bet
  cards come right after the title and the jump strip, with the "Data as of" line under them. The three
  tiles, the summary, Week, Price bets from, Bankroll and the PDF buttons sit below the bet sheet, in
  `#phone-after`. `phoneOrder()` **moves** the pieces, so there is one of each; it puts them back for a
  wider screen and before printing. The summary's open state (`lede-open`) is set on both `#hero` and
  `#phone-after`. With "Raw model" on, `#raw-note` says so above the cards. A new piece in the title block
  that belongs below the bets is added to that function's list.
- **The "Nothing to bet" note (Dec 30, 2026; Ryan's OK)** is written once, in `nothingText()`, for the sheet, the
  cards and the Best bets page and PDF. It must stay true when prices beat Pinnacle by under 1% (the tile counts
  them) and when bets are tracked at no stake. The Bankroll box redraws every stake on the Games page.
- **Jump strip.** `#jump`, the first child of `#view-games`, holds one button per section of
  the Games page, built from each section's `<h2>`; a new section gets a button automatically.
  They are buttons that scroll, not links: the page's hash is its router. It sticks under the
  top bar (`--bar-h`, measured in script).
- **Tables as cards.** `table()` puts each column's name on its cells (`data-label`); the phone
  rules lay out `table.sheet` (bet sheet, line movement) and `#bets` (best prices) as one card
  per row. The card rules place cells by position (`td:nth-child(n)`), so **adding, removing
  or reordering a column in one of those three tables means updating its card rules** in the
  phone block of `site/template.html`.
- **Bet sheet detail.** Each row ends with a cell that has no column (`td.more-cell`, hidden
  in print) holding the **Details** button; it opens the three long columns (`tr.open`). Since
  Nov 28, 2026 the same button and layout are used on a computer (see "The shared page frame on
  the boards"): a phone's card is pick and verdict, then Where, EV per $1 and Stake, then Details.
- **Long lists.** `foldLong()` shows the first 5 bets of a tier, the first 5 line-movement
  sides and the first 16 game cards, then a "Show all N" button. Long section notes show three
  lines and "Read more" (`.note.clamp`). All of these buttons are hidden on wider screens.
- Colors come from the page's own tokens (`--surface`, `--rule`, `--ink`), so the cards follow
  the light and dark themes and any later restyle.
- **The other sections (Nov 26, 2026; Ryan approved the mockup, Design canvas "Value Board phone
  mockup: the other sections").** Every table in Players, Props, Past weeks, Team ratings and
  Model record shows as one card per row: `table()` adds the class `m-cards` to a table inside
  one of those views (`M_VIEWS`), and the three hand-built tables (`#players-table`,
  `#props-table`, `#hist-players`) add it themselves and put `data-label` on their cells. A new
  table built with `table()` in those views needs nothing extra. Rules to keep:
  - A blank number ("–") gets the class `nil` and is left out of a player's card.
  - Players and Props keep their headings as a strip of sort buttons, and a row still opens on
    a tap. A prop's Range, Floor, Close and Result show only while its row is open; the card
    rules place the props columns by position (`td:nth-child(n)`), so **a column added, removed
    or reordered in `#props-table` or `#ratings-table` means updating its card rules**.
  - Past weeks' players show "projection → actual" from `data-act` on the projection cell.
  - Team ratings: rank, team and rating; a tap opens offense, defense, market and quarterback
    (`tr.open`). The `.m-hint` line above it shows on phones only.
  - Long lists fold with `foldTable()` (it wraps `foldLong()` and keeps a table open through its
    redraws once "Show all" is tapped): 20 players, props and bets, 6 past games, 40 teams, and
    the first 6 rows of any other card table longer than 8.
  - Model record's headline numbers (`.tiles`) sit two to a row.
  - Every section's intro note folds to three lines; "Read more" shows only where there is more.
  - The phone block sits above the page's base rules, so a phone rule needs a more specific
    selector than the base rule it replaces (that is why some carry `main` or `.m-cards`).
- **A game's own page, the teaser table and a prop's ladder (Nov 26, 2026; Ryan approved the
  before-and-after preview and chose "best book, then Show every book").** Every price is one
  card per pick (`table.g-prices`). Every book is a small card per book under its pick
  (`table.g-books`): a phone shows each pick's first row (`tr.group`, the best price) and the
  "Show every book" button (`everyBook()`) adds the class `all` for the rest; Derivatives carries
  `all` from the start because its first row per pick is the sharp book. A prop's ladder is one
  card per rung. The page's other tables (game summary, matchup ranks, recent form, alternate
  lines) and `#tease-legs` stay tables, with tighter padding and wrapping headings so they fit.
- **Recommended, the Weekly Review and What's live on a phone (Nov 26, 2026; Ryan approved the
  before-and-after preview).** Tables that ran off the side show one card per row at 760px and
  under; wider screens and print are unchanged.
  - `docs/recommended/index.html`: its four tables carry `m-cards` plus `m-open`, `m-tracks`,
    `m-weeks` or `m-graded`. The labels are written in the page's style block by column
    position, so **a column added, removed or reordered there means updating that block**.
    "Every pick ever published" shows the first 15 with a "Show all" button (`.m-more`). Open
    picks changed on Nov 28, 2026: see "The Picks record page" below.
  - `review/index.html`: `phoneCards()` runs after every redraw and labels each too-wide table
    in a `.scroll` box from its own heading row, so a new column or table needs nothing. More
    than 20 rows fold behind "Show all N", which stays open through a re-sort or filter.
    Column sorting is desktop-only.
  - `scripts/whats_live.py`: the trade-offs-waiting and fitted-settings tables are `table.m-cards`
    (same five columns), labels by column position in the script's style block.
- **Best bets and Model leans on a phone (Nov 28, 2026; pull request 3 of the boards' frame).**
  Every table in `.bb-doc` shows one card per row, each number named from its column
  (`td[data-label]`); a long text cell (`.wrap`) takes the card's full width. The card itself
  (`table.bb-card`) shows the bet's number beside the pick, then Take it at, EV and Stake, then Why
  and When. The rules are one `@media screen and (max-width: 760px)` block right after the
  `.bb-doc` base rules. **Screen only:** `scripts/build_pdf.py` and the Print button use print
  rules at full width, so `best-bets.pdf`, `model-leans.pdf` and the printed view do not change;
  compare them page by page with `main` after any change here. A new table built with `table()`
  in either document needs nothing extra.

## Landing page (`index.html`)

- Titled **Weekly Value Boards**. Same layout, tokens and Archivo type as +EDGE (rhyman7.github.io); keep it styled consistently with it. No league or team logos
  (Ryan's rule; the NCAA and NFL logos were removed Nov 30, 2026).
- **In the +EDGE look (Nov 30, 2026; mockup approved by Ryan).** The page loads the one-site bar with
  `data-shell="2" data-look="edge"` and `/site.css`. On screen only, a small script builds each
  card's `.lx` block from the card's own link list: a line of this week's numbers from
  `docs/feed/{cfb,nfl}.json` (week, games, updated), an "Open the board" button, and the links
  grouped as This week, Printable and Track record (by the link text, so a new link lands in a
  group if its name fits; check it does). The plain lists stay for print, which is as before.
- A second cross-link goes to the Recommended list (`docs/recommended/`, Nov 20, 2026).
- A cross-link under the cards goes to the Weekly Review (`review/`), and each card lists
  **Weekly Review** after Past Weeks.
- College card on the left, NFL on the right. Each card links to its board and to the seven
  sections above (Props included on both cards since Nov 7, 2026); if a section is added, renamed or reordered,
  update both cards. Each card's first link is its board's **Best Bets (PDF)**
  (`docs/best-bets.pdf`, `docs/cfb/best-bets.pdf`), which the Update Actions write.
- All links are relative (`docs/`, `docs/cfb/`) so the page works at
  `/fb-value-board/`.
- A URL with a hash (e.g. `/fb-value-board/#games`) forwards to the NFL board, so links
  from when the root redirected there keep working. Keep that script.
- The Actions don't touch this file.

## Out of scope here

- This repo is the betting model as well as its site. Model work and page work are
  both done in the one CFB/NFL Model project (the separate Dashboards project was merged into it on
  Nov 3, 2026).
- Exception (Ryan's call, Oct 29, 2026): the defensive-player study (FEATURES.md, "Defensive
  players, re-tested and rated", scripts `experiments/def_*.py` and `cfb_def_test.py`) is
  done here, and anything from it that earns a place goes on both boards' games, cards and
  player projections through its own PR. Ryan sees the results and the plan before anything
  that changes the board is merged.
- Every page keeps the disclaimer: for research and entertainment, past results do not
  predict future results, and nothing here is betting advice.

## Cross-links between pages (Nov 26, 2026)

Small links that carry a game or a player from one page to its counterpart. None changes a number.

- **Board game page -> matchup dashboard:** "Full matchup on the dashboard" beside "All games", for
  the board's first listed week only (`DASH_DIR` in `site/template.html`; the college template gets
  `/cfb` and uses the game's ESPN `game_id`). The dashboards' "Open on the value board" link comes
  back to the same game page (`#<game id>`), no longer to the unlisted Matchups view.
- **Past weeks -> Weekly Review:** each graded game gets a "Review" link when
  `review/data/<league>/index.json` lists that week (`REVIEW_DIR`; the address is
  `review/#<league>-<week>-<away>-<home>` in lower case, the review's own slug).
- **Weekly Review game -> the board's past matchup** (`#matchups/<season>_w<week>/<game id>`):
  "Projected against actual on the value board" under the game's header.
- **Player card -> Prop Ladder:** `/prop-ladder/#sport=NFL&player=<name>` (CFB on the college
  board). Prop Ladder finds the player by name and says so when no props are posted.
- **Recommended -> board game:** an open pick's game links to `../#<game id>` (the id is inside the
  pick's id). A game not yet on the board opens the board's Games page. Graded picks stay plain
  text, and in the weekly report the links print as plain text.

## The Picks record page (Nov 28, 2026)

Ryan found the Recommended page hard to follow and approved a clearer layout (Design canvas
"Picks record page mockup"). `docs/recommended/index.html`'s record view (`recordPage()`) was
rebuilt; **the weekly reports (`reportPage()`), their PDFs, the data files and every number are
unchanged.** The address, the folder and the code names stay "recommended".

- **Title: "Picks record"** (page heading and browser tab). The weekly reports still say
  "Recommended: NFL week 12", and the site bar's menu still lists the page as "Recommended"
  until Ryan says otherwise.
- **Order of the page:** the title block; a status box that says in plain words whether anything
  has earned "Recommended" (`.verdict`); three tiles (record, $10 on every pick with the return,
  closing line value); one "What this means" sentence; the tracks as cards; open picks; week by
  week; then three rows that open (`details.row`): how the record is kept, what each status
  means, every pick ever published with the CSV files.
- **"What this means" is written by the page from the live figures** (ahead or behind, closing
  line value above or below zero, and "a small sample" under 300 graded picks). It keeps to the
  Project doc's rule on what may be said about the record: counts and ranges, never "accurate" or
  "winning". Change its wording only with Ryan.
- **Track cards lead with closing line value (review item I18, Dec 22, 2026; Ryan approved).** Both the
  printed card (`.track`) and the +EDGE card (`.eg-trk`) show the track's CLV first, with its ± (1 SE) and
  how many picks it covers (`clvBig`, `clvSub`; "None recorded" with no closes), then the record and the
  $10-a-pick total. On screen it is green or red only when it is more than 1 SE from zero, plain otherwise
  (`clvTone`). Display only: it is the recorded CLV in the data file, while the season review judges on the
  raw no-vig close. The cards also carry the name, status, the rule as the data file gives it, and progress
  toward 100 graded picks. Return, closing line value, picks to 100
  and the backtest note are in the table behind "Return, closing line value and backtest for each
  track" (the old `m-tracks` table, unchanged).
- **The NFL opener track says the board holds these bets at no stake (second review F42, Dec 30, 2026;
  Ryan chose to keep publishing it and approved the mockup).** While the board's opener rule (I1) holds
  NFL spreads, `recommended.opener_stake_hold` puts `stake_hold` on the track in `nfl.js`, and both cards
  show "Held at no stake on the board since Dec 19" with a "No stake on the board" tag. It reads
  `sheet.apply_opener_rule`, so the note goes at the first build after the gate opens. The date is the
  rule's start: if the gate ever opens and shuts again, change the wording. The gate counts the board's
  ledger, not this card's picks. Wording only: no pick, grade, total, status or stake reads it. The weekly
  reports, their PDFs and the open-picks list don't carry it. College openers are staked and have no note.
- **Open picks** show five rows with an All / College / NFL switch and a "Show all" button, on
  every screen size (`drawOpen()`). Columns are now Pick, Game, Book, Price, Track, Published; the
  phone card rules for `m-open` were rewritten for that order. The switch counts rows, so a bet on
  two tracks shows twice there and once in the tiles.
- **Every rule added for this is inside `@media screen` and never applies to `body.report`.** The
  NFL week 12 report was compared before and after: same text, same print rendering, same PDF.

## Retired and paused workflows (fix D5, Dec 4, 2026)

Ryan approved the list in the Project doc `claude/d5-workflow-inventory-2026-12-04.md`.
- **Retired** (workflow file deleted; the script and anything it saved under `experiments/out/` are
  kept, so a probe can be re-added by restoring its file from git history): College props probe
  (`experiments/cfb_props_probe.py`), Odds API Circa probe (`experiments/circa_probe.py`), Exchange
  depth probe (`experiments/exchange_depth_probe.py`), Odds API college futures probe
  (`experiments/futures_probe.py`), Kalshi trades probe (`experiments/kalshi_trades_probe.py`), Odds
  API refresh probe (`experiments/odds_refresh_probe.py`), Odds API ladder probe
  (`experiments/oddsapi_ladder_probe.py`), Polymarket history probe
  (`experiments/polymarket_history_probe.py`), Polymarket US discovery
  (`experiments/polymarket_us_discovery.py`), Probe availability pages
  (`scripts/probe_availability_pages.py`). Dec 30, 2026: Polymarket US log (`nflmodel/polymarketus.py`).
- **Paused** (disabled in the Actions tab; enable there to restart): **nfelo weekly save**
  (`nfelo-log.yml`; nothing reads `data/nfelo_log/` since the Nov 2 test, and nfelo keeps its own
  archive, so a gap can be refilled) and the **Inactives price log (trial)** (schedule removed; see
  its entry above). The QB starter check still reads nfelo and stays on.
- Kept because a scheduled check uses them: Kalshi maker fill (forward test Dec 21 and Jan 11), Polymarket look-back.

