# Weekly digest task (set up Nov 25, 2026 in the CFB/NFL Model project; changed Dec 2, 2026)

Instructions for the scheduled task **Weekly digest**, which runs Tuesday afternoon after both
Weekly Reviews (college on Monday, NFL on Tuesday at 1:47 pm ET). Written by Claude at Ryan's
request: one short digest a week of what changed in the model, which tests ran and what they
found, how the picks did and what needs a decision from him. It goes to him as one message (phone
and email), and the same digest is saved to his private **Weekly Digest** page, which lists past
weeks by release date in its top bar.

**Changed Dec 2, 2026 (Ryan's request):** the digest no longer includes his own bets, and it has
its own page. Never mention his bets.

**Changed Dec 22, 2026 (Ryan's request, Review tracker I23):** the digest also covers basketball (NBA
and college), in a section of its own (step 5b), and runs through April. Football's sections are
unchanged. Decisions and failing Actions for both sports go in "Needs a decision".

**Scope.** This task reads. It writes one thing: a digest document in the Weekly Digest page's own
data (step 6). It never commits, opens pull requests, starts Actions, changes the model, the
betting logic, the boards or any file in any repo, and never spends Odds API credits.

**Private.** The digest goes only into the message to Ryan and his private page. Never write it
into a repo, a public page, an issue or a pull request. PFF data stays private too: quote no PFF rows.

GitHub here: GraphQL is blocked, so use `gh api` (REST) only.

## The week

"The week" is the seven days ending last night: last Tuesday through Monday. The NFL week that
just finished is the latest week whose games are all played (through Monday night); the college
week is the one played last Thursday to Saturday. Name both by number in the digest.

For basketball, the week is the game nights dated last Tuesday through last night (Monday).

**When football is over** (no finished football week since the last digest): leave out steps 2 to 4 and
their three sections, unless something in fb-value-board changed the model or a test was written up.
Basketball and "Needs a decision" go on. The title is then "Week of <Mon D> (basketball)".

## Steps

1. **Repo.** cd /home/claude/fb-value-board (if missing: `git clone
   https://github.com/rhyman7/fb-value-board.git /home/claude/fb-value-board`, allow 10 minutes),
   then `git fetch origin main && git checkout main && git merge --ff-only origin/main`.
   If the clone is shallow, deepen it to cover the week (`git fetch --shallow-since=<10 days ago> origin main`)
   before any `git log --since`: at a shallow boundary every file shows as added.

2. **What changed in the model.** The seven days ending now:
   - `gh api "repos/rhyman7/fb-value-board/pulls?state=closed&sort=updated&direction=desc&per_page=100"`
     (and `&page=2` if every row on page 1 is in the week): the pull requests with `merged_at` in the
     week. For each, `gh api repos/rhyman7/fb-value-board/pulls/<n>/files --jq '.[].filename'`.
     A pull request **changed the model** if it touched `nflmodel/`, `cfbmodel/`, `data/*.json`,
     `data/cfb/*.json` or `data/overrides.csv` by hand (skip the late-availability tasks' own
     "NFL late availability" pull requests and anything a task or Action merges on its own;
     count those in one line). Read each one's description. List each change that moves a number
     on the boards (projections, prices, stakes, which bets are flagged) in one line: what it does,
     in plain words, and its number. Put changes that only record, log or display something in one
     line together. List other merged pull requests (pages, tasks, docs) in one line together.
   - `git log --since="7 days ago" --format='%ad %s' --date=short -- data/whats_live.json`: if the
     list of provisional changes moved, say what was added or removed (compare the `applied` ids with
     the version from before the week). Say how many provisional changes are live now (`applied` in
     that file). If a change kept under the rule this week is not in `applied`, say so in one line.
   - If nothing changed the model, say "No model changes this week."

3. **Tests run this week.** Every pre-set model test whose result was written up in the week: the
   merged pull requests of step 2 and the open ones (step 5) whose title or description reports a
   test result ("nothing kept", "kept", "passed", "result", "trade-off"). One line each: what was
   tested, in plain words, and the outcome (kept, nothing kept, trade-off for Ryan, or partly kept:
   which piece), with its number. Report a test that kept nothing as plainly as one that kept
   something. If there were none, say "No tests written up this week."

4. **How the picks did.** For each league (`nfl`, `cfb`), short:
   - The Recommended list, `docs/recommended/<league>.js` (the text after `window.RECOMMENDED.<league>=`
     is JSON). From `weeks`, the entry for the finished week: `w`-`l`-`p`, `dollars` (at $10 a pick),
     `roi`, `clv`, and how many are still open. From `picks` with that `week` and `dup` false: each
     track's record and dollars that week (group by `track`; names are in `tracks[].name`), in one
     line. From `all`: the season record and dollars.
   - The board's own records, `docs/data.json` (NFL) and `docs/cfb/data.json` (college): the
     finished week's entry in `ledger.by_week` (flagged bets: W-L-P, `units`, `clv`) and in
     `best_record.by_week` (Best Bets card: W-L-P, `roi`), in one line per board.
   - **Release gates** (added Dec 30, 2026, second review F21): `python3 -m nflmodel.gatepush --status`
     from the repo's root prints one line for each football gate that decides whether a kind of bet
     carries a stake. Put them in one item per board, in plain words: held or open, the average and its
     error on how many bets, and what it still needs. Say which one is closest, and say if one changed
     this week (the phone push says so when it happens). Team totals and first halves get no closing
     value yet (second review F23), so their gate can't open: say so in a few words while it shows no
     graded bets. A line ending "NEEDS RYAN" goes in "Needs a decision" too: it is his
     Dec 30, 2026 condition for looking at the gate rule again (F22). If a line says the staked bets couldn't
     be counted, run `pip install pandas numpy` and try once more. A held gate is not a problem to fix. The two NBA
     groups are in step 5b.
   - One line on the week ahead: how many picks are open on the Recommended lists for the coming
     week(s) (`weeks` entries with `open` > 0).
   Report plainly, including a losing week. Don't explain a result the data doesn't explain.

5. **What needs a decision from Ryan.** Only things in evidence:
   - Open pull requests in rhyman7/fb-value-board, rhyman7/nfl, rhyman7/cfb, rhyman7/rhyman7.github.io,
     rhyman7/prop-ladder, rhyman7/bb-value-board, rhyman7/nba and rhyman7/cbb (`gh api repos/rhyman7/<repo>/pulls --jq '.[]|[.number,.title,.created_at]|@tsv'`):
     each one, with how long it has been open.
   - A result written up this week as a trade-off for him: in the pull requests of steps 2 and 3
     and in FEATURES.md, CFB_FEATURES.md, PLAYERS.md and PROPS.md, lines added this week
     (`git log --since="7 days ago" -p -- FEATURES.md CFB_FEATURES.md PLAYERS.md PROPS.md`; ignore
     merge commits, which can show a whole file as added) that say "trade-off" and are not followed
     by "applied", "not kept", "waiting" or "Ryan's call". Name each in one line. (Since Dec 3, 2026 a
     trade-off doesn't go live: Ryan's decision is whether to record it as waiting, switched off with a
     shadow column, or drop it. CONVENTIONS.md, the keep rule.)
   - Anything failing: for each of the eight repos, the latest run of each Action
     (`gh api "repos/rhyman7/<repo>/actions/runs?per_page=40" --jq '.workflow_runs[]|[.name,.status,.conclusion,.created_at]|@tsv'`,
     first row per name) whose conclusion is not success, skipped or cancelled; and one still in
     progress after more than 2 hours (not bb-value-board's "NBA pre-tip updates", which runs all
     evening by design).
   - Candidate tests the two Weekly Reviews named this week: `review/data/<league>/index.json`,
     the latest week's `real_misses` (count them and name the games; say whether the market missed
     them by about as much (`mkt`). They are candidates only; nothing changes the model without the
     keep rule and Ryan's go-ahead).
   - A date coming up in the next two weeks that he set (for example the January rechecks run on
     Jan 11, 2027; a board's season ending).
   If there is nothing, say "Nothing needs a decision this week."

5b. **Basketball** (step added Dec 22, 2026). One section, at most about 8 items, NBA first. Get the
   repo: `git clone https://github.com/rhyman7/bb-value-board.git /home/claude/bb-value-board` (or, if it
   is there, fetch and fast-forward main as in step 1). If it can't be reached, the section is one
   line with the exact error, and the rest of the digest goes out as usual.
   - **Changes and tests.** The pull requests merged in the week, as in steps 2 and 3, in
     rhyman7/bb-value-board. A pull request changed the model if it touched `nbamodel/`,
     `cbbmodel/` or `data/*.json` by hand and moves a number on a board; read its description, since
     many of them only record or display something. One line each for a model change and for a test
     result (the test record is README.md); everything else in one line together. If there were none,
     say "No basketball model changes or tests this week." From `data/whats_live.json`: how many
     pieces are live (`applied`) and waiting (`waiting`), and any that moved.
   - **How the models did**, one line per league, from `docs/archive/nba/index.json` and
     `docs/archive/cbb/index.json`. Take the `nights` in the week and add them up: `ats` (w, l, p),
     and `model_mae` and `line_mae`, each weighted by that night's `with_line`. Then the same figures
     from `season`. Lead with the miss (model against the line), since that is the test the model has to
     pass, and say plainly when the line was better. The record against the spread is the model's side
     of every game: the basketball boards stake nothing, so never call these bets or picks. Leave
     over/unders out.
   - **NBA tracked groups**, one line each, season to date. Tracked props, `docs/nba/prop_picks.json`:
     `status` (and `stopped_since`), and `release`: `mean_pts` plus or minus `se_pts` on `n` of `need`.
     Sharp-price spreads, `docs/nba/sharp.json`: `status`, and `release`: `mean` plus or minus `se`
     on `n` of `need`. Say "tracked, not bets", and say if a status changed this week
     (`git log --since="7 days ago" -p -- <file>`, looking only at `status`).
   - Never quote prices or rows from the logs, and don't explain a result the data doesn't explain.
   - A basketball pull request, trade-off, failing Action or date that needs Ryan goes in "Needs a
     decision" (step 5), starting with "Basketball:", and not here.
   - Out of season (July to mid-October, or no graded night in the week), leave the section out.

6. **Save the digest to the Weekly Digest page.** Read and write the page's data with the built-in
   `ArtifactData` tool (ToolSearch `select:ArtifactData`) and the artifact URL
   https://claude.ai/artifact/6VRRLYBbC66u7pqTT74sve
   (if that tool is missing, try ToolSearch `select:mcp__claude-artifacts__db_get,mcp__claude-artifacts__db_write`).
   Write one document: collection `digests`, document id `<today as YYYY-MM-DD>` (op `set`; if it
   already exists, read it for its version and pass it as `if_version`):
   `{"title": "Week of <Mon D> (NFL Week N, college Week M)", "date": "<YYYY-MM-DD>", "summary": "<two sentences: the headline>",
     "sections": [{"heading": "What changed in the model", "items": ["<one line>", ...]},
                  {"heading": "Tests run this week", "items": [...]},
                  {"heading": "How the picks did", "items": [...]},
                  {"heading": "Basketball", "items": [...]},
                  {"heading": "Needs a decision", "items": [...]}]}`
   Plain text only in every string (the page shows them as text): no Markdown, no HTML. Keep the
   five headings exactly as written and in that order (leave out a section only where a step says to). At most about 8 items a section, one
   sentence each. The page lists digests by `date` in its top-bar date picker, newest first, and
shows the title, the summary and each heading with its items.
   If the page can't be written, say so in the message.

7. **Send the message** with SendUserMessage (load it with ToolSearch if hidden): the same
   parts, short enough to read on a phone (about 18 lines in all, 3 or 4 of them basketball), most important line first,
   ending with the page's address so he can open past weeks:
   https://claude.ai/artifact/6VRRLYBbC66u7pqTT74sve
   Then end the run's final reply with the same digest, because the phone notification and the
   email are made from that reply. Send it every week in season, even a quiet one. It runs from
   August through April. The last run in April says the task is finished until August.

If anything is unclear, or a step would change a file in a repo, stop and tell Ryan instead.
