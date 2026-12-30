# NFL Value Board

A model that projects every NFL game, compares its probabilities with the
betting market's, and prices each spread, total and moneyline by expected value.
The output is a static site in `docs/` that GitHub Pages can serve as is.

## What the site shows

- **This Week's Matchups** (`#matchups`): this week's games laid out like the
  matchup dashboards' home page (one row per game: spread, total, implied
  score from the line, stadium), in their graphite look. Each game (`#matchups/<game id>`)
  opens the two teams' cards with this game's projections instead of season
  stats: projected points, win chance, line and rating; projected pass and
  rush yards for and against (dials ranked among this week's teams); pass
  attempts and carries; season efficiency ranks from the team ratings; and
  every player's projected passing, rushing and receiving line. The Week select
  opens a past week from the archive (`#matchups/<season>_w<week>`): the same
  board and cards with the predictions as frozen at kickoff, and under each
  one, in blue, what happened: the final score, the result against the line,
  team yards, attempts and carries, and every player's actual line (those not
  projected before the game are tagged). **Past weeks** ends with the season to
  date: every graded week's record in one table, and the player projections'
  average miss and bias by position and stat.
- **Games.** A card for every game with the market and model spread, total and
  win probability, and the best price if one clears break-even.
- **A page for each game**, opened from its card:
  - game summary: first tracked line, current line, model, market-adjusted
    projection, projected score and win probability
  - how the spread is built: every input of the game model in points (team
    ratings, home field, rest, each quarterback, offensive line injuries, skill
    starters out, falling snap shares), adding up exactly to the raw model spread;
    the same for the total
  - quarterbacks: rating, effect on the spread and an eight-game EPA log
  - how they match up: each offense against the defense it faces across 15
    stats, with league ranks
  - recent form: last ten games straight up, against the spread and over-under
  - every price with EV, fair price and stake
- **Players**: projected passing, rushing and receiving for every player with a
  role, with how each number is built (share, team volume, efficiency, the
  defense, teammates out). See [PLAYERS.md](PLAYERS.md).
- **Past weeks**: every game's prediction and player projections as the board
  showed them at the last update before kickoff, graded against the result:
  the board's side of each spread and total, flagged bets, and each player's
  projection next to his box score. The player table has a Proj and an
  Actual column for each stat and sorts by any of them (click a header; again
  to flip it). Stored in `docs/archive/` by
  `nflmodel/archive.py` (frozen at kickoff, never rewritten after).
- **Team ratings** and the **model record** (backtest, key numbers, method).

## What it found

Backtested walk-forward on 3,431 games, 2014 through week 9 of 2026, graded at
closing prices (numbers as of Nov 11, 2026):

| | Model | Closing line |
|---|---|---|
| Average miss on the margin | 10.01 pts | 9.91 pts |
| Average miss on the total | 10.57 pts | 10.46 pts |
| Picks the winner | 66.3% | 66.3% |

| Raw model, one bet on every game | Record | Win rate | Return |
|---|---|---|---|
| Spreads | 1,768-1,576-87 | 52.9% | +2.5% |
| Totals | 1,708-1,692-31 | 50.2% | -2.7% |
| Moneylines | 1,859-1,559-12 | 54.4% | +0.1% |

**The model is close to the closing line and does not beat it.** A spread bettor
needs 52.4% at -110. Since 2019, the seasons the settings were not tuned on, the
spread picks are 52.1%.

So the dashboard prices bets from a market-adjusted projection: the market line,
moved toward the model by only as much as the model has earned. On sides that is
15.6% for games priced at the current line (the Friday weight, provisional since Nov 19,
2026; the game-day weight of 29% is only the fallback), 20.5% for early lines and 0 in
Week 18 (the market alone); on totals it is 5% (capped there; see FEATURES.md). Market-adjusted spread bets with EV above 2% went 832-702-33
(54.2%, +5.6% return, standard error 2.4%), but only 52.1% since 2019, so the
gain comes mostly from seasons the settings were chosen on and is not proof.

**What the weight is made of** (the Nov 11, 2026 review, FEATURES.md): against the
closing line since 2019 the model earns a weight of 0.26 ± 0.11, and nearly all of
it comes from knowing the actual starting quarterback and who is out. Without
those inputs it earns 0.08 ± 0.09: the team ratings add nothing the closing line
lacks. The backtest knows those inputs with certainty; the board knows them only
partly until kickoff. And of the EV the market-adjusted projection has claimed,
about a tenth has shown up in graded bets (0.11 ± 0.29, not distinguishable from
zero), which is why the EV the page leads with is record-adjusted (below).

### Against opening lines

The picture is better when the bet is placed at the opening spread instead of
the closing one. On 2,701 games since 2014:

| Model disagrees with the opener by | Record | Win rate | Return |
|---|---|---|---|
| any amount | 1,381-1,260-60 | 52.3% | -0.1% |
| 1+ points | 931-826-39 | 53.0% | +1.2% |
| 2+ points | 548-442-22 | 55.4% | +5.6% |
| 3+ points | 278-234-11 | 54.3% | +3.6% |

On the 2+ point bets the line later moved toward the model 49% of the time
and away from it 28%, for an average of +0.6 points of closing line value.
The same sides bet at the close won 52.7%. Since 2019 alone the 2+ point bets
are 54.7%, +4.3% ± 3.7%.

This test is deliberately strict: the model is not told about quarterback
changes announced during the week, and 353 games where a team had played the
previous Monday night are left out. It is still not proof. The 2+ point return
is 1.9 standard errors above zero (1.2 since 2019), and opening numbers move fast
and take small bets, so real results would land between the opening and closing
records.

Games four or more days away are marked on the board as early lines and priced
with the weight the model has earned against opening spreads (20.5%, against 29%
for closing lines with game-day information and 15.6% with Friday information): replaying that pricing on past openers flagged 940 bets that
went 495-425-20 (53.8%) and returned +2.7%, against the +3.5% the pricing claimed.

**So the model's value is early in the week.** By kickoff the market has
absorbed what it knows. Use it to find spreads that look off when they open, and
as a fair price to shop against.

### Wind and totals

Closing totals do not fully account for wind. Unders at the closing total in
outdoor games with 10 to 19 mph of recorded wind went 498-379-9 (56.8%, +10.4%
return), and 238-164-4 (59.2%, +14.3% ± 4.7%) since 2019. The effect shows up
from 2014 on and not before. The band was chosen after looking at every season
and the backtest uses wind measured at the game rather than a forecast, so it is
a lead to keep testing. The board tags games forecast in that band.

### Other stats tested

Sack rate, explosive plays, early-down passing, special teams, fumble luck,
quarterback CPOE, pace, travel, time zones, the West Coast early kickoff and
divisional games were each tested as additions to the model. None improved the
spread model under the old 2-standard-error bar; under the keep rule of Nov 4,
2026 (CONVENTIONS.md, "Model tests") the turnover-free pass and rush ratings
replaced the originals in the spread model, and special teams was re-checked
and left out (FEATURES.md, "Re-judging past tests under the keep rule"). Wind
and snaps per game improved the total model a little. Full results are in
[FEATURES.md](FEATURES.md); rerun them with `python experiments/feature_test.py`.

## College football board

A college version of the same board lives in `docs/cfb/` (on GitHub Pages:
`.../docs/cfb/`), built by `python run_cfb.py` from free cfbfastR data and refreshed by
`.github/workflows/update-cfb.yml` (daily August to January, plus Saturday midday and
afternoon runs; full backtest on Mondays). Code is in `cfbmodel/`, which reuses the NFL
rating engine, odds math, key-number curve and page design. The page is made from the
NFL page by `python site/make_cfb_template.py`, which stops if an NFL page change breaks
one of its edits.

Walk-forward on FBS-against-FBS games, settings chosen on 2017-2019, graded at −110 at
the consensus closing line:

| Since 2021 (4,203 games, through week 9 of 2026) | Model | Closing line |
|---|---|---|
| Average miss on the margin | 12.35 pts | 12.04 pts |
| Average miss on the total | 12.63 pts | 12.47 pts |
| Picks the winner | 73.2% | 73.4% |

It trails the line by about a point in weeks 0 to 5 and is level from week 6 on; in 2026 it
has trailed by about a point all season (12.4 against 11.5 through week 10), and two fixes
tested on Nov 11, 2026 were not kept (CFB_FEATURES.md). Against
opening totals (2021 on), betting the model's side when it is 3+ points off went
706-570-12 (55.3%, +5.6% ± 2.6%). See [CFB_FEATURES.md](CFB_FEATURES.md) for every test
(including "Where the edge lives", the record split by conference tier, day of week and
week of season) and [CFB_PLAYERS.md](CFB_PLAYERS.md) for the player projections.

College limits: official availability reports only for power-conference teams in
conference-game weeks (`docs/cfb/availability.json`; Covers.com, read daily into
`docs/cfb/designations.json`, covers the rest; players listed Out or Doubtful get no
projection; see `cfbmodel/designations.py`), historical lines are consensus averages with no prices, and current
prices come from ESPN's scoreboard (one book). When the `CFBD_API_KEY` secret is set, games
ESPN has not priced take their line from CollegeFootballData.com instead (`cfbmodel/cfbd.py`:
the consensus line, else DraftKings, else the first book listed; the game's line source says
which); without the key nothing changes. For research and entertainment.

## Quick start

```bash
pip install -r requirements.txt
python run.py                  # download data, rate teams, backtest, build docs/
python run.py --no-backtest    # weekly refresh, about 20 seconds
python -m pytest -q            # tests
python run_props.py all        # player props: grade, price, log (needs ODDS_API_KEY; PROPS.md)
```

Open `docs/index.html` in a browser. The data is inlined, so it works from disk.
Each game has its own address, for example `docs/index.html#2026_04_IND_WAS`.

To price bets at your own book's numbers, copy `lines.example.csv` to
`lines.csv`, edit the prices and re-run. Projections stay anchored to the
consensus line; only the prices being graded change.

## Publishing on GitHub Pages

1. Push the repo.
2. Settings, Pages: deploy from the `main` branch, `/docs` folder. (The live site is served from the
   repository root, where `index.html` is the Weekly Value Boards landing page
   linking to both boards; a URL with a hash such as `#games` forwards to the
   NFL board.)
3. Settings, Actions, General: allow workflows read and write permission.

`.github/workflows/update.yml` then refreshes the board daily during the season
and re-runs the full backtest on Tuesdays.

## How the model works

1. **Team ratings** (`nflmodel/ratings.py`). Pass and rush EPA per play, success
   rate and points, each solved as a ridge regression over all teams at once so
   ratings are opponent-adjusted. Recent games count more (9-week half-life),
   prior seasons count 55% as much, garbage time is dropped and single-play EPA
   is capped. The spread model uses the pass and rush ratings with turnover
   plays (interceptions, lost fumbles) left out (`nflmodel/features_ext.py`,
   Nov 2026); the total model uses the originals.
2. **Quarterback adjustment.** Each quarterback has a decayed, shrunk EPA per
   dropback, judged over about 80 team-weeks so a starter's value does not
   collapse after a few bad games. The rating is shrunk toward the quarterback's own
   PFF pass grades turned into EPA (`nflmodel/pff_qb.py`, Nov 2026), so a backup with
   snaps anywhere starts from his grades; one with no PFF games starts at 0.13 EPA per
   dropback below average. The feature is the gap between this week's starter and the
   quarterbacks who produced the team's pass rating.
3. **Market-implied ratings.** Earlier weeks' closing spreads and totals are
   solved into a rating per team. This carries injury and roster information the
   play-by-play cannot see. This week's line is never used as a feature.
4. **Game model** (`nflmodel/model.py`). Ridge regression for margin and total
   on the ratings, quarterback gap, a trailing home-field estimate, rest,
   missing offensive-line starters (`nflmodel/injuries.py`) and roof. The total model also uses wind and a snaps-per-game rating (pace).
   Refitted each season on earlier seasons only. The margin model has no
   intercept, so a neutral-site game gives neither team a home edge.
5. **Market blend.** `projection = line + w * (model - line)`, with `w` measured
   on the previous eight seasons. The early-line (opener) weight is the exception: it is
   measured on the latest eight seasons including this season's played games so far
   (`backtest.early_weight(every, last season + 1)`, `backtest.py:320`; 2019-2026 today),
   recomputed only on backtest builds and carried by the quick ones. Current-line games use the weight earned with Friday
   information (`config.FRIDAY_WEIGHT`, `nflmodel/bettime.py`; 0.156 for 2026), early
   lines the opener weight, and Week 18 spreads and moneylines the market alone
   (`config.FINAL_WEEK_MARKET`). The totals weight is capped at 5%.
6. **Wind** (`nflmodel/weather.py`). Upcoming outdoor games within a week get
   the Open-Meteo forecast for the kickoff hour; played games use the recorded
   wind. Every forecast is saved to `data/wind_log.csv`.
7. **Probabilities** (`nflmodel/distributions.py`). A discretised curve with
   key-number multipliers (a spread of 3 pushes 9.7% of the time; a bell curve
   says 3.5%; this says 8.6%). The curve is anchored so that with no
   disagreement each side equals the market's no-vig price.
8. **Pricing** (`nflmodel/bets.py`, `nflmodel/odds.py`). EV per dollar, fair
   price, and a quarter-Kelly stake capped at 3% of bankroll and 5% a game, all
   sides together. The stake is sized from the model probability shrunk toward the
   market's by the share of claimed edge that has shown up in the last eight
   seasons' graded bets (`backtest.edge_haircut`). That share is capped at 0 on
   both boards (`HAIRCUT_CAP = 0.0`: the college board since Nov 1, 2026, the NFL
   board since Dec 9, 2026, when its measured share, about 0.1, was judged not
   distinguishable from zero), so no stake is sized from the model's own edge; it is also 0
   whenever the factor has not been measured: it fails closed. **The EV the page leads
   with is record-adjusted** (Nov 11, 2026): the EV at that same shrunk chance
   (`ev_rec` on every bet and book quote), with the model's own claim under it as
   "model +x%". Price-beats-Pinnacle figures need no model and are shown as they
   are; opener and wind rows lead with their bucket's record. See FEATURES.md,
   "Edge tests, late October 2026", and CONVENTIONS.md, "Record-adjusted EV".

## The bet sheet and the ledger

The Games view opens with the **Bet sheet** (`nflmodel/sheet.py`): this week's bets grouped
by what the edge is made of, with the book and price to take, what the model's number is
built from (this week's news in red), how the sharp line has moved since the open and
whether to bet now or wait, the record of bets of that kind, and the stake. The tiers:

- **Price beats Pinnacle.** A retail price beats the sharp book's no-vig number at that line
  by 1% or more with no model at all. Sized against the sharp line.
- **Model off the opener.** The model is 2+ points off the opening spread (3+ on totals; in
  college totals only), where the backtests show the line tends to move its way. It counts
  only while the market has not taken it: once the line has moved more than half a point
  toward the model and what is left is under the threshold, the bet is marked **Missed**.
- **Wind unders** (NFL). An under in 10 to 19 mph of forecast wind.
- **Model edges.** Everything else the market-adjusted projection makes +EV on a spread or
  total. Moneylines are not bets outside the price tier: they have lost at every claimed edge
  since the holdout seasons.

**Not every tier carries a stake (as of Dec 29, 2026).** Two are held at no stake and shown as
"Tracked, no stake" until their own record beats Pinnacle's close: the college price tier (since
Dec 13, 2026, decision H-D3) and NFL opener bets (since Dec 19, 2026, decision I1). Model edges
carry no stake on either board (the haircut cap above). What is staked: NFL price and wind bets,
and college opener totals. The rules, and what releases each hold, are in CONVENTIONS.md, "Books,
exchanges and staking holds".

## The Recommended list

`docs/recommended/` is the public record of picks the site stands behind (`nflmodel/recommended.py`,
from Nov 20, 2026): six tracks, each one kind of pick under a rule fixed for the season, every one
starting on trial. A pick is published the first time its rule is met before kickoff, at the better
of DraftKings and FanDuel, and never changed; it is graded at that price on one flat unit, with a
rolling total at $10 a pick. Each league has a report for every week (a page and a PDF). The rules,
the bar a track has to clear to be called Recommended, and what may be said about the record are in
CONVENTIONS.md and the Project doc it names.

## Line movement and phone alerts

The opener edge is the line moving to the model, so the **Line movement** section under the
Bet sheet lists every side the model is far enough off the opener to be in that bucket (NFL
spreads 2+, college totals 3+ and spreads 5+; the rest folded away): model, opened, now, how
much of the gap the market has closed, a status, and whether the board stakes the side ("Staked $X",
"Tracked, no stake" or "No stake"). It tracks lines; it is not a list of bets. **Live**: the gap at
today's line still clears the threshold. **Partly gone**:
the line has come part of the way. **Missed**: it has reached the model. Each row has the
side's 6-point teaser leg and whether it clears a two-team teaser at -120 (73.9%), with Wong
legs marked.

After every Market lines snapshot the section is re-measured at Pinnacle's newest line
(`docs/moves.json`), and any side that is new or changes status is pushed to the phone, with its
stake status. To
get the pushes: install the **ntfy** app (iOS or Android), subscribe to a topic name only you
know (a long random string), and save that name as the repository secret `NTFY_TOPIC`
(Settings, Secrets and variables, Actions). The same alerts are posted to the open
`opener-alerts` issue, which mentions the owner, so the GitHub app notifies too.

The same topic also gets a message when a board build changes a bet on the Best bets card that has not
kicked off: it left the card, a DraftKings or FanDuel price went past its "still a bet to" number, or the
Kalshi ceiling moved (`nflmodel/cardpush.py`). Information only.
It also gets one when the NFL board publishes a teaser, with a link to the **Log teaser price** Action, where
its real FanDuel and DraftKings prices are typed in (`nflmodel/teaserprices.py`), and a reminder to check
those prices 28 days after they were last read.

The whole week fits on one document, **Best bets** (`#bestbets`): the card in tier order, the
teaser legs that clear, and the week's prop flags. The Bet sheet links to it, the Update
Actions render it to `best-bets.pdf` next to each board (`scripts/build_pdf.py`), and the
landing page links the PDFs. What the model thinks but is not a bet is on a second document,
**Model leans** (`#leans`, `model-leans.pdf`): every game's lean, and on the NFL board the
model's own edges, which carry no stake there and are kept off the card.

The **Best Bets record** (Model record page, `nflmodel/bestbets.py`) counts only the bets on
the Best bets card, as the card stood when each game kicked off, at the book, line, price and
stake it named, week by week. Bets that came off the card before kickoff are not in it; the
Live record keeps every bet ever flagged at its first price.

Stakes are quarter Kelly, capped at 3% a bet, 5% a game and 10% a week: when the week's bets
add up to more, every stake that week is scaled down by the same factor.

Every flagged bet goes into the **ledger** (`nflmodel/ledger.py`, `data/ledger.csv`) at the
book, line and price it was first flagged at (and `ledger_status.csv` notes when the board
withdraws it before kickoff, so the Live record reads both ways: every bet flagged, and only
those still on the sheet at kickoff), and is graded on the result and on closing line
value against Pinnacle's close (on both boards; the college board's was missing until
Nov 11, 2026); the Model record page leads with that live record, which also splits it
into **DraftKings, FanDuel + Kalshi**, where Ryan bets (Kalshi since Nov 26, 2026), and the other books (`ledger.by_books`). Its
**Pinnacle moved our way** column (Nov 30, 2026, `ledger_discovery.csv`) splits closing line
value in two: how far Pinnacle's own price moved toward the bet between flag time and kickoff
(the model saw it first) as against a slow retail price that Pinnacle never moved to. Before
kickoff, each open bet on the Bet sheet shows the same measure so far: **Pinnacle since
flagged** (`ledger.pin_moves`). The
Teasers section prices every leg with 6 or 7 points added off the key-number curve (Wong
legs marked), and each game's page carries the alternate-line ladder with fair prices
(`nflmodel/alts.py`).

Each game's page also has a **Derivatives** table (`nflmodel/derivs.py`): every book's team
totals and first-half spread, total and moneyline, each priced at its own line off the same
curves. A team total is the margin and total curves combined (home points are half of total
plus margin); a first-half line uses a half-game curve fitted on half-time scores with the
halves' own key numbers (a tie at the half is common). Where Pinnacle quotes the derivative,
its no-vig number is carried to each book's line and a price that beats it by 1% is a
**Price beats Pinnacle** bet on the sheet and in the ledger (first-half rows are graded on the
half-time score). The curve's own opinion on derivatives is not graded yet, so nothing else
in that table is a bet (FEATURES.md, "Derivative markets").

## Market lines

`data/market/` holds snapshots of every upcoming game's spread, total and moneyline at
Pinnacle, DraftKings, FanDuel, BetMGM and Kalshi, from The Odds API (`nflmodel/market.py`,
`run_market.py`, the **Market lines** Action: three a day in season and hourly from Sunday
night to Tuesday, when the week's lines open, plus hourly on game days for the league
playing (college Saturdays, NFL Sundays and Thursday nights), each game-day snapshot followed
by a quick rebuild of that board so its prices are never much more than an hour old; any
snapshot that sends a line-movement alert also rebuilds that league's board, any day; GitHub
often skips the three daily runs, so the **Watchdog** Action (`watchdog.yml`, `scripts/watchdog.py`)
starts a plain snapshot 40 minutes after each one that did not run, and starts the College
availability check in the Game Day report hours when that was skipped). The
**Kickoff refresh** Action (`kickoff.yml`, `nflmodel/kickoff.py`) adds a snapshot and rebuild
35 and 20 minutes before each kickoff window (the first kickoff of each 30-minute cluster;
NFL and college refreshes within 5 minutes of each other run as one), so the Best bets card
is frozen on prices about 20 minutes old. It runs every 30 minutes, plans the next 5.5 hours
from the boards' kickoff times and waits in place, so GitHub's skipped schedules don't matter;
Market lines takes a `league` input (both, nfl, cfb) for these single-league snapshots. After
a window's 20-minute refresh its Best bets card (as the record will grade it) goes to the phone
through ntfy (`NTFY_TOPIC`) and as a comment on the week's `best-bets` issue (one per betting week,
Tuesday to Monday; the first alert of a new week closes the old issue), which GitHub emails;
an empty card sends nothing. It shows only DraftKings and FanDuel: each bet at the better of
the two that still qualifies (a price bet must beat Pinnacle's no-vig number by `PRICE_MIN`,
any other tier must be +EV), or marked NOT A BET there with the best DK/FD price. A
price bet built on prices more than 3 hours old is greyed on the sheet with "Check the price". Only rows that changed are stored, so a
month of both leagues is a few thousand rows. Pinnacle is the sharp reference: the boards
anchor their projections to its no-vig price where it quotes the game, and score every other
book's price at that book's own line. Kalshi contract prices are charged the exchange's fee
(`odds.kalshi_effective_odds`: 7% x p x (1-p) per contract as a taker, 1.75% as a maker;
Kalshi's fee schedule effective July 7, 2026, cited in `odds.py`) before EV. Every Kalshi
quote also says where a resting (maker) order is worth posting (`odds.kalshi_post_at`,
`post_at` on the quote): the highest contract price in cents that is still +EV after the
maker fee against the chance the stakes are sized from (the model shrunk toward Pinnacle by
the haircut: Pinnacle's own number on the NFL board), and the price that matches the best retail book's EV
(`post_match`). The game page's Every book and Derivatives tables, the Bet sheet's Where
cell and the Best bets card show it as "Kalshi: pay no more than Xc", worded as a ceiling since
Dec 1, 2026: resting orders left at that price filled mostly when the line had moved against
them (`experiments/kalshi_maker_fill.py`). Every staked card bet also says how far its line and its DraftKings and FanDuel prices can move before it stops meeting its own rule ("Still a bet to"), and when the prices were checked (review item I3, Dec 19, 2026; CONVENTIONS.md). The boost calculator's Kalshi options apply the taker or the maker fee. `run_market.py status` says what is stored; `run_market.py alerts` measures the line
movement against the model at Pinnacle's newest line and writes the alerts (Line movement, above).
`run_market.py derivatives` adds the derivative markets (team totals, first-half spread, total
and moneyline) for the soonest games, one event at a time as The Odds API serves them, under
a credit budget per run (`market.DERIV_BUDGET`): NFL on Thursday, Saturday and Sunday mornings,
college on Fridays, about 1,500 credits a month on top of the main snapshots' 1,400.

On the boards, a game Pinnacle quotes is anchored to Pinnacle's line and prices rather than
the consensus (its card and page say so), each side's table shows the best price among
DraftKings, FanDuel and Kalshi (the books Ryan bets; BetMGM is listed in Every book as "Not your
book" and never makes a bet or a stake, H-D1, Dec 13, 2026) at that book's own line with a "beats Pinnacle" chip
when the price is better than the sharp no-vig number on its own, and Past weeks grade every
flagged bet's closing line value against Pinnacle's close. The Market lines Action pushes
line-movement alerts to the phone (ntfy) and posts them to a GitHub issue labelled `opener-alerts`.

**Past seasons' lines** (`nflmodel/marketbackfill.py`, the **Market line backfill** Action, by
hand only): Pinnacle, DraftKings and FanDuel spreads, totals and moneylines from The Odds API's
historical endpoint, one "open" snapshot each Monday 12:00 UTC and one "close" ten minutes
before each cluster of kickoffs (NFL within 30 minutes, college within two hours), saved under
`data/market/history/<league>/<season>/`. One call returns every game's lines at that minute
(30 credits with three markets); `run_market.py backfill --league nfl --season 2024 --plan`
prints what a run would fetch and cost, free. `experiments/pinnacle_grade.py` grades the
price tier, the opener gap and closing line value against Pinnacle's real open and close
(FEATURES.md, "Graded against Pinnacle").

## Honest limits

- Rating settings were tuned on 2014 to 2018. Some structural choices (adding
  market-implied ratings, the eight-season blend window) were made after seeing
  all seasons, so even the post-2019 numbers are slightly optimistic.
- Starting quarterbacks in the backtest are the actual starters from the games
  file. Those are normally known before kickoff, but not always.
- Injuries other than quarterback changes and the offensive line are only seen
  through earlier lines and the current line. For upcoming games, game-day
  inactives are not known, so only injured reserve and Out/Doubtful count.
  News the official sources have not caught up with yet (a starting quarterback
  named midweek, a player ruled out before Friday's report) can be entered by hand
  in `data/overrides.csv`, one row per player per game (see `nflmodel/overrides.py`). A
  `starter` row drives both the game model's quarterback and the player projections.
- Weather is wind only. The backtest uses wind recorded at the game, so the
  wind feature and the wind under will look better in testing than they will
  live, where a forecast is used.
- Opening lines cover spreads only, for about 88% of games, and their exact
  posting time is not known. `data/line_history.csv` also records each game's
  line the first time the board sees it and whenever it moves.
- Matchup ranks are season to date, so they are noisy in the first few weeks.
- Moneyline no-vig prices use the proportional method, which slightly
  overstates underdogs.

## Layout

```
run.py                    command line entry point
nflmodel/
  config.py               paths and settings
  data.py                 download nflverse data, cache per-season aggregates
  extra.py                extra per-game stats (sacks, pace, special teams, CPOE ...)
  features_ext.py         candidate features and the extended rating engine
  weather.py              wind forecasts for upcoming games, and the forecast log
  injuries.py             missing starters by position group (reports, rosters, snaps)
  overrides.py            hand-entered starters and outs from data/overrides.csv
  sheet.py                the bet sheet: tiers, opener gaps, line moves, what each number is made of
  alts.py                 alternate lines and teaser legs off the key-number curve
  ledger.py               the bet ledger: flagged bets at their first price, graded against the close
  market.py               game lines from several books (Pinnacle, DK, FD, BetMGM, Kalshi), data/market/
  marketbackfill.py       past game lines (Pinnacle, DK, FD) from the historical endpoint
  def_ratings.py          defender ratings and missing-defender features (shadow test only)
  defense.py              team defensive rates from PFR (shadow test only)
  shadow.py               the shadow test of the defensive inputs, logged to data/shadow/
  players_data.py         player box scores from play-by-play
  players.py              player projections, backtest summary and board output
  pff_routes.py           PFF route share for the New projections (private data, read at build time only)
  ratings.py              team, quarterback and market-implied ratings
  model.py                margin and total models, market blend
  distributions.py        key-number curve, anchoring, width fit
  odds.py                 implied probability, vig removal, EV, Kelly
  bets.py                 price every bet on a set of games
  backtest.py             walk-forward grading and summaries
  slate.py                upcoming games, line tracking and the ratings table
  matchup.py              per-game pages: breakdown, quarterbacks, ranks, trends
  pipeline.py             runs everything, writes docs/
  propdist.py             player-prop distributions (counts, yards, early exit, lines)
  props.py                prop probabilities from the player projections
  propsim.py              same-game combinations (correlations by kind of pair)
  oddsapi.py              The Odds API client, with a credit log
  propmarket.py           vig removal, edge, EV, flags and stakes for props
  proplog.py              the append-only prop log, grading, closing line value
  propbackfill.py         past prop prices from the historical endpoint
site/template.html        site template (no build step, no dependencies)
docs/                     generated site: index.html and data.json
index.html                Weekly Value Boards landing page (links to both boards)
img/                      league logos for the landing page
data/cache/               small per-season aggregates (committed)
data/line_history.csv     lines as first seen and as they move
data/wind_log.csv         wind forecasts as fetched
experiments/feature_test.py  test candidate features walk-forward
experiments/qb_test.py       quarterback-change settings
experiments/qb_draft_prior_test.py  a backup's prior by draft round (not kept)
experiments/line_move_test.py       line movement as a feature and as a bet filter (not kept)
experiments/injury_test.py   missing starters by position group
experiments/players_test.py      player projections against baselines
experiments/players_ablation.py  which pieces of the player model help
PLAYERS.md                how player projections are built, and how they have done
run_props.py              player props: price, log, grade, backfill
run_market.py             game-line snapshots, status, opener alerts and the past-lines backfill
experiments/props_calibration.py  prop distributions, calibration report, fitted parameters
experiments/props_real_lines.py   the prop model against past DraftKings and FanDuel lines
experiments/pinnacle_grade.py     price tier, opener gap and CLV against Pinnacle's past open and close
PROPS.md                  player props: method, calibration, market, log
data/prop_params.json     fitted prop distributions
data/props/               prop log, results, snapshots, credit usage, past prices
FEATURES.md               results of the October 2026 feature tests and the edge tests
tests/test_model.py
```

## Data

Play-by-play, schedules, results and closing lines come from the
[nflverse](https://github.com/nflverse) project. Opening lines come from the
[nfelo](https://github.com/greerreNFL/nfelo) project's public game file. Player-prop
prices come from [The Odds API](https://the-odds-api.com) (DraftKings and FanDuel). Route
participation for the player projections comes from PFF (licensed; read at build time from a
private repo, never published here). Wind
forecasts come from [Open-Meteo](https://open-meteo.com). Check their terms
before redistributing the data.

For research and entertainment. Nothing here is betting advice.
