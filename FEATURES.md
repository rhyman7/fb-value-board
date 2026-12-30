# Feature tests, October 2026

Which stats beyond the base model help find bets? Each candidate was added to
the model on its own and scored walk-forward. A feature earned a place only if
it lowered the raw model's average miss on the **tuning seasons (2011-2018,
out of sample)**. The **holdout (2019 to week 6 of 2026, 2,052 games)** is the
check, not the selector. Reproduce with `python experiments/feature_test.py`.

## Margin (spreads and moneylines)

Base model average miss: 10.251 points (tuning), 10.013 (holdout). Change when
each stat is added; negative is better.

| Candidate | What it measures | Tuning | Holdout | Kept |
|---|---|---|---|---|
| Sack rate | pass protection against pass rush | +0.005 | +0.002 | no |
| Explosive play rate | passes of 20+ yards, runs of 10+ | +0.002 | −0.001 | no |
| Early-down pass EPA | 1st and 2nd down dropbacks | +0.001 | −0.006 | no |
| Special teams EPA | kicks, punts, returns, net | +0.001 | +0.000 | no |
| Fumble-recovery luck | lost fumbles against half of all fumbles | +0.005 | +0.002 | no |
| QB CPOE gap | starter's completion % over expected vs the team's usual | +0.003 | +0.002 | no |
| Pace (seconds per snap) | neutral-situation tempo | −0.001 | +0.001 | no |
| Snaps per game | volume | +0.003 | +0.003 | no |
| Travel distance | away team's trip | +0.005 | +0.005 | no |
| Time zones crossed east | body clock | +0.010 | −0.000 | no |
| West Coast team, early kickoff | the classic 1 p.m. spot | +0.030 | +0.008 | no |
| Divisional game × home field | familiarity shrinking home edge | +0.000 | +0.003 | no |

**None helps.** Every change is a few hundredths of a point either way, which
is noise. The base model already carries what these stats say (EPA and success
rate absorb most of them; quarterback swaps and earlier lines carry the rest),
and the market prices the situational spots. The spread model is unchanged.

## Totals

Base model average miss: 10.629 (tuning), 10.522 (holdout).

| Candidate | Tuning | Holdout | Kept |
|---|---|---|---|
| **Wind (mph, outdoor games)** | **−0.023** | **−0.043** | **yes** |
| **Snaps per game (pace)** | **−0.011** | **−0.006** | **yes** |
| Wind above 10 mph only | −0.001 | −0.019 | no (wind covers it) |
| Seconds per snap | +0.004 | −0.005 | no |
| Explosive play rate | +0.015 | −0.006 | no |
| Sack rate | +0.002 | +0.002 | no |
| Early-down pass EPA | +0.001 | −0.003 | no |
| Fumble luck | +0.002 | +0.000 | no |
| Cold (below 45°F) | +0.003 | −0.001 | no |

With wind and snaps the totals model's holdout miss falls from 10.52 to 10.48
points. The closing total is still 10.39, so the model does not beat the market
on totals.

### Totals as bets

Totals the board flagged as positive EV lost money in every version tested,
before and after these features:

| Total features | EV-flagged totals, 2014-2026 | Return |
|---|---|---|
| Base | 61-76 | −12.4% |
| + snaps | 129-146 | −7.9% |
| + wind | 249-281 | −8.0% |
| + wind + snaps | 332-353 | −5.3% |

The new features made the projection better but also raised the weight the
board put on the model for totals (to 20% for 2026), which would have flagged
more of these losing bets. So the totals weight is now capped at 5%
(`TOTAL_WEIGHT_CAP`): totals stay close to the market.

### The wind under

Closing totals do not fully account for wind. Unders at the closing total in
outdoor games, by recorded wind:

| Wind | Unders | Win rate | Return | Close minus final |
|---|---|---|---|---|
| 0-9 mph | 884-945-21 | 48.3% | −5.9% | −0.9 |
| 10-14 mph | 358-276-5 | 56.5% | +9.8% | +0.9 |
| 15-19 mph | 140-103-4 | 57.6% | +11.8% | +2.2 |
| 20+ mph | 41-37-1 | 52.6% | +2.0% | +0.2 |

| 10-19 mph, by era | Unders | Win rate | Return (± 1 s.e.) |
|---|---|---|---|
| 2006-2013 | 96-92-3 | 51.1% | +0.1% ± 7.1% |
| 2014-2018 | 164-123-2 | 57.1% | +11.6% ± 5.7% |
| 2019 on | 238-164-4 | 59.2% | +14.2% ± 4.7% |

The effect is consistent since 2014 and about three standard errors above zero
since 2019. Two cautions:

1. The 10-19 mph band was chosen after looking at every season, so the record
   is optimistic. Track it going forward before staking much on it.
2. The backtest uses the wind recorded at the game. A live bet uses a forecast
   made earlier, which is less accurate, so real results will be weaker.

The board now shows a wind tag on games forecast at 10-19 mph, the forecast in
each game's header, and this table in the model record.

**Back-test on archived forecasts (set Dec 1, 2026; results to follow).** Caution 2 above,
measured: the **Forecast history** Action with "wind" ticked caches the kickoff-hour wind
forecast (game morning from 2022; 1, 2 and 3 days ahead from 2024) in
`data/cache/forecast_wind_history.csv`, and `python experiments/wind_forecast_backtest.py`
grades the under on it (`experiments/out/wind_forecast_backtest.json`). Rule, written before any
wind forecast was fetched: the primary bet is the under when the forecast one day ahead is
10-19 mph, 2024 on, at the closing total and the nfelo opener. The tier keeps its half stake only
if that wins more than 52.4% at both lines with the score averaging below the close; otherwise
taking it off the stakes goes to Ryan. Other leads, 10-14 and 15-19 apart, the same games on
recorded wind and the "total already dropped 1.5" skip are reported and do not decide. The band
is not re-chosen on this data.

**Result (Dec 1, 2026): the half stake stays.** Primary, forecast 10-19 mph one day ahead, 2024 to
Nov 2026 (126 games; 2024 has 146 of its outdoor games with a forecast): **72-54 at the close
(57.1%, +9.1% ± 4.5%)**, finals 1.23 below the close; **67-45-1 at the nfelo opener (59.8%,
+14.2%)**. By season at the close: 2024 21-22, 2025 30-20, 2026 21-12. Reported, not deciding: game
morning (2022 on) 110-67 (62.1%); 2 and 3 days ahead 82-62 and 70-54; 10-14 mph 57-43, 15-19 mph
15-11; without totals already down 1.5+ (approximated with the opener) 49-39; the same seasons
graded on recorded wind 53-50. The forecast-based record holds up as well as the recorded-wind one
did on these seasons; it is far short of a firm answer, so full stake is not decided here.

### Wind and yardage props (tested Dec 1, 2026: both pieces pass, nothing on the boards changed)

Wind is already in the projections, so this asks whether DraftKings and FanDuel under-adjust. The under
at the better book's main line (close snapshot) in outdoor games forecast 10-19 mph on game morning
(`data/cache/forecast_wind_history.csv`), against calm (<10 mph) games. Tuning 2023-24, holdout 2025
(2026 close files hold no yardage lines). `python experiments/wind_prop_unders_test.py`; plan and results
in the Project docs `claude/plan-wind-prop-unders-test-2026-12-01.md` and
`claude/wind-prop-unders-results-2026-12-01.md`.

| Piece | Tuning windy | Tuning windy − calm | Holdout windy | Holdout windy − calm | Passes |
|---|---|---|---|---|---|
| QB passing yards | 68-52, +6.5% ± 8.8% | +14.4% ± 9.9% | 47-32, +12.7% ± 10.8% | +21.4% ± 12.2% | 4 of 4 |
| WR/TE receiving yards | 280-232, +3.2% ± 3.9% | +9.0% ± 4.4% | 199-133, +13.6% ± 6.7% | +15.8% ± 7.2% | 4 of 4 |

The books price the under at 50% in wind and calm alike; windy QB finals ran 10-21 yards under the line.
Cautions: small samples (79 QB holdout bets, 1.17 SE); at the pricing snapshot with the 1-day-ahead
forecast receiving yards were −1.1% and only 15-19 mph held up; receiving showed no edge on recorded wind.
Ryan chose (Dec 2) a tracked tag on the NFL Props section, not a bet: PROPS.md "The wind-under tag"
(`nflmodel/windtag.py`), read once after the 2027 season.

### Wind direction and gusts (tested Oct 29, 2026: nothing kept)

The model sees only the wind's speed. A 15 mph wind blowing goal line to goal
line should hurt passing and kicking far more than the same wind across the
field, and a gusty 12 mph may play like 20. Tested on the first archive fetch
(1,115 of the 2,450 outdoor games since 2014; the archive refused the rest on
the first run, and a later run fills them in). **Nothing earns a place.**

| Added to the total model | Tuning | Holdout | Kept |
|---|---|---|---|
| Gusts (mph) | −0.000 | +0.003 | no |
| Along-field wind (mph) | −0.004 | +0.010 | no |
| Crosswind (mph) | +0.004 | +0.000 | no |
| Along-field and crosswind together | −0.001 | +0.009 | no |
| Archive speed in place of the recorded wind | +0.019 | +0.037 | no |

The wind under by along-field band (10-19 mph) went 51-42 and by crosswind band
47-31: both directions carry it, so direction adds nothing the speed does not
say, at least with bearings that are mostly approximate. Gusts are worse than
useless as a band (15-19 mph gusts: 45% unders).

The finding that matters is the sanity check. The games file's recorded wind
and the archive's hour-of-kickoff wind at the stadium agree only loosely
(correlation 0.72, average gap 2.5 mph), and the wind under is weaker on the
archive's number: 10-19 mph unders 122-107 (53.3%, +2.6% ± 6.5%) against
402-287 (58.3%) on the recorded wind, on the games that have both. The recorded
wind is what the stadium reported during the game; a bettor only has a
forecast. So part of the published wind-under edge may be hindsight, and the
honest grade is the one on the logged forecasts
(`experiments/wind_forecast_grade.py`), which needs a season of logs. Until
then treat the wind tag as a lead, and size it small.

The set-up:

- Both boards' forecast calls now also fetch the gusts and the direction the
  wind blows from (same Open-Meteo call) and log them next to the speed
  (`data/wind_log.csv`, `data/cfb/wind_log.csv`: `gust_mph`, `dir_deg`). The
  NFL log also has `along_mph` and `cross_mph`, the wind split along and across
  the field from `nflmodel/stadiums.py`, which holds each stadium's field
  bearing with a `measured` or `approx` tag (most are approx: refine them from
  a satellite view). The game header shows the gusts. The model is unchanged.
- `experiments/fetch_wind_history.py` (the **Wind history** Action, run by
  hand) fetches the archive wind at kickoff for every outdoor game since 2014
  into `data/cache/wind_history.csv`.
- `experiments/wind_direction_test.py` then (a) checks the games file's
  recorded wind against the archive, (b) adds gusts, the along-field part and
  the crosswind part to the total model one at a time, walk-forward, with the
  rule above (tuning 2014-2018, holdout 2019 on; kept only if better on tuning
  and not worse on the holdout), and (c) repeats the wind-under table by
  along-field and crosswind bands. If the along-field bands carry the effect
  and the crosswind bands don't, direction matters.
- `experiments/wind_forecast_grade.py` grades the wind under on the forecasts
  the board actually logged (last forecast before kickoff) against the recorded
  wind and the closing total. Eleven games so far; it prints what it has.

To run it: start **Wind history** in Actions (about 2,000 archive calls, a few
minutes, resumable), pull, then `python experiments/wind_direction_test.py`
(`--no-model` for parts a and c only, `--fixture` to check the script with
made-up numbers). Results go here when there are any.

## Quarterback changes

Prompted by Carolina at Philadelphia in week 6: with Jalen Hurts out, the raw
model still had Philadelphia by 0.7 while the market moved about 5 points
toward Carolina. The model valued the switch to Tanner McKee at only 2.3
points, because Hurts's rating leaned on five weak 2026 games and an unknown
backup was rated close to an average starter.

Games where either team started a different quarterback from its previous game
(388 in 2011-2018, 475 since 2019) were scored separately. Run
`python experiments/qb_test.py`.

| Setting | Tuning, QB-change games | Holdout, QB-change games | Holdout, all games |
|---|---|---|---|
| Before (20-week QB half-life, backup at −0.07) | 10.409 | 10.360 | 10.013 |
| QB half-life 80 weeks | 10.377 | 10.280 | 9.994 |
| + unknown backup at −0.13 | **10.362** | **10.251** | **9.987** |
| Closing line | 10.345 | 10.038 | 9.803 |

Both changes are kept. Also tested and rejected: removing the starter's share
of the market-implied rating when he is out (`d_qbm`; no gain on the tuning
seasons) and a heavier quarterback prior (400 dropbacks; slightly worse).

Carolina at Philadelphia under the new settings: raw model Carolina by 0.5
instead of Philadelphia by 0.7. Carolina won 25-14. Quarterback changes are
still where the model trails the market most (10.25 against 10.04): it cannot
know a backup's talent before he plays.

The game card's model column is now labelled "Raw model", so it no longer reads
as the board's pick when the market-adjusted win chance says the opposite.

## Injuries beyond the quarterback

Prompted by Philadelphia's offensive line in week 6. For each team and game,
`nflmodel/injuries.py` finds the core players in six position groups by snap
share in earlier games, then marks who is unavailable: Out or Doubtful on the
injury report, or not active on that week's roster (injured reserve, game-day
inactive, released). Players on injured reserve drop off the weekly injury
report, so the roster is what catches them; Lane Johnson (inactive weeks 4 to
6) and Cam Jurgens (off the roster after week 4) never appeared on a report.
Data: nflverse injury reports, snap counts and weekly rosters, 2013 on.

Two measures per group: the share of the core missing now, and the change from
what the team's last four games already reflect (its ratings have seen those).
Tuning seasons here are 2013-2018. Run `python experiments/injury_test.py`.

| Added to the margin model | Tuning change | Holdout change | Kept |
|---|---|---|---|
| **Offensive line, change** | **−0.015** | **−0.006** | **yes** |
| Offensive line, missing now | +0.003 | −0.015 | no |
| Pass catchers, missing now | +0.003 | −0.020 | no |
| Pass catchers, change | +0.005 | −0.017 | no |
| Running back | −0.007 / +0.003 | +0.014 / +0.007 | no |
| Defensive line | −0.002 / +0.000 | +0.016 / +0.007 | no |
| Linebackers | −0.003 / −0.007 | −0.003 / −0.004 | no (tiny) |
| Defensive backs | +0.015 / +0.018 | −0.009 / −0.009 | no |
| All six groups, missing now | +0.037 | −0.027 | no |
| All six groups, change | +0.020 | −0.011 | no |

Only the offensive line helps in both periods. The model values the whole line
turning over at about 2.5 points, roughly half a point per additional missing
starter. Several groups (pass catchers, defensive backs, all groups together)
help since 2019 but hurt before, so by the rule they are out. One possible
reason is data: rosters only mark game-day inactives from 2020 on. Re-test
them once a few more seasons are in.

The opening-line test runs without injury information, since most of it
arrives after openers are posted.

Carolina at Philadelphia with all of the above: raw model Carolina by 0.5,
market-adjusted Carolina by 2.6 (line Carolina −3, final Carolina by 11). The
line effect on this game was small (−0.1) because Carolina was also missing
linemen (16% of its core against Philadelphia's 19%).

### Pass rush, by production

The position-based defensive-line group missed many edge rushers, who are often
listed as linebackers (in 2025, half of the top ten defenders by QB hits were).
So pass rush was rebuilt from production: every defender weighted by QB hits
plus sacks from play-by-play, matched to rosters and injury reports by player
id, with half of last season's production counted for early weeks and new
signings. Run `python experiments/pass_rush_test.py`.

| Added to the current model | Tuning | Holdout | Kept |
|---|---|---|---|
| Pass rush missing now | +0.018 | −0.005 | no |
| Pass rush, change vs recent games | +0.013 | −0.009 | no |
| Pass rush in the total model | +0.007 / +0.021 | +0.011 / +0.006 | no |

The sign is right (losing a team's whole pass rush is worth about 4-5 points),
but the effect does not hold up: season by season it helped in 3 of 7 seasons
before 2020 and 3 of 7 since.

### Is it the data?

Rosters only mark game-day inactives from 2020 on, so earlier seasons see fewer
absences. Change in mean miss per season when each group is added:

| Group | 2013-2019 | 2020-2026 |
|---|---|---|
| Pass rush | +0.014 (better in 3 of 7) | −0.010 (3 of 7) |
| Pass catchers | +0.005 (2 of 7) | −0.013 (**7 of 7**) |
| Defensive backs | +0.017 (2 of 7) | −0.007 (5 of 7) |
| All groups | +0.039 (2 of 7) | −0.017 (6 of 7) |

Pass catchers have helped in every season since the better data starts. That
is a lead, not a decision: the split was chosen after seeing the results. The
honest test is to add pass catchers at the end of the 2026 season only if 2026
also improves, and to judge it on 2027.
(From October 29, 2026 it runs as a second shadow spread version; see "Edge
tests, late October 2026".)

## Defensive players, re-tested and rated (late October 2026)

Three questions: do the defensive features rejected above help now that the model also
has skill starters out, falling snap shares, wind and pace? Do they help if each missing
defender counts by how good he is instead of one each? And do new defender ratings (PFR
pressures, coverage and tackling, FTN blitz charting) help the spreads, totals or player
projections? Same rule as above: each candidate is added alone, walk-forward, and kept only
if it lowers the average miss on the tuning seasons and holds up on the holdout. Who is
missing uses only what is known by Friday (Out or Doubtful on the report, or off the
active roster the week before), as `nflmodel/game_roles.py`. Scripts:
`experiments/def_retest.py`, `def_ratings.py`, `def_test.py`, `def_se.py`,
`def_players_test.py`, `def_players_se.py`, `def_players_combined.py`,
`cfb_def_test.py`; every row, with each season, is in `experiments/out/def_*.csv`.

**Windows.** Head counts and play-by-play pass rush go back to 2013: tuning 2013-2018,
holdout 2019 on, as in October. PFR's defensive stats start in 2018. A rating needs
earlier games, and a walk-forward fit only learns a new input from the season after it
first appears, so 2020 is the first season the model can use them: **tuning 2020-2022
(838 games), holdout 2023 on (962)**. Three seasons is short, so read these with
caution. FTN charting starts in 2022, which leaves no tuning window at all; its rows are
reported for 2024 on and can't earn a place.

### The October rejects, re-tested

Change in the margin's (or total's) average miss when added; negative is better. "Seasons
better" counts seasons whose miss fell. The 2013-2019 against 2020-on split was chosen after
seeing the October results (rosters mark game-day inactives only from 2020), so it is
reported, not used to keep anything.

| Candidate | October tuning | October holdout | Now tuning | Now holdout | 2013-19 (seasons better) | 2020 on (seasons better) | Kept |
|---|---|---|---|---|---|---|---|
| Defensive line, missing now | −0.002 | +0.016 | +0.005 | +0.014 | +0.007 (3 of 7) | +0.014 (3 of 7) | no |
| Defensive line, change | +0.000 | +0.007 | +0.009 | +0.007 | +0.011 (2 of 7) | +0.005 (2 of 7) | no |
| Linebackers, missing now | −0.003 | −0.003 | +0.005 | −0.002 | +0.002 (4 of 7) | −0.001 (5 of 7) | no |
| Linebackers, change | −0.007 | −0.004 | +0.000 | −0.004 | −0.003 (3 of 7) | −0.002 (5 of 7) | no |
| Defensive backs, missing now | +0.015 | −0.009 | +0.017 | −0.008 | +0.014 (3 of 7) | −0.008 (5 of 7) | no |
| Defensive backs, change | +0.018 | −0.009 | +0.019 | −0.007 | +0.016 (3 of 7) | −0.008 (6 of 7) | no |
| Pass rush, missing now | +0.018 | −0.005 | +0.017 | −0.000 | +0.015 (1 of 7) | −0.000 (4 of 7) | no |
| Pass rush, change | +0.013 | −0.009 | +0.011 | −0.005 | +0.012 (4 of 7) | −0.008 (2 of 7) | no |
| Pass rush in the total, missing now | +0.007 | +0.011 | +0.007 | +0.011 | +0.006 (4 of 7) | +0.012 (4 of 7) | no |
| Pass rush in the total, change | +0.021 | +0.006 | +0.021 | +0.006 | +0.018 (2 of 7) | +0.007 (3 of 7) | no |
| All six groups, missing now | +0.037 | −0.027 | +0.089 | −0.000 | +0.080 (1 of 7) | −0.005 (4 of 7) | no |
| All six groups, change | +0.020 | −0.011 | +0.045 | +0.017 | +0.052 (2 of 7) | +0.005 (4 of 7) | no |

Same answer as October, a little worse: the new skill-player signals already carry part of
what the counts said. Against openers none helps on both periods.

### Weighted by rating

`experiments/def_ratings.py` rates every defender from earlier games only: decayed (half-life
10 games, last season x 0.6) and shrunk toward his position group (interior line, edge,
linebacker, corner, safety). Pass rush is QB hits plus sacks (play-by-play, 2012 on) or PFR
pressures (2018 on), per estimated pass-rush snap; coverage is yards allowed per estimated
coverage snap or per target; tackling is missed tackles per attempt. No free source counts
how many snaps a defender rushed or covered, so both use his defensive snaps times the share
of the opponent's plays that were dropbacks. A missing defender is worth his expected snap
share times (his rating minus his replacement's). Two replacements were tried: the group's
backup level, and the next available player at his depth-chart slot. The backup level did
better almost everywhere; its rows are below, the depth-chart rows are in the CSV.

| Candidate (vs backup level) | Window | Tuning | Holdout | Seasons better since 2020 | Passes the rule |
|---|---|---|---|---|---|
| Pass rush (play-by-play), all defenders, missing now | long | −0.001 | −0.004 | 5 of 7 | yes |
| Pass rush (play-by-play), all defenders, change | long | −0.001 | −0.004 | 5 of 7 | yes |
| Pass rush (play-by-play), defensive line, change | long | −0.000 | −0.001 | 4 of 7 | yes |
| Pass rush (play-by-play), linebackers, missing now | long | −0.000 | −0.003 | 4 of 7 | yes |
| Pass rush (play-by-play) in the total, missing now | long | −0.002 | −0.000 | 3 of 7 | yes |
| Coverage, defensive backs, missing now | PFR | −0.003 | −0.010 | 6 of 7 | yes |
| Coverage, defensive backs, change | PFR | −0.009 | +0.001 | 5 of 7 | no |
| Coverage, linebackers, missing now | PFR | +0.125 | −0.039 | 4 of 7 | no |
| Pressures (PFR), defensive line, missing now | PFR | +0.018 | −0.003 | 3 of 7 | no |
| All defenders, pressures + coverage, change | PFR | −0.012 | −0.016 | 6 of 7 | yes |
| All defenders, pressures + coverage, missing now | PFR | +0.019 | −0.034 | 3 of 7 | no |

### New ratings and team-level stats

| Candidate (vs backup level) | Model | Tuning | Holdout | Seasons better since 2020 | Passes the rule |
|---|---|---|---|---|---|
| Pressure rate lost, change | margin | −0.005 | −0.013 | 6 of 7 | yes |
| Pressure rate lost, missing now | margin | +0.007 | −0.018 | 5 of 7 | no |
| Coverage yards per snap lost, change | margin | −0.008 | −0.009 | 5 of 7 | yes |
| Coverage yards per snap lost, missing now | margin | +0.001 | −0.026 | 4 of 7 | no |
| Coverage yards per target lost, change | margin | +0.015 | −0.028 | 5 of 7 | no |
| Missed-tackle rate lost, change | margin | +0.021 | +0.000 | 4 of 7 | no |
| Missed-tackle rate lost, change (vs depth chart) | total | −0.013 | −0.004 | 4 of 7 | yes |
| Any of the four ratings, missing now or change | total | +0.004 to +0.11 | | | no |
| Team pressure rate | margin / total | +0.001 / +0.001 | −0.006 / +0.000 | | no |
| Team blitz rate | margin / total | +0.067 / −0.012 | −0.013 / +0.005 | | no |
| Team yards per target allowed | margin / total | +0.008 / +0.016 | −0.005 / −0.002 | | no |
| Team missed-tackle rate | margin / total | +0.010 / −0.043 | +0.002 / +0.002 | | no |
| FTN blitzers per dropback (2024 on only) | margin / total | | +0.007 / −0.028 | | can't qualify |
| FTN pass rushers per dropback (2024 on only) | margin / total | | −0.004 / +0.003 | | can't qualify |

**Is any of it real?** For each candidate that passed, `def_se.py` pairs the two models game
by game. Every change is within about one standard error: the largest, "pressures + coverage,
change", is −0.012 ± 0.013 on the tuning seasons and −0.016 ± 0.018 on the holdout; "pressure
rate lost, change" is −0.005 ± 0.010 and −0.013 ± 0.008. About 80 candidates were tried, so
a few were bound to pass by chance. The signs are right (losing a team's best pass rusher
and a starting corner is worth about a point at the 95th percentile), but none of these
beats noise, and none helps against openers on both periods. **The spread and total models
are unchanged.**

### Player projections

The projections already scale each player by what the opponent allows per target, carry and
attempt, and receiving uses the opponent's missing defensive backs and pass rush by head count.
Each candidate below adds one term to the last calibration step of the stats it should touch
(`def_players_test.py`; tuning 2020-2022, holdout 2023 on; players who played; standard errors
clustered by game, `def_players_se.py`).

| Candidate | Stat | Tuning | Holdout | Passes the rule |
|---|---|---|---|---|
| Opponent's team missed-tackle rate | receiving yards | −0.013 ± 0.003 | −0.022 ± 0.002 | yes (see below) |
| Opponent's team yards per target allowed | receiving yards | −0.013 ± 0.007 | −0.014 ± 0.005 | yes (see below) |
| Opponent's team pressure rate | interceptions | −0.003 ± 0.002 | −0.002 ± 0.001 | yes |
| Opponent's tackling lost to injury | receiving yards | −0.004 ± 0.001 | −0.002 ± 0.002 | yes, tiny |
| Opponent's pass rush lost (play-by-play) | passing, receiving | worse or ±0.002 | | no |
| Opponent's pressure lost (PFR) | passing yards | +0.20 | −0.02 | no |
| Opponent's coverage lost (PFR, DBs) | passing, receiving | ±0.01 | worse | no |
| Opponent's team pressure rate | passing yards | −0.09 | +0.21 | no |
| Opponent's team missed-tackle rate | rushing yards | +0.001 | −0.002 | no |

Together (`def_players_combined.py`: missed-tackle rate and yards per target in receiving
yards, pressure rate in interceptions), receiving yards improved by 0.025 ± 0.007 on the tuning
seasons and 0.025 ± 0.006 on the holdout. **That result does not hold up.** Each team's rate
was measured against an average over all seasons, 2026 included, so the reference used later
games. Measured against something a projection could know at the time, the receiving gain on
the holdout is mostly gone:

| Reference for "above or below average" | Receiving yards, tuning / holdout | Interceptions, tuning / holdout |
|---|---|---|
| Average of all seasons (uses later games; the first test) | −0.025 / −0.026 | −0.003 / −0.002 |
| This week's league average | −0.010 ± 0.007 / −0.007 ± 0.005 | −0.002 ± 0.002 / −0.003 ± 0.001 |
| League average of earlier seasons | −0.054 ± 0.008 / −0.005 ± 0.006 | −0.002 ± 0.002 / −0.002 ± 0.001 |

Every version passes the rule on both periods, but on the holdout the receiving change is
within about one standard error and the interceptions change about two, against average
misses of 15 yards and 0.7 interceptions. The receiving result also swings fivefold with the
choice of reference, which a real effect shouldn't. A board-ready version (PFR's weekly
defensive file, the earlier-seasons reference) was built on the branch
`feature/defense-in-player-projections` (commit 901b3c7, checked with
`experiments/def_players_production.py`); it moved this season's receiving projections by a
median 0.6 yards (5 at most). **Not applied.** The branch was removed in the Nov 3, 2026
branch cleanup; rebuild from this description if it's ever wanted.

### College

College football has no snap counts, no coverage charting and no history of injury
designations. `experiments/cfb_def_test.py` weights each defender by his share of his team's
box-score production (sacks plus hurries, passes defended plus interceptions, tackles) and
marks him missing if he recorded no stat in the team's previous game, the only version that
can be tested. Tuning 2017-2019, holdout 2021 on:

| Candidate | Margin tuning / holdout | Total tuning / holdout |
|---|---|---|
| Pass rush, missed last game | +0.005 / −0.001 | −0.010 / +0.019 |
| Pass rush, change | −0.004 / +0.003 | −0.013 / +0.018 |
| Coverage, missed last game | −0.011 / −0.001 | +0.003 / −0.002 |
| Coverage, change | −0.002 / −0.001 | +0.018 / +0.002 |
| Tackling, missed last game | +0.001 / −0.001 | −0.007 / +0.013 |
| Tackling, change | −0.003 / +0.003 | −0.007 / +0.015 |
| Ceiling: coverage defenders absent from this game (known only after it) | −0.021 / −0.010 | +0.001 / +0.004 |

Coverage, missed last game, passes the rule on the margin, by about a hundredth of a point
against an average miss of 12.4. Even knowing exactly which defenders sat out (the ceiling
row, which can't be known in advance) is worth only 0.01 to 0.02. **The college board is
unchanged**: injured defenders stay listed with no change to the numbers.

### Shadow test (from October 29, 2026)

None of the defensive inputs beat noise on past seasons, so the most promising ones are run
alongside the board instead of on it (`nflmodel/shadow.py`). On every refresh, the Update board
Action refits the game model and two player projections with them and logs the results to
`data/shadow/`. A game's rows are frozen at kickoff, and nothing reaches the page, the bets or
the props. The inputs and the rule were set on October 29, 2026, before any of these games
were played:

| Shadow version | Inputs added | Past seasons, tuning / holdout (board's version of the inputs) |
|---|---|---|
| Spread | pressures and coverage yards lost to absences beyond the last four games (vs backup level) | −0.004 / −0.015 (2020-2022 / 2023 on) |
| Total | missed-tackle rate lost, beyond the last four games (vs depth-chart replacement) | −0.020 / +0.006 |
| Receiving yards | the opponent's missed-tackle rate and yards per target allowed | −0.054 ± 0.008 / −0.005 ± 0.006 |
| Interceptions | the opponent's pressure rate | −0.002 ± 0.002 / −0.002 ± 0.001 |

The past-season numbers differ a little from the tables above because the board's version
builds each season from it and the two before, as it will live. **Rule:** a shadow version
replaces the board's only if its average miss is lower on the rest of 2026 (week 9 on) and,
separately, on 2027. Score it with `python experiments/shadow_score.py`. Until then, don't
change the inputs. **Bar raised Dec 23, 2026 (Ryan, review item N8), before either window is
judged:** the miss must be lower by at least 1 paired standard error in each window, to match
the keep rule since Nov 11 and Dec 3, 2026. Lower but under 1 standard error in either window is a
trade-off: it comes to Ryan and does not go live. The inputs and windows are unchanged.
A second spread version, pass catchers out, was added to the shadow on the same date and
under the same rule, logged in its own file (see "Edge tests, late October 2026", item 5).

## Player roles in the game model, October 2026

The player work added snap shares, depth charts and team play-calling
(`nflmodel/roles.py`). Tested in the margin and total models
(`experiments/game_roles_test.py`, 2014 on):

| Candidate | Model | Tuning | Holdout | Kept |
|---|---|---|---|---|
| Depth-chart starters (QB, RB, WR, TE) out, home minus away | margin | better | better | **yes, with the next** |
| Regular players' snap share falling, last two games vs average | margin | better | better | **yes** |
| Usage missing (target and carry shares of players out) | margin | no gain | | no |
| Neutral-situation pass rate | margin / total | no gain | | no |
| Any of these, summed | total | no gain | | no |

Together the two kept signals cut the margin's average miss by 0.013 points on the
tuning seasons and 0.019 since 2019. "Out" uses only what is known by Friday
(`nflmodel/game_roles.py`): last week's roster status plus players listed Out or
Doubtful, never the game-day inactive list. Against openers
(`experiments/game_roles_open_test.py`; side picked by the model against the opening
spread):

| | Average miss, tuning / since 2019 | Win rate at the opener, tuning / since 2019 |
|---|---|---|
| Before | 10.058 / 9.989 | 53.5% / 52.7% (1,204 / 1,825 games) |
| With both signals | 10.026 / 9.976 | 54.8% / 53.4% |

Better on both periods, but small: the gain since 2019 (+0.6 points) is inside
the noise for 1,825 games (about ±1.2). Kept because it helps on both and the
inputs are known in time. Totals unchanged.

## Edge tests, late October 2026

Six questions about where the board's edge is and how much of it to stake, each tested by
the rule above: a candidate is added alone, walk-forward, and kept only if it lowers the raw
model's average miss on the tuning seasons and holds on the holdout. Scripts:
`experiments/line_move_test.py`, `experiments/qb_draft_prior_test.py`,
`experiments/shadow_score.py`; the haircut and the cap are in `nflmodel/backtest.py`,
`nflmodel/bets.py` and `nflmodel/slate.py`. Base numbers here come from the production
engine with the injury groups (margin miss 10.237 tuning, 9.985 holdout, through week 8 of
2026); they differ a little from the October table, which used the wider test engine.

| Item | Result | Kept |
|---|---|---|
| 1. Line movement as a feature | tuning +0.012, holdout −0.014 | no |
| 1. Line movement as a filter on spread bets | no bucket holds on both periods | no |
| 2. Edge haircut (share of claimed EV that was real) | NFL 0.00 (slope −0.38 ± 0.28, 2018-2025); college 0.52 (± 0.39) | applied to stakes (`EDGE_HAIRCUT`) |
| 3. Per-game stake cap | 5% of bankroll per game, all sides together | yes (`MAX_GAME_STAKE`) |
| 4. Props book-disagreement tags | market-only chips, no model opinion | yes (tags only, flags stay off) |
| 5. Pass catchers in shadow | second shadow spread version, from Oct 29, 2026 | shadow only |
| 6. Backup quarterback prior by draft round | tuning −0.007, holdout +0.017 (QB-change games) | no |

### 1. Line movement

`move` is the closing spread less the nfelo opening spread (positive: the market moved toward
the home team), 0 for the 16% of games without an opener. Added to the margin model alone:

| Candidate | Tuning | Holdout | Seasons better since 2014 |
|---|---|---|---|
| move | +0.012 | −0.014 | 8 of 13 |
| move + its size | +0.008 | −0.008 | 7 of 13 |

Worse on the tuning seasons, so out by the rule. It would also break the board's rule that
this week's line is never a feature (README): the closing line is not known when the board
prices a game, and the opener is what the model is supposed to be judged against.

The same opener lets the backtest's market-adjusted spread bets (EV above 0, closing prices)
be split by whether the line moved toward the bet's side between the opener and the close:

| Line moved | All (1,871 bets) | Tuning 2014-2018 | Holdout 2019 on |
|---|---|---|---|
| toward the model's side | 279-267-8, 51.1%, −0.2% ± 4.1% | 142-141-5, 50.2%, −1.7% ± 5.7% | 137-126-3, 52.1%, +1.5% ± 6.0% |
| did not move | 219-167-8, 56.7%, +10.1% ± 4.8% | 90-60-4, 60.0%, +17.0% ± 7.7% | 129-107-4, 54.7%, +5.7% ± 6.2% |
| away from it | 475-422-26, 53.0%, +2.9% ± 3.2% | 264-200-14, 56.9%, +10.9% ± 4.4% | 211-222-12, 48.7%, −5.7% ± 4.5% |

The pattern flips between the periods ("away" was the best bucket on the tuning seasons and
the worst since), and every bucket is within about one standard error of the others on the
holdout, so there is no filter here. The unmoved bucket is the only one positive in both,
and it is the smallest.

### 2. Edge haircut

Claimed EV has run ahead of realized returns on every part of the board (props: +14.9%
claimed, +0.5% realized, PROPS.md). `backtest.edge_haircut` measures the share that was real:
on the graded market-adjusted bets with EV above 0 from earlier seasons, realized profit is
regressed on claimed EV through the origin; the slope is the share, clipped to [0, 1]. Over
the last eight seasons it is the factor the board stakes from.

| Board, 2018-2025 | Bets | Claimed EV | Realized | Slope ± 1 s.e. | Factor |
|---|---|---|---|---|---|
| NFL, all markets | 2,364 | +5.5% | −2.5% | −0.38 ± 0.28 | **0.00** |
| NFL, spreads only | 1,217 | +4.9% | −0.3% | +0.23 ± 0.41 | (0.23) |
| NFL, moneylines only | 1,145 | +6.1% | −4.8% | −0.71 ± 0.39 | (0.00) |
| College, spreads (the only market with prices) | 2,432 | +3.6% | +1.7% | +0.52 ± 0.39 | **0.52** |

NFL by season (slope): 2014 1.36, 2015 1.41, 2016 0.87, 2017 −0.41, 2018 1.38, 2019 −0.70,
2020 −0.88, 2021 0.48, 2022 −0.96, 2023 −2.66, 2024 −0.01, 2025 −2.87. The seasons the
settings were chosen on returned what they claimed and more; since 2019 the claimed edge has
not shown up at the close (the same thing the README's 51.9% says), and the moneylines,
which carry the biggest claimed edges, have been the worst. College by season: 2.27, −0.10,
0.75, −0.72, 0.86, 0.59, 0.71, 1.64 (2018-2025).

**What it does (`config.EDGE_HAIRCUT = True`, both boards):** the stake of every side, at the
anchor line and at each book, is the quarter-Kelly stake for the model probability shrunk
toward the market's no-vig number by the factor (`bets.stake_prob`): with factor h, the
stake is sized from market + h × (model − market). EV, probabilities, edge and fair price on
the page are still the model's; only the stake changes. The factor is in `meta.haircut`
(with the by-season and by-market tables) and `meta.haircut_factor`, and the pricing note
under the Every price table says what it is. **On the NFL board the factor is 0.0 as of this
test, so no NFL stake is sized until the claimed edge shows up in results**; the college board
stakes at about half. The switch is there to turn off (`EDGE_HAIRCUT = False`) if that is not
wanted; the number is honest either way. The Update board Actions refit it on their backtest
runs (Tuesday NFL, Monday college) and carry it from the previous `data.json` otherwise. The
factor's standard error is large (0.3-0.4 on 2,400 bets), so it will move season to season.

**NFL cap at 0 (Dec 9, 2026, Ryan's call; `nflmodel/config.HAIRCUT_CAP = 0.0`).** By December the
refits measured 0.10 ± 0.27 (2,346 bets, 2018-2025; moneylines −0.06 ± 0.39, spreads +0.29 ± 0.39),
so the board had quietly gone back to sizing stakes, the Kalshi ceiling and the Parlays page's game
legs from 10% of the model's claimed edge. That share is not distinguishable from zero, so it is
capped at 0, as the college board's has been since Nov 1. On the board of Dec 9 that touched three
small book-level stakes (0.1% to 0.7% of bankroll) and moved the chance behind the Kalshi ceilings by
a few tenths of a point. Not a model change: the measured factor is still computed and shown, and
`HAIRCUT_CAP = None` lets it through again.

### 3. Per-game stake cap

`config.MAX_GAME_STAKE = 0.05` (both boards): when the stakes the page shows for one game,
all sides together (the best book's stake where its EV beats the anchor's, else the anchor's),
add up to more than 5% of bankroll, every stake in the game is scaled down by the same factor
(`sheet.cap_games`, run after the bucket stakes and the stake filters since fix H8b, Dec 14, 2026,
so bucket stakes count; both boards). This is what the props already
do per game (`propmarket.flag`, 3%). Each game carries `game_stake` (the sum before the cap)
and `stake_scale`. The per-bet cap (3%) still applies first. Tested in `tests/test_model.py`;
on the week 8-9 slates no game reached it (the largest, Baltimore at Buffalo, added up to
4.8% before the haircut), so it is a guard for the weeks the model likes several sides of one
game.

### 4. Props: book-disagreement tags

Flags stay off (`FLAGS_ON = False`). Two tags that need no model opinion, from
`propmarket.market_tags`, shown as small chips in the Props section and kept in the log:

- **book gap**: DraftKings and FanDuel post the same player's main line a full step apart
  (5 yards on yards props, half a point on counts). The better number at each book is the
  side to take: the over at the lower line, the under at the higher. When both of those are
  −110 or better it is a **middle** (both can win on a result between the lines). The log's
  `book_gap` names the two lines, `take` the side on that row, `middle` whether both prices
  qualify.
- **ladder gap**: an alternate-ladder rung whose no-vig chance at a book is more than 5
  points off what the same book's main line implies through the model's distribution (the
  main line's no-vig chance plus the model's difference between the two lines, the carry
  `proplog.grade` already uses for closing line value). `ladder_gap` is the rung's chance
  minus the implied one (negative: the over is cheaper than the main line says), `tag_book`
  the book, `take` the side.

The prop log is append-only and its header is fixed, so the tags live in a sibling file,
`data/props/prop_log_tags.csv`, keyed by `row_id` like `prop_log_new.csv`; only rows priced
from now on carry them. `proplog._append` now writes an existing file's own columns, so a
column added to `LOG_COLS` can never put new rows out of step with an old header. The Props
files (`docs/props/`) carry the tags (`bg`, `mid`, `lg`, `tb`, `take`) and each week's summary
counts them (`book_gaps`, `middles`, `ladder_gaps`). Whether the tagged sides win is a question
for the log: nothing is flagged or staked on them. Tested with a fixture in `tests/test_props.py`.

### 5. Pass catchers in shadow (from October 29, 2026)

"Pass catchers, missing now" (`d_miss_pc`, `nflmodel/injuries.py`: the snap-weighted share of a
team's core WR/TE unavailable) helped the margin in all 7 seasons since 2020 but hurt before,
and the rule says that split was chosen after the fact. So it joins the shadow test instead of
the board: `shadow.MARGIN_PC` is the board's margin features plus `d_miss_pc`, refitted on
every refresh and logged to `data/shadow/passcatchers_games.csv` (raw model margin, current
and shadow, per game) under the same freeze-at-kickoff rule as the defensive log. The first
shadow version's inputs (`shadow.MARGIN`, `TOTAL`, `PLAYER`) are unchanged. **Rule, set
October 29, 2026 before any of these games were played:** the pass-catchers version replaces
the board's spread model only if its average miss is lower on the rest of 2026 (week 9 on)
and, separately, on 2027. Score it with `python experiments/shadow_score.py`, which now
prints the pass-catchers rows next to the defensive ones.

### 6. Backup quarterback prior by draft capital

`config.QB_REPLACEMENT` gives every unknown quarterback the same prior, −0.13 EPA per dropback
against the league. nflverse's draft file lets the prior depend on where he was drafted:
round 1, rounds 2-3, later or undrafted. Among the 127 quarterbacks whose first 300 dropbacks
are in the data (careers from 2007), round 1 picks averaged −0.068 in those dropbacks,
rounds 2-3 −0.092, later or undrafted −0.091. Two versions, each scored as the quarterback
test above on games where either team changed starters (`experiments/qb_draft_prior_test.py`;
the rating engine takes a per-quarterback prior through `qb_priors`):

| Prior | Tuning, QB-change games | Holdout, QB-change games | Holdout, all games |
|---|---|---|---|
| Flat −0.13 (current) | 10.362 | 10.341 | 9.991 |
| Fitted by bucket, walk-forward (first-300 averages, shrunk) | 10.355 | 10.358 | 9.993 |
| Fixed: round 1 +0.04, late −0.04 | 10.370 | 10.353 | 9.987 |
| Fixed: round 1 +0.06, late −0.06 | 10.382 | 10.364 | 9.988 |
| Fixed: round 1 +0.08, late −0.04 | 10.387 | 10.371 | 9.990 |
| Fixed: round 1 +0.04, late −0.08 | 10.381 | 10.358 | 9.987 |
| Fixed: round 1 +0.10, late −0.10 | 10.417 | 10.390 | 9.993 |
| Closing line | 10.345 | 10.112 | 9.803 |

The fitted version helps the tuning seasons by 0.007 and hurts the holdout by 0.017; every
fixed offset is worse on the tuning seasons. Not kept. The buckets differ less than they
seem to (a first-round backup is about 0.02 EPA better than a late one over his first 300
dropbacks, worth under half a point), and the 200-dropback prior already gives way to a
backup's own games quickly. `QB_REPLACEMENT` stays at −0.13.

## Derivative markets (October 30, 2026)

Team totals and first-half spreads, totals and moneylines, priced off the boards' full-game
curves (`nflmodel/derivs.py`; the market snapshots in `nflmodel/market.py`; test script
`experiments/derivs_test.py`). Books derive these from the main line with crude rules and
limits are low, so they are mispriced more often than full-game lines; the question was
whether the boards' curves describe them well enough to say when.

**How they are priced.** A team total comes from the margin and total curves combined: home
points are (total + margin) / 2, so the chance of every whole-number team score is the sum of
the joint probabilities of the (margin, total) pairs that give it, the two curves taken as
independent and pairs of different parity dropped. A first-half line uses a half-game curve
fitted exactly as `distributions.py` fits the full game, on half-time scores (nflverse
play-by-play for the NFL, ESPN's quarter linescores in the cfbfastR schedule file for
college; `data/cache/half_scores_<season>.csv` on both boards): the first-half margin is
centred on a fitted share of the full-game spread, the first-half total on a straight line in
the full-game total, with the halves' own key-number multipliers and widths. Where Pinnacle
quotes the derivative, the curve is anchored to its no-vig number at its line (as the
full-game curve is to the full-game line) and each book's price is read at that book's own
line, so "beats Pinnacle" means what it means on the main markets; where Pinnacle does not
quote it, the curve sits at the implied centre and nothing is flagged.

**Does the curve match history?** There are no closing derivative lines in the repo's history
(the market log began on Oct 29, 2026), so the test is of the curves: walk-forward, every
played game priced from its closing full-game line alone, scored against actual team points
and half-time scores at the implied derivative lines and at those lines moved 3.5 and 7
points each way. A curve matches history when its hit rates equal its chances:

| Curve, both leagues | Lines scored | Log loss | Brier | Predicted chance → hit rate by bucket |
|---|---|---|---|---|
| NFL team total, joint pmf | 34,030 | **0.6066** | **0.2088** | 19→21, 27→27, 36→33, 50→49, 63→62, 75→74, 81→79 |
| NFL team total, normal approximation | 34,030 | 0.6066 | 0.2089 | 19→21, 27→27, 36→34, 50→49, 63→62, 75→74, 81→80 |
| NFL first-half margin, half curve | 17,015 | **0.6239** | **0.2168** | 28→29, 37→38, 50→51, 61→63, 74→77 |
| NFL first-half margin, plain normal | 17,015 | 0.6242 | 0.2169 | 26→26, 37→36, 50→51, 63→63, 74→77 |
| NFL first-half total, half curve | 17,015 | **0.5982** | **0.2051** | 19→20, 27→26, 49→47, 62→61, 77→77, 81→79 |
| NFL first-half total, plain normal | 17,015 | 0.6002 | 0.2060 | 20→20, 26→24, 36→30, 50→47, 64→60, 74→72 |
| College team total, joint pmf | 69,144 | **0.6359** | 0.2223 | 28→28, 37→35, 50→48, 61→58, 74→71, 84→81 |
| College team total, normal approximation | 69,144 | 0.6361 | 0.2223 | 28→28, 37→35, 50→48, 61→58, 74→71, 84→81 |
| College first-half margin, half curve | 33,800 | **0.6380** | **0.2233** | 29→29, 38→38, 50→50, 60→60, 72→73 |
| College first-half margin, plain normal | 33,800 | 0.6391 | 0.2238 | 28→28, 39→37, 50→50, 61→60, 72→73 |
| College first-half total, half curve | 33,800 | **0.6312** | **0.2201** | 29→27, 37→34, 49→47, 59→58, 72→72 |
| College first-half total, plain normal | 33,800 | 0.6338 | 0.2213 | 27→25, 38→33, 50→47, 62→58, 73→72 |

NFL 2014-2026, college 2017-2026. The joint pmf and the normal approximation are the same
to three decimals on team totals (the pmfs' mean and variance carry nearly everything); the
joint pmf is used because it keeps the scoring structure for free. The half curve beats a
plain normal everywhere, mostly by getting the key numbers right:

| First-half margin | NFL observed | Half curve | Plain normal | College observed | Half curve | Plain normal |
|---|---|---|---|---|---|---|
| 0 (tied at the half) | 7.1% | 6.7% | 3.6% | 6.6% | 6.4% | 2.7% |
| 3 | 12.2% | 11.6% | 6.9% | 10.0% | 8.9% | 5.3% |
| 7 | 11.5% | 11.5% | 5.9% | 11.7% | 11.1% | 4.8% |
| 10 | 8.7% | 8.7% | 4.8% | 6.8% | 6.7% | 4.3% |

The fits (through 2025): NFL first-half margin 0.58 x the spread, first-half total
−0.2 + 0.51 x the total, widths 10.2 and 8.8 points; college 0.59 x the spread, 1.2 + 0.50 x
the total, widths 12.3 and 11.1. A first-half spread is more than half the full spread on
both boards: favourites build their lead early and second halves mean-revert. The limits:
NFL first-half favourites at the high-chance lines cover 2-3 points more often than either
curve says (74→77); college overs on team totals and first-half totals hit 2-3 points less
often than the curve says at the high-chance lines (74→71, 61→58: the loser of a college
blowout scores less than independence implies). Both are within what the anchoring to
Pinnacle's own quote absorbs, since the curve only carries its number between nearby lines.

**What it does on the boards.** Each game's page has a Derivatives table: every book's team
totals and first-half lines, the model's chance and the market's no-vig chance at that book's
line, EV, and a "beats Pinnacle" chip where the price beats Pinnacle's own derivative quote
by 1%. Those sides are **price-tier bets** on the Bet sheet and in the ledger
(`ledger.csv` market `Team total`, `1H Spread`, `1H Total`, `1H Moneyline`; first-half rows
graded on the half-time score, no closing line value yet) and count toward the game's 5% cap.
The curve's own opinion on a derivative is **not** a bet: the backtest above is of the
curve's calibration against results, not of an edge against closing derivative lines, and
there is none to test against until the market log has a season of them. Nothing here
changes the main-market bets.

**Credits.** The Odds API serves these markets one event at a time, (markets returned) x
(regions) a call, so `run_market.py derivatives` spends at most `market.DERIV_BUDGET` a run
(NFL 70: 16 games x 4 markets; college 160: 50 games x 3, the first-half moneyline dropped)
on the 14:05 UTC run on Thursday, Saturday and Sunday (NFL) and Friday (college): about 900
and 700 credits a month, the whole market workflow about 3,000 of the account's 20,000.

**Next.** After a season of derivative snapshots: grade the curve against Pinnacle's closing
derivative lines (the carry between lines is what the price bets rely on), test the model's
disagreement on first-half lines against the opener the way the full-game openers are
tested, and add first-quarter lines if the half curve holds.

## Graded against Pinnacle (NFL 2024-2025, Oct 31, 2026)

Every record above is graded against the nflverse consensus line, and closing line value
against the consensus close. `experiments/pinnacle_grade.py` regrades the board's edges against
Pinnacle's real numbers, from the backfilled lines in `data/market/history/nfl/` (README
"Market lines"): an "open" snapshot each Monday 12:00 UTC (Pinnacle opens Sunday evening, so
this is the line a half day in, not the first number) and a close ten minutes before each
cluster of kickoffs. Two seasons, 570 games. Results in `experiments/out/pinnacle_grade_nfl.json`.

**The consensus close the backtests use is close to Pinnacle's, not the same:** 0.27 points off
on spreads and 0.33 on totals on average, a half point or more on 41% of games.

**Price tier** (a DraftKings or FanDuel price beating Pinnacle's no-vig number by
`sheet.PRICE_MIN`, 1%, with no model; one bet per game and side):

| Taken at | Bets | W-L | Return | EV claimed | Closing line value | Beat the close |
|---|---|---|---|---|---|---|
| Monday open | 84 | 51-33 | +21.9% ± 12.9% | +1.9% | +1.3% ± 1.4% | 63% |
| Close | 69 | 35-34 | −3.1% ± 11.4% | +2.1% | (the close itself) | |

At the open, by market: spreads 22 bets, CLV +1.9% ± 2.8%; totals 28, +3.4% ± 2.3%;
moneylines 34, −0.7% ± 2.2% (their +43% return is luck: they did not beat the close). The
closing line value roughly matches the edge claimed, which is what a real price edge looks
like, but 84 bets in two seasons is far too few to prove it, and there are only about 40 such
prices a season at these two books at those two moments. It stays the Bet sheet's first tier;
the live ledger, which sees every snapshot, will say more than this backfill can.

**Opener gap** (the raw model's side, run without the week's starters or injuries, at
Pinnacle's Monday line and price, against Pinnacle's close; games after a Monday night left out):

| Model off Pinnacle's Monday line by | Bets | W-L-P | Return | Line moved toward the model | CLV (EV) | Same games, consensus opener at −110 |
|---|---|---|---|---|---|---|
| Spread 1+ | 284 | 151-126-7 | +5.7% ± 5.7% | +0.31 pts | −1.2% ± 0.5% | +4.0% ± 5.8% |
| Spread 2+ | 159 | 85-68-6 | +7.5% ± 7.5% | +0.39 pts | −0.4% ± 0.8% | +8.7% ± 7.5% |
| Spread 3+ | 85 | 43-40-2 | +0.9% ± 10.5% | +0.17 pts | −1.5% ± 1.2% | −4.4% ± 10.2% |
| Total 2+ | 144 | 77-66-1 | +4.0% ± 8.0% | +0.65 pts | +0.8% ± 0.7% | (no consensus opening totals) |
| Total 3+ | 85 | 45-39-1 | +3.2% ± 10.4% | +0.64 pts | +0.7% ± 0.9% | |

The direction holds (Pinnacle's line moves toward the model after Monday, more on totals than
on spreads), and the records are positive, but none of it clears two standard errors, and on
spreads the move is too small to beat Pinnacle's price: closing line value is about zero. The
2+ point spread rule's record against Pinnacle (+7.5%) matches its record against the
consensus on the same games (+8.7%), so the old grading did not flatter it; it is simply not
proven on two seasons. Pinnacle's first number (Sunday evening) would show more of the move
than a Monday noon snapshot; the live market log has it from Oct 30, 2026.

What this changes: nothing on the board. It confirms that the NFL market is close to efficient
against the model, that a retail price better than Pinnacle's is the cleanest edge, and that
the opener edge is real in direction but small. Derivatives are not in it: the bulk historical
endpoint has no team totals or first-half lines. College (2024-2025, about 3,400 credits with
spreads and totals) is waiting for the next month's credits.

**2023 added (Nov 13, 2026).** The 2023 lines were backfilled (142 snapshots, 4,260 credits) and the
grade re-run on three seasons with the model as it stands now: `python experiments/pinnacle_grade.py
--league nfl --seasons 2023 2024 2025`. 2023 is a season none of these rules was chosen on.

| | Bets | Return | CLV vs Pinnacle's close | Line moved toward the model | 2023 alone |
|---|---|---|---|---|---|
| Price tier, Monday open | 131 | +13.6% ± 9.7% | +0.6% ± 0.9% | | 47 bets, −1.3%, CLV −0.7% ± 1.0% |
| Price tier, close | 94 | +4.2% ± 10.7% | (the close itself) | | 25 bets, +24.4% |
| Opener gap, spread 2+ (the board's rule) | 236 | +3.3% ± 6.2% | −0.2% ± 0.6% | +0.44 pts | 70 bets, −9.9%, CLV +0.2% |
| Opener gap, total 3+ (the board's rule) | 127 | +4.1% ± 8.5% | **+1.4% ± 0.7%** | +0.75 pts | 42 bets, +5.9%, **CLV +2.9% ± 1.3%** |
| Opener gap, total 2+ | 228 | +7.2% ± 6.3% | +1.2% ± 0.6% | +0.73 pts | 85 bets, +11.3%, CLV +1.6% ± 0.9% |

- **Totals off the opener held up on the unseen season.** In 2023 the model's side at Pinnacle's
  Monday total beat Pinnacle's own close (+2.9% ± 1.3% at 3+ points) and the line moved almost a point
  its way. Over three seasons the 3+ rule beats Pinnacle's close by 1.4% ± 0.7% (1.9 standard errors).
  That is the only NFL edge here that beats the sharp close, not just the consensus one.
- **Spreads off the opener did not.** 2023 lost (−9.9%) with closing line value about zero; three seasons
  together are flat against Pinnacle's close. The line moves toward the model, too little to beat the price.
- **The price tier faded.** Its 2023 Monday-open bets lost slightly and did not beat the close; on three
  seasons its closing line value is +0.6% ± 0.9% against +1.9% claimed. The moneylines' big return
  (+32% on 54) is still luck: they did not beat the close (−1.2%).

**Strategy 3 (price beats Pinnacle *and* the model agrees) with NFL 2023 (Nov 13, 2026).**
`python experiments/pinnacle_reference_test.py`, a re-implementation of the Nov 6 test (Project doc
`claude/betting-strategies.md` §3; its script never reached the repo) with the same rule: agrees beats
disagrees on closing line value against Pinnacle's close in every league-season, the pooled gap 2+ SE,
and the agrees bets' return no worse than the tier's. College now includes moneylines (backfilled Nov 13).

| Monday-open price bets | Agrees: bets, return, CLV | Disagrees: bets, return, CLV |
|---|---|---|
| **NFL 2023 (unseen)** | 23, −3.5%, −0.3% ± 1.5% | 24, +0.8%, −1.0% ± 1.2% |
| NFL 2024 | 25, +16.2%, +2.0% ± 1.8% | 18, −13.1%, −0.3% ± 3.6% |
| NFL 2025 | 13, +55.2%, +9.2% ± 3.8% | 28, +34.1%, −1.8% ± 2.9% |
| NFL 2023-25 | 61, +17.1%, **+2.6% ± 1.3%** | 70, +10.6%, −1.2% ± 1.5% |
| College 2024 | 61, −3.8%, −1.3% ± 1.0% | 70, −8.4%, −0.2% ± 1.0% |
| College 2025 | 31, +20.3%, +2.5% ± 1.1% | 58, +5.5%, −2.9% ± 1.1% |

Pooled gap +2.4% ± 1.0% (2.3 SE); agrees' return +9.4% against the tier's +5.5%. **Still not kept**: college
2024 is still the cell that goes the wrong way. The new season, NFL 2023, sided with "agrees" only
barely: both lost to Pinnacle's close, agrees by less. The NFL three-season record stays the strongest
price-tier result here, but most of it is 2025. Nothing changes; the live-ledger recheck after the
season stands.

Nothing on the board changes. The 2024-2025 rows above the 2023 paragraph were graded on the October
model; with today's model the 2024-2025 numbers moved slightly (spread 2+ 166 bets +8.8%, total 3+ 85
bets +3.2%, CLV +0.7%).

## Where the edge lives (Oct 31, 2026)

The walk-forward backtest split by segment, the way the college board's was (CFB_FEATURES.md,
"Where the edge lives"): `python experiments/nfl_segments.py`, full output, with the 2014-2018
tuning seasons, the closing-spread columns, the model's miss per segment and the Pinnacle
regrade, in `experiments/out/nfl_segments.md`; the segment definitions and the rule are in
the script's docstring. It rebuilds the board's own two runs and first reproduces the
headline numbers: 3,403 games, model miss 10.02 against the line's 9.91, the model 2+ off the
opening spread 982 bets 54.5% +4.0% ± 3.0% (615 since 2019, +4.1%; the same sides at the close
51.8%), wind unders 498-379-9, and the model edges since 2019 1,070 bets 51.0% −1.3%.

Buckets are the ones the board bets: the raw model 2+ off the opener (graded at the opener's
price, games after a Monday night left out, as the opener report does), the raw model 3+ off
the closing total (there are no historical opening totals), the wind under in 10-19 mph at
the closing total, and the market-adjusted spread bets with EV above 0 at the close (the
model tier). Holdout seasons, 2019 on (W-L, return per bet ± one standard error):

| Segment | Opener 2+ | Totals 3+ at close | Wind unders | Model edges |
|---|---|---|---|---|
| Matchup: Division | 121-109 +0.4% ± 6.1% | 79-70 +2.1% ± 7.9% | 75-65 +3.5% ± 8.2% | 199-176 +2.5% ± 4.9% |
| Same conference, not division | 119-101 +3.3% ± 6.3% | 79-59 +9.7% ± 8.0% | 100-62 +19.0% ± 7.4% | 199-199 -2.8% ± 4.8% |
| Other conference | 87-62 +11.1% ± 7.4% | 48-51 -6.5% ± 9.6% | 63-37 +21.3% ± 9.1% | 136-139 -4.2% ± 5.8% |
| Slot: Prime time (TNF, SNF, MNF) | 61-59 -3.0% ± 8.7% | 41-28 +14.2% ± 11.4% | 43-24 +23.8% ± 11.3% | 101-96 -0.6% ± 6.9% |
| Sunday day | 231-192 +4.2% ± 4.5% | 152-139 +0.4% ± 5.6% | 175-124 +13.0% ± 5.5% | 389-381 -2.1% ± 3.4% |
| Saturday | 16-12 +8.9% ± 17.6% | 8-6 +9.8% ± 26.4% | 15-10 +14.8% ± 18.5% | 18-19 -5.8% ± 15.3% |
| Neutral site | 11-4 +37.8% ± 21.3% | 2-4 -35.2% ± 41.0% | 1-4 -61.3% ± 38.7% | 18-8 +34.3% ± 17.9% |
| Other (holiday day games, Fri, Tue, Wed) | 8-5 +18.0% ± 27.0% | 3-3 -3.1% ± 43.4% | 4-2 +28.8% ± 40.8% | 8-10 -11.3% ± 20.1% |
| Rest: Short week (either team 4-5 days) | 22-21 -1.9% ± 14.8% | 14-7 +27.4% ± 20.2% | 12-8 +15.7% ± 21.7% | 30-36 -11.7% ± 11.8% |
| Normal | 218-195 +0.8% ± 4.5% | 150-133 +1.8% ± 5.7% | 155-118 +9.7% ± 5.8% | 376-365 -1.7% ± 3.5% |
| Long (either team 10+ days) | 87-56 +15.9% ± 7.7% | 42-40 -0.9% ± 10.7% | 71-38 +25.2% ± 8.6% | 128-113 +2.9% ± 6.1% |
| Rest gap: Home 2+ days more rest | 42-30 +10.8% ± 10.8% | 25-17 +14.7% ± 14.8% | 35-19 +23.8% ± 12.0% | 60-67 -8.1% ± 8.4% |
| Within 1 day | 242-213 +1.6% ± 4.3% | 160-140 +2.4% ± 5.5% | 169-126 +10.6% ± 5.6% | 410-399 -1.8% ± 3.3% |
| Away 2+ days more rest | 43-29 +14.2% ± 11.1% | 21-23 -7.4% ± 14.8% | 34-19 +24.2% ± 12.9% | 64-48 +10.6% ± 9.1% |
| Roof: Dome or closed | 85-71 +4.0% ± 7.4% | 64-56 +2.4% ± 8.6% | - | 156-147 -0.8% ± 5.5% |
| Retractable, open | 9-3 +43.1% ± 24.9% | 4-2 +29.5% ± 41.0% | - | 12-6 +29.4% ± 22.2% |
| Outdoors | 233-198 +3.1% ± 4.5% | 138-122 +2.1% ± 5.9% | 238-164 +14.3% ± 4.7% | 366-361 -2.2% ± 3.5% |
| Wind: Indoors (incl. open roof) | 94-74 +6.7% ± 7.1% | 68-58 +3.7% ± 8.4% | - | 168-153 +0.9% ± 5.3% |
| Outdoors, under 10 mph | 143-117 +4.9% ± 5.7% | 75-68 +0.6% ± 8.0% | - | 199-205 -4.5% ± 4.7% |
| Outdoors, 10-19 mph | 61-57 -1.3% ± 8.7% | 53-35 +16.4% ± 10.2% | 238-164 +14.3% ± 4.7% | 119-104 +4.0% ± 6.4% |
| Outdoors, 20+ mph | 5-1 +50.6% ± 28.2% | 2-8 -61.8% ± 25.5% | - | 13-8 +19.6% ± 21.0% |
| Outdoors, no wind recorded | 24-23 -2.4% ± 13.8% | 8-11 -19.7% ± 22.2% | - | 35-44 -13.8% ± 10.8% |
| Season part: Weeks 1-4 | 89-75 +3.6% ± 7.2% | 52-56 -7.6% ± 9.2% | 46-30 +16.6% ± 10.9% | 114-120 -5.9% ± 6.2% |
| Weeks 5-9 | 78-71 -0.1% ± 7.6% | 48-44 +0.3% ± 10.0% | 59-45 +10.2% ± 9.4% | 161-130 +7.1% ± 5.6% |
| Weeks 10-14 | 71-57 +5.5% ± 8.1% | 57-41 +12.3% ± 9.6% | 73-37 +27.7% ± 8.6% | 126-132 -5.1% ± 5.9% |
| Weeks 15-18 | 74-58 +7.1% ± 8.1% | 43-35 +5.6% ± 10.9% | 45-44 -2.7% ± 10.3% | 114-114 -3.0% ± 6.2% |
| Playoffs | 15-11 +10.3% ± 18.9% | 6-4 +15.4% ± 31.4% | 15-8 +24.6% ± 18.8% | 19-18 -0.2% ± 16.2% |
| Line size: Pick'em to 3 | 110-98 +1.1% ± 6.5% | 68-77 -9.7% ± 7.9% | 92-52 +22.8% ± 7.7% | 187-188 -3.1% ± 4.9% |
| 3.5 to 7 | 130-102 +6.7% ± 6.0% | 91-65 +12.1% ± 7.6% | 94-68 +12.4% ± 7.5% | 218-197 +1.6% ± 4.7% |
| 7.5 to 10 | 50-43 +2.4% ± 9.8% | 28-27 -2.4% ± 13.1% | 30-27 +1.5% ± 12.4% | 73-72 -2.6% ± 8.0% |
| 10.5+ | 37-29 +6.8% ± 11.4% | 19-11 +21.5% ± 16.7% | 22-17 +9.2% ± 15.6% | 56-57 -3.8% ± 9.0% |
| Favourite: Home favourite | 191-167 +1.8% ± 4.9% | 120-108 +1.1% ± 6.3% | 144-98 +14.7% ± 6.0% | 325-317 -1.8% ± 3.7% |
| Road favourite | 136-105 +7.8% ± 6.1% | 86-72 +4.7% ± 7.6% | 94-66 +13.6% ± 7.5% | 209-197 -0.4% ± 4.7% |
| Quarterback: Quarterback change | 119-91 +7.9% ± 6.4% | 62-50 +6.5% ± 9.1% | 52-41 +7.8% ± 9.7% | 149-130 +2.9% ± 5.6% |
| No change | 208-181 +2.1% ± 4.7% | 144-130 +1.0% ± 5.8% | 186-123 +16.3% ± 5.4% | 385-384 -2.8% ± 3.4% |
| **All games** | **327-272 +4.1% ± 3.8%** | **206-180 +2.6% ± 4.9%** | **238-164 +14.3% ± 4.7%** | **534-514 -1.3% ± 2.9%** |

**The rule** (set before running): a segment is a lead only if its return is above zero in
both periods, the holdout return is at least two standard errors above zero, and it is still
above zero against Pinnacle's lines on 2024-2025. 167 segment-by-bucket cells were tested;
with no edge anywhere about one would pass by chance, and about four would clear the holdout
bar alone. Ten clear the holdout bar and **four pass**:

| Bucket | Segment | Holdout | 2014-2018 | Pinnacle 2024-25 | Holdout vs rest of bucket |
|---|---|---|---|---|---|
| Opener 2+ | Long rest (either team 10+ days) | 87-56 +15.9% ± 7.7% | 50-38 +8.7% ± 10.2% | 29-18 +19.1% ± 13.9% | +15.4% ± 8.8% |
| Wind unders | Weeks 10-14 | 73-37 +27.7% ± 8.6% | 53-26 +31.0% ± 10.4% | 17-11 +16.1% ± 18.0% | +18.5% ± 10.3% |
| Wind unders | Prime time | 43-24 +23.8% ± 11.3% | 18-16 +3.0% ± 16.9% | 11-10 +0.8% ± 21.5% | +11.5% ± 12.4% |
| Wind unders | No quarterback change | 186-123 +16.3% ± 5.4% | 119-98 +7.0% ± 6.6% | 39-33 +4.4% ± 11.3% | +8.5% ± 11.1% |

Reading: **none of the four is evidence that the edge lives somewhere in particular.**

- The three wind passes are the wind under itself. The bucket is +14.3% ± 4.7% on the holdout,
  so most of its large segments clear two standard errors without being different from the
  rest; none of the three beats the rest of the bucket by two standard errors. Weeks 10-14 is
  the most consistent (both periods and Pinnacle), and weeks 15-18 the weakest (−2.7% on the
  holdout, 8-20 at Pinnacle), which would fit a market that prices December weather better,
  but that is a story fitted to subsets, not a test.
- The long-rest opener bets (a team off a bye or ten days after a Thursday) are positive in 10
  of the 12 full seasons and whichever team the model backs (the rested one 57.7%, the other
  61.0%, holdout), so it is not a hidden rest feature. But it is 1.75 standard errors better
  than the rest of the opener bucket with 35 segments tried, which is what the best of 35
  looks like by chance, and 31-15 of its holdout record is 2024-2025.
- The Pinnacle check is not a fresh sample: 2024-2025 are the holdout's last two seasons,
  regraded at better lines. It confirms direction on the same games.
- New from the regrade: **the wind under itself went 52-52 at Pinnacle's close in 2024-2025**
  (−3.5% ± 9.3%; 53-52 at the consensus close), the only two-season stretch since 2014 below zero.
  Two seasons is within its noise, but it is worth reading with the forecast grade
  (`experiments/wind_forecast_grade.py`) after this season.
- Splits that look large and do not replicate: neutral-site and open-roof games (dozens of
  bets), opener bets in other-conference games (+11.1% holdout, +10.3% tuning, but 1.5
  standard errors), quarterback-change games (opener 2+ +7.9% holdout, −7.3% on 2014-2018).
  The model edges are flat to negative in almost every segment on the holdout.

What this changes: nothing on the board. No tier is restricted or extended. The two worth
watching, long-rest opener bets and wind unders in weeks 10-14, are named here so the live
ledger can be read for them after the 2026 and 2027 seasons without re-searching.

## Bet-time information: the Friday weight (Nov 19, 2026): a trade-off, applied provisionally (Ryan's call)

Every past NFL game rebuilt three ways (Project doc `claude/bettime-information-results-2026-11-19.md`): game day
(the backtest), Friday (last week's quarterback unless the Friday report has him Out/Doubtful or a starter is
coming back; the report's Out/Doubtful, no game-day inactives) and Monday (last week's quarterback, roster lists
only). The board's model applied to each, weight earned since 2019: against the close 0.22 ± 0.11 game day,
0.14 ± 0.10 Friday, 0.07 ± 0.09 Monday; against the opener 0.47, 0.39 and 0.20 ± 0.11 (the board's opener
weight is 0.21). The model's edge at the current line is mostly knowing who plays.

Pre-set test W (`claude/plan-nfl-friday-weight-2026-11-19.md`): the same model on Friday inputs, weighted by the
Friday weight instead of the game-day one. Average miss 2014-18 -0.003 ± 0.004, 2019-25 -0.013 ± 0.007 (2.0 SE),
RMS miss better in both, side win rate identical (a weight between 0 and 1 cannot change the side, a measure the
rule should not have used); 2026 to date +0.018 ± 0.022 on 150 games. Player projections: neutral. Applied for
current-line games (`nflmodel/bettime.py`, `config.FRIDAY_WEIGHT`); 0.156 for 2026 (game-day 0.290). Fitting the
model itself on Friday or Monday inputs was also tested and not kept (a trade-off and a mixed result).

## What to try next

- **Opening lines for totals.** The model's sides do best against openers;
  nobody has tested totals that way yet, and wind forecasts are what a total
  opener cannot know. That needs a source of opening totals.
- **Grade the wind under on forecasts.** Every forecast the board fetches is
  saved to `data/wind_log.csv`; `experiments/wind_forecast_grade.py` grades the
  wind under on them. After a season of logs, take its table seriously.
- **Wind direction and gusts.** Set up above; fetch the archive and run the
  test.
- **Pass catchers.** In the shadow test from October 29, 2026 (above); score it with
  `experiments/shadow_score.py` after the 2026 season and again after 2027.
- **The edge haircut.** Re-read `meta.haircut` each season: the NFL factor is 0.0 now, and
  the first season whose bets return what they claim will move it.
- **Defensive ratings.** The shadow test decides (above). Score it with
  `experiments/shadow_score.py` after the 2026 season and again after 2027.
- **College football**, where the market is softer and rosters change more.
- **Derivatives against their own closing lines.** The market log has carried team totals
  and first-half lines since Oct 30, 2026; after a season, grade the curve's carry between
  lines and the model's first-half disagreement against Pinnacle's derivative close (above).

## Referee crews and Week 18 (Nov 1, 2026)

`python experiments/referee_week18_test.py` (results in `experiments/out/referee_week18.json`).

**Referee crews: nothing.** For each game, the referee's earlier games give his crew's average
total against the closing total and home margin against the closing spread, shrunk toward 0 by
30 games. Added to the board's models alone: totals tuning +0.0035 (worse), holdout −0.0005;
margin tuning −0.0008, holdout +0.024 (worse). Not kept. Against the close the crew's past
residual predicts nothing (correlation +0.013 ± 0.019 tuning, −0.038 ± 0.023 holdout), and
betting the over or under whenever a crew leaned a point or more went 734-804. The market prices
crews, or there is nothing to price.

**Week 18: the market knows something the model does not.** Regular-season Week 18 games
(2021 on, 80 games): the raw model missed the margin by 9.84 points, the closing line by 8.87, a
gap of about a point, against 0.11 in weeks 1-17 (10.15 against 10.04). On totals the model was
no worse (10.34 against 10.57). The blend weight that would have minimized the miss in Week 18
is 0 (the line alone), against 0.07 on weeks 1-17 of the same seasons. Starters rested and
teams with nothing to play for are news the play-by-play cannot see. There are no Week 18
games in the tuning seasons, so the usual rule cannot be applied; the gap is about 2.5 standard
errors. **Done (Nov 1, 2026, `config.FINAL_WEEK_MARKET`):** Week 18 spreads and moneylines are priced
from the market alone (blend weight 0), and the model's Week 18 sides stay off the Bet sheet's
opener and model tiers and the line-movement alerts; price-tier bets still count, and totals are
unchanged. The old final week (Week 17, 2011-2020, 160 games) showed nothing (model minus line
−0.19 ± 0.31), so it applies to Week 18 of the 17-game seasons only. Every other regular-season
week since 2011, for comparison: +0.13 ± 0.04. Eighty games found after looking: the live record should confirm it.

**Already tested earlier, not re-run:** cold weather for totals (FEATURES.md, Totals: no), a
team's pace and neutral-situation pass rate for player volume (PLAYERS.md: no gain), opening
totals against Pinnacle's Monday number (above, "Graded against Pinnacle": total 2+ +4.0% ±
8.0%, not significant). Rain and snow need a precipitation history the repo does not have yet.

## Moved lines: is the curve calibrated? (Nov 1, 2026)

The Parlays page prices every spread and total within 7 points of the market off the key-number
curve. `python experiments/alt_calibration.py` (results in `experiments/out/alt_calibration.json`)
scores it walk-forward: each season's curve fitted on earlier seasons, centred on the closing
line, every played game at the line moved 1 to 7 points each way in half points (NFL 2014 on,
194,351 lines; college 2017 on, 399,183), pushes left out.

**The shape is right.** In every band from 20% to 80% the share that covered is within about a
point and a half of what the curve said, on spreads and totals in both leagues, and the gap does
not grow as the line moves further from the market: a moved line costs what the curve says it does.

**There is a lean, and it does not last.** Home sides and overs won about a point less often than
a 50/50 split at the consensus close implies, on every band, which looked like a correction to
make. By period it is not stable: NFL home sides −1.0 points to 2018, −2.5 in 2019-2022, +0.4 since
2023; NFL overs −2.0, −1.8, +0.8; college overs −2.6, −1.4, +0.2. The consensus close used to lean
toward home teams and overs and no longer does. **Nothing changed**: the parlay legs keep the curve
as it is, centred on the sharp book's own no-vig price.

## Rain and snow (Nov 1, 2026)

`data/cache/weather_history.csv` (the **Weather history** Action, Open-Meteo's free archive)
holds the rain (mm), snow (cm) and temperature during 2,372 of the 2,397 outdoor home games
since 2014; `python experiments/precip_test.py` (results in `experiments/out/precip_test.json`).
Like the wind test, it uses the weather that fell, not a forecast, so it flatters both checks.
(First run on 2,187 games; rerun on the complete history the same day, numbers below. The
conclusions didn't change.)

| Added to the total model | Tuning (to 2018) | Holdout (2019 on) | Kept by the rule |
|---|---|---|---|
| Rain, mm during the game | −0.0079 | −0.0261 | passes |
| Snow, cm | +0.369 | +0.008 | no |
| Wet (2+ mm of rain or any snow) | +0.008 | −0.043 | no |

| Unders at the closing total | Tuning | Holdout | Points under the line |
|---|---|---|---|
| Wet (2+ mm or snow) | 51-33, +15.9% | 90-59, +15.3% | −2.7 / −2.4 |
| Rain 5+ mm | 9-6 | 33-17, +26.0% | −4.2 / −5.5 |
| Snow | 17-10 | 23-21, −0.2% | −1.7 / −0.5 |

Rain helps the total model a little on both periods, and the closing total does not fully price
heavy rain: wet-game unders went 141-92 (60.5%, about +15% ± 6%) over both periods. Snow is
already priced. **Not on the board yet**: the live board would need a precipitation forecast
(the Open-Meteo forecast it already calls for wind carries one), and as with the wind under, the
forecast version has to be logged and graded before it is trusted. Rain and wind overlap
(stormy games are both); the next step is a wet under tested alongside the wind under.

**Logging from Nov 1, 2026.** The board's Open-Meteo forecast call now also returns rain and snow,
summed over the kickoff hour and the three after it (`weather.GAME_HOURS`), logged with the wind
in `data/wind_log.csv` (`precip_mm`, `snow_cm`). Games forecast wet (2+ mm or any snow) carry a
"Rain N mm" or "Snow forecast" tag on the NFL board's game cards; nothing is staked on it.
`python experiments/precip_forecast_grade.py` grades the wet under on those forecasts. Rule, set
now: it joins the Bet sheet only if, after a full season of logged forecasts, the forecast version
is positive with closing line value above zero, the same bar the wind under has to clear.

**Back-test on archived forecasts (set Nov 23, 2026; results to follow).** Ryan's factor scans
found the same lean from a different source (kickoff weather notes back to 2001: steady rain
unders 102-60), again on weather that fell. Open-Meteo archives forecasts from 2022 (a few hours
old) and, from January 2024, the forecast as it stood 1 to 7 days ahead; nothing free is older.
`experiments/fetch_forecast_history.py` (the **Forecast history** Action) caches them in
`data/cache/forecast_history.csv`; `python experiments/rain_forecast_backtest.py` grades them
(results in `experiments/out/rain_forecast_backtest.json`). Rule, written before any forecast was
fetched: the primary bet is the under when the forecast one day ahead is wet (the definition
above), 2024 on; rain only, 5+ mm and the other leads are reported beside it and do not decide.
It counts as support only if the primary wins more than 52.4% at both the opening and the closing
total with the score averaging below the line. Expect 50 to 60 games: enough to see the idea fail
on forecasts, not enough to prove it, so the full-season rule above for the Bet sheet stands.


## Staking rules from the audit (Nov 1, 2026)

Two rules, approved by Ryan, in `nflmodel/sheet.py` (both boards):

- **Wind unders at half stake** (`WIND_STAKE_SCALE = 0.5`). Their record was measured on wind
  recorded at the game; live they are bet on forecasts, and in 2024-2025 they went 52-52 at
  Pinnacle's close. Half stake until `experiments/wind_forecast_grade.py` has a full season.
- **A closing-line-value guard** (`clv_guard`, `CLV_GUARD_N = 50`, `CLV_GUARD_Z = 2`). Any kind of
  bet on the Bet sheet (price, opener, wind, model) whose live ledger shows 50 or more graded
  bets with closing line value, averaging below zero by more than two standard errors, carries
  no stake: the bets stay on the sheet, marked, and in the ledger, so the kind is still graded and
  comes back once it recovers. `meta.muted_tiers` names the kinds and the numbers; the Bet sheet
  says so. As of this change no kind has 50 graded bets yet.

## BetMGM: a price you see, never a book that bets (H-D1, Dec 13, 2026)

Ryan's call (Project doc claude/fix-decisions.md, H-D1, option A), both boards. He never bets at
BetMGM, so a stake sized there is one he won't place, and it used up week and game cap room. Its
record gives no reason to keep it as a qualifier: ledger "Other books" closing line value NFL
−3.1% ± 3.0% (23 rows), college −1.1% ± 2.1% (21 rows), against +1.5% ± 1.1% at his books (NFL).

BetMGM is still snapshotted and shown in every "Every book" table, tagged "Not your book". Only
DraftKings, FanDuel and Kalshi (`bets.BET_BOOKS = ledger.MY_BOOKS`) can make a side a price bet
(`beats_sharp`), be the Best book, the bucket book or the staked book, set Kalshi's post-at match,
count toward the caps or show "Bet now". A side that beats Pinnacle by 1% or more only at BetMGM
is untiered and unstaked, and is written to the ledger at no stake as its own kind, `price_other`,
so the "Price beats Pinnacle" record and its stake rule hold only his books, and the "Other books
(BetMGM)" line keeps growing. Rules in CONVENTIONS.md.

Effect on the boards when it went in (builds of Dec 13 02:55 UTC NFL, 06:38 UTC college): no stake
or cap moved; the headline book changed on 64 rows (NFL 18, college 46); one college model-tier
side (OU@WIS, WIS +4, +EV only at BetMGM) left the model tier.

## Closing line value dashboard (Nov 1, 2026)

The Model record page of both boards now opens with a closing-line-value section: how many graded bets
have a closing value, the average with its standard error, the share that beat the close, a table by kind
of bet and by market with each kind's stake-rule status (watching until 50 bets, staked, half stake for
wind unders, or no stake while the CLV guard has it muted), and a running-average chart per kind.

College bets had almost no closing value because Pinnacle rarely quotes college games. `closing_quotes`
now falls back to DraftKings' and then FanDuel's closing no-vig number for any game Pinnacle never quoted,
and records which book closed it (`close_book`). Those books' closes are softer than Pinnacle's, so college
CLV is a weaker signal than NFL CLV. Rows already graded stay blank; the ledger log is append-only.

## Feed for the matchup dashboards (Nov 1, 2026)

`nflmodel/dashfeed.py` writes `docs/feed/nfl.json` and `docs/feed/cfb.json` (about 50 KB and 220 KB)
for rhyman7/nfl and rhyman7/cfb, which read them from the same site:

- each game's projected line and total (the board's final projection) with the market's, keyed by
  the dashboards' game id (nflverse id for NFL, ESPN id for college), and the bets on its Bet sheet;
- each player's projection, keyed `TEAM|name` (lower case, no punctuation or Jr./III), with the
  books' main prop line for NFL players.

The dashboards show the line and bets on their game board and matchup header, and use the player
projections for the Weekly Edges prop tables in place of their old "opponent allowed ÷ average"
multiplier (raw position splits overstated matchups several times over; see the defense-vs-position
test above). Both pipelines write the feed after data.json, and the props run rewrites the NFL feed
with new lines. If the feed is missing or for another week, the dashboards hide those pieces.

## Capping long runs in yards per carry (Nov 1, 2026): no

`python experiments/capped_runs_test.py` (results in `experiments/out/capped_runs_test.json`). Every run
counted at no more than its season's 97.5th percentile (19-21 yards), scaled so the league average is
unchanged, as the input to each player's yards per carry and each defense's allowed. Keep rule set
first: holdout miss on rushing yards (RB and QB rows) better by 2 paired standard errors, tuning no
worse. Result: worse in both. Holdout 13.287 → 13.334 yards (+0.047 ± 0.008), tuning +0.012 ± 0.008;
RBs alone +0.037 ± 0.013 holdout. Not kept. The player model already shrinks yards per carry toward the
position average (60 carries of prior), which takes care of a few long runs; capping on top throws away
real information (who breaks long runs keeps doing it). The matchup sites still show capped yards on
the team cards as context, labeled as such.

## College prop history (Nov 1, 2026)

Probe first (`experiments/cfb_props_probe.py`, 431 credits): on Saturday Nov 1, 2025, 27 of the 43
college games in The Odds API's archive had DraftKings or FanDuel player props, eight markets each
(passing yards and TDs, rushing yards, receiving yards, anytime TD, and the three yardage ladders;
no receptions or attempts). `nflmodel/cfbpropbackfill.py` (workflow **College prop backfill**) saves
one snapshot per game ten minutes before kickoff under `data/props/history_cfb/<season>/`, newest
weeks first; about 2,200 credits a week. Ryan approved up to 32,000 credits for 2025. The grading
(board projections against these lines and the results) comes after.

## College props against real lines (Nov 1, 2026)

`python experiments/cfb_props_real_lines.py` (results in `experiments/out/cfb_props_real_lines.json`).
450 games of 2025 college props (DraftKings and FanDuel, ten minutes before kickoff), the college
board's walk-forward player projections, and the NFL prop distributions the Parlays page uses for
college legs. Rules were written into the script before it ran.

- **Main lines (4,328 two-sided props): the books win.** Brier: model alone 0.2551, books 0.2489
  (model worse by 0.0062 ± 0.0017). The NFL nudge (books moved 20% toward the model, at most 3
  points) came out 0.0004 ± 0.0003 better than the books alone: under the 2-standard-error bar.
  Verdict: college props are priced off the books alone; the model gets no nudge.
- **Ladders (67,061 over-only rungs, 403 games): the NFL reading of rung prices doesn't hold.**
  College rungs cleared 1-3 points less than the NFL reading says in 4 of 10 bands (outside 2
  standard errors), and raw implied odds overstate them by 3-8 points. A college reading fitted on
  these rungs (`cfb_reading_2025` in the results) is the starting point; it is checked on 2026's
  rungs before it's trusted. The model's own rung chances were worse than the NFL reading.
- **Anytime TD (7,979 props): a tie once the books are read properly.** With the NFL's assumed 10%
  margin the model looked 0.0058 better, but the books' college TD prices carry about 17.5%. Read
  at their best (in-sample, generous to the books), model minus books is -0.0004 ± 0.0008.
  Corrected the same way, the model ranks scorers slightly better (-0.0022 ± 0.0009), measured
  in-sample: a lead to recheck on 2026's live prices, not a finding.

So the "not market-tested" college legs on the Parlays page (the model alone) are the weakest
number available. College props should come from live book prices: two-sided lines at the books'
no-vig chance, ladders through a college reading, anytime TD at about a 17.5% margin.

## College props on a second season: 2024 lines (Nov 13, 2026)

Every college prop test above was judged on the 2025 lines alone. The 2024 college prop backfill
(`data/props/history_cfb/2024/`, pulled Nov 13: weeks 1-16, 855 games with DraftKings or FanDuel
props, 36,142 credits) gives a second season. `python experiments/cfb_props_real_lines.py --season 2024
--params data/cfb/prop_params.json` (and `--season 2025` for the same numbers on 2025), and
`python experiments/cfb_props_2024_recheck.py` for near-miss #7. Chances are the board's: the college
walk-forward projections with the PFF inputs and the college-fitted widths (`data/cfb/prop_params.json`,
applied Nov 4). Those widths were fitted on 2017-2024 results (so 2024's outcomes, not its prices, were
in the fit) and chosen on the 2025 lines. Game-day projections, as in the original tests. Nothing
here changes the board.

**Main lines, model minus books (Brier, lower is better):**

| | 2024 (4,071 props) | 2025 (4,321 props) |
|---|---|---|
| The model alone | +0.0036 ± 0.0018 | +0.0041 ± 0.0017 |
| Rushing yards, model alone | +0.0097 ± 0.0041 | +0.0088 ± 0.0040 |
| Receiving yards, model alone | +0.0011 ± 0.0025 | +0.0047 ± 0.0023 |
| Passing yards, model alone | +0.0058 ± 0.0037 | −0.0015 ± 0.0037 |
| **The nudge** (books moved 20% toward the model, at most 3 points; legs 25+ points apart left out) | **−0.0009 ± 0.0003** | **−0.0008 ± 0.0003** |
| Nudge: passing TDs / passing yards / receiving / rushing | −0.0009 / −0.0005 / −0.0011 / −0.0008 | −0.0007 / −0.0016 / −0.0006 / −0.0007 |

- **The model alone is still behind the books** in both seasons, mostly on rushing yards.
- **The nudge now beats the books in both seasons and on all four stats** (3.0 and 2.6 standard
  errors overall). On Nov 1 it missed (0.0004 ± 0.0003, with the NFL widths); the change is the college
  widths applied Nov 4. This passes the Nov 1 rule ("the nudge only if it beats the books by 2 standard
  errors") on a season that rule never saw. Under the Nov 11 keep rule it is close but not clean:
  passing yards on 2024 is only 0.7 standard errors. Today college props are priced off the books
  alone, so the nudge would change what the Parlays page and the college Props page show: Ryan's call,
  with its rule written first.
- **Near-miss #2 (passing yards alone, 2.05 standard errors on 2025) did not repeat**: 0.7 on 2024. It
  was one stat of four; the all-stats nudge above is the measure that held.

**Ladders (2024: 44,201 over-only rungs).** The college reading (`parlays.CFB_RUNG_CAL`, fitted on
2025's rungs) held on 2024 in 8 of 10 bands, but **reads high at the top**: rungs it puts at 80-90%
cleared 82.2% against 84.6% (± 1.0), and 90%+ cleared 86.6% against 91.3% (± 2.0). In 2025 those bands
held. These are the rungs the floors strategy uses, so in 2024 terms the safest college rungs were 2-5
points less safe than the board says. The model's own rung chances were worse than the reading in both
seasons (+0.0033 ± 0.0010, +0.0045 ± 0.0008).

**Anytime TD (2024: 9,751 props).** At the board's 17.5% margin the model alone beat the books in both
seasons (2024 −0.0035 ± 0.0011, 2025 −0.0051 ± 0.0012), but the books' best margin in 2024 was 20%, so
part of that is the reading. **Near-miss #3** (the model ranks scorers better, both corrected the same
way): 2024 −0.0011 ± 0.0008 (1.4 standard errors), 2025 −0.0021 ± 0.0009. Same direction, weaker on the
new season.

**Near-miss #7 (backs' usage by down type × margin)** at the rushing-yards main lines, new minus current
projections: 2024 −0.0007 ± 0.0007 (1.0 SE), 2025 −0.0010 ± 0.0006 (1.7 SE, on today's model). Same
direction in both seasons; carries are still slightly worse on the 2021+ holdout (mean squared error
+0.006 ± 0.012). Still a trade-off.

### More college tests re-scored on 2024 (Nov 13, 2026)

Same lines, same way as each original test (board projections with the piece against without it,
Brier at the main lines, new minus current; NFL widths as the originals). Scripts:
`experiments/cfb_pff_role_2024_recheck.py`, `experiments/cfb_prop_tests_2024_recheck.py`.

| Test (status) | Lines | 2024 | 2025 (today's model) |
|---|---|---|---|
| PFF route + snap share, receiving (on the board since Nov 4) | receiving yards | −0.0001 ± 0.0011 | −0.0005 ± 0.0010 |
| same, **floor rungs** (books' reading 65-95%) | 1,932 / 6,717 rungs | **+0.0000 ± 0.0008** | −0.0008 ± 0.0005 (1.6 SE) |
| same, receiving-yards RMSE | | 29.78 → 29.59 (4.7 SE better) | 29.45 → 29.31 (3.7 SE) |
| Rushing calibrated per position group (on the board) | rushing yards | −0.0002 ± 0.0004 | −0.0007 ± 0.0006 |
| Defense against each position (on the board) | receiving yards | **−0.0005 ± 0.0002 (2.4 SE)** | −0.0004 ± 0.0003 |
| | rushing yards | +0.0001 ± 0.0004 | −0.0003 ± 0.0004 |
| | passing yards | +0.0006 ± 0.0007 | −0.0007 ± 0.0008 |
| Early-season role prior, w = 1 (not kept) | rushing yards, weeks 1-8 | −0.0004 ± 0.0010 | −0.0004 ± 0.0009 |

- **The PFF floor-rung lead did not repeat.** Route share still makes the receiving projections more
  accurate (4.7 SE on 2024), but on 2024's floor rungs it changes nothing. It stays on the board (kept
  Nov 4 on the projections); the floor-rung recheck is closed.
- **Defense against each position holds on receiving** (2.4 SE better at the 2024 lines, the clearest
  confirmation of any college input), is flat on rushing, and is mixed on passing yards (worse on
  2024, better on 2025, both under 1 SE). For the January pass: the QB passing-yards pair.
- **Rushing by position group and the role prior:** same direction both seasons, too small to read. The
  role prior is nothing even with 2024's week 1-2 lines, which 2025 could not test.
- On 2024's floor rungs the books' reading put them at 76.5% and they cleared 73.3%: the same high
  reading at the top of the college ladder as above.

### The college ladder reading refitted on 2024 + 2025, pre-set test (Nov 13, 2026): not kept, 5 of 9

`python experiments/cfb_rung_reading_test.py` (rule in the script and the Project doc
`claude/plan-cfb-rung-reading-test-2026-11-13.md`, written before the run). Candidate: `CFB_RUNG_CAL`'s
fit on 2024 and 2025 pooled instead of 2025 alone. Holdout: the 2026 live college rungs (8,150 graded,
40 games, at the price the board first logged), unseen by either reading.

| Candidate minus current | 2024 (44,201 rungs) | 2025 (67,028) | 2026 live (8,150) |
|---|---|---|---|
| Brier, all rungs | +0.00000 | −0.00002 | +0.00013 ± 0.00013 |
| Brier, floor rungs (read 65-95%) | −0.00008 | +0.00005 | −0.00003 |
| 80%+ band: cleared vs current / candidate reading | 82.8% vs 85.5 / 85.2 | 84.9% vs 85.2 / 85.0 | **86.1% vs 84.9 / 84.7** |

**Not kept.** The pooled reading barely moves (it is 85.2% where the current is 85.5% in the top band),
and the 2026 rungs go the other way from 2024: the safest college rungs cleared 1.2 points *more* than
the board reads, and the floor band 80.7% against 78.1%. Fit on 2024 alone and scored on 2025, the
reading is worse than the current one. So 2024's high top band looks like one season's swing, not a
lasting bias; the current reading stays and no guard is needed. The January recheck on the full 2026
season's rungs stands.

### Smoothing college main-line overs with the rungs, pre-set test (Nov 13, 2026): not kept, 4 of 9

`parlays.monotone` pools each player's over legs (main line and rungs) so the chance falls as the line
rises; where the rungs just below the main line read under it, the main-line over is pulled down (by
0.5-0.7 points on average, up to about 4), so the main over and under no longer add to 1.
`python experiments/cfb_ladder_smoothing_test.py` (rule in the script and the Project doc
`claude/plan-cfb-ladder-smoothing-test-2026-11-13.md`, written first) tested keeping the main-line over
fixed and smoothing the rungs around it. Brier, candidate minus current, on player-games where they differ:

| | Main-line overs | Rungs | All over legs |
|---|---|---|---|
| 2024 (1,744 player-games) | +0.0000 ± 0.0003 | −0.00003 ± 0.00004 | −0.00003 ± 0.00006 |
| 2025 (2,158) | +0.0002 ± 0.0003 | +0.00001 ± 0.00002 | +0.00002 ± 0.00004 |
| 2026 live (273) | +0.0003 ± 0.0010 | −0.00015 ± 0.00011 | −0.00012 ± 0.00017 |

**Not kept.** Keeping the main-line over at its own number is never better on the main overs; the pulled-
down over is as good or slightly better, consistent with overs going in less often than the books'
vig-free number. The mismatch is harmless and the smoothing stays as it is.

## The model nudge on college main lines, pre-set test (Nov 13, 2026): a trade-off, 19 of 20

`python experiments/cfb_props_nudge_test.py` (results in `experiments/out/cfb_props_nudge_test.json`;
rule in the script and the Project doc `claude/plan-cfb-props-nudge-test-2026-11-13.md`, written before
the run). Candidate: the books' no-vig chance on two-sided college main lines moved 20% toward the board's
model, at most 3 points, legs 25+ points apart left at the books. Rule: below the books on all 20 measures
(four stats and all together, 2025 and 2024, game-day and bet-time projections) and on 2024 overall by 1+
standard error for both kinds. Bet-time: active = expected to play (a stat in the previous game), no
designations, so harsher than the live board.

Brier, nudged minus books (negative = better than the books):

| | All | Passing yards | Passing TDs | Rushing yards | Receiving yards |
|---|---|---|---|---|---|
| 2025, game-day | −0.0007 ± 0.0003 | −0.0015 | −0.0007 | −0.0007 | −0.0005 |
| 2025, bet-time | −0.0005 ± 0.0003 | −0.0015 | −0.0007 | **+0.0002 ± 0.0006** | −0.0004 |
| 2024, game-day (holdout) | −0.0009 ± 0.0003 | −0.0005 | −0.0009 | −0.0008 | −0.0011 |
| 2024, bet-time (holdout) | −0.0008 ± 0.0003 | −0.0006 | −0.0009 | −0.0007 | −0.0009 |
| 2026 live, as logged (40 games, reported) | −0.0020 ± 0.0008 | −0.0036 | −0.0041 | −0.0025 | −0.0005 |

**Not kept under the rule: 19 of 20 measures better; the miss is rushing yards on bet-time 2025
(+0.0002 ± 0.0006, a zero).** The holdout passes for both kinds (2.75 and 3.0 standard errors) and the
2026 live lines, unseen by anything, agree. A trade-off for Ryan.

Props check (reported): legs the nudge makes +EV at the better DraftKings/FanDuel price (the books alone
make none). They claim about +0.3% a leg. 2024: 579 bets, +5.2% ± 3.7% (bet-time), 637, +8.4% ± 3.7%
(game-day); 2025: 252, −3.1% ± 6.3% and 300, −2.9% ± 5.6%. Not an edge to bet on its own: the nudge is
for pricing legs, not for flagging them. The NFL's 7.5-point cap (reported only) came out about the same.

**Applied Nov 13, 2026 (Ryan's call on the trade-off), provisional:** `parlays.cfb_book_legs` prices
college two-sided main-line legs with the nudge exactly as tested (`CFB_W_MAIN`, `CFB_PULL_MAX`;
CONVENTIONS.md). On the Nov 13 slate it touched 874 legs, moving them 1.1 points on average (5% at
the 3-point cap). Rechecked in January on the full 2026 season's live lines; removed if worse than
the books there.

## Where the college rushing gap lives (Nov 13, 2026): quarterbacks' chances run 13 points low

`python experiments/cfb_rush_gap_diag.py` (read-only diagnostic; results in
`experiments/out/cfb_rush_gap_diag.json`). The board as it stands on Nov 13 (PFF inputs, college prop
widths), rushing-yards main lines at DK/FD, 2024 and 2025 (2,147 props), game-day and bet-time.
Model minus books, Brier: +0.0093 ± 0.0029 game-day, +0.0109 ± 0.0028 bet-time; the same in both
seasons. Each prop's share is (model − hit)² − (books − hit)².

**The main finding: the model's chance of the over is too low, and almost all of that is quarterbacks.**

| | Props | Model's average chance of the over | Share that cleared | Gap per prop |
|---|---|---|---|---|
| Quarterbacks | 568 (26%) | 35.7% | 48.9% | +0.019 ± 0.007 (55% of the gap) |
| Running backs | 1,579 (74%) | 44.0% | 45.9% | +0.006 ± 0.003 |

Both seasons, both kinds of projection. A quarterback's projection sits right on the line (median
39.9 against 39.5 on 30-50 yard lines; median result 40) but the model puts the over at 35%: its
distribution for college QB rushing is shaped wrong (its median far below its mean; 13% of these QBs
finish at 0 yards or below, sacks counted). **One logit shift per group, fitted on one season and
scored on the other, closes most of the QB gap:** fit 2024 → 2025, QB +0.016 → +0.002; fit 2025 →
2024, +0.023 → +0.003; all rushing props +0.009 → +0.005 both ways. Running backs barely move (+0.006
→ +0.006). This is a diagnostic, not a rule-based test; a fix needs its own pre-set test.

Where the rest of the gap sits (game-day, both seasons):
- **Role disagreements:** props where the projection is 30%+ off the line are 17% of props and 49% of
  the gap; within 10% of the line the model ties the books (+0.001).
- **Early season:** weeks 3-5 are 19% of props and 47% of the gap (+0.023 a prop); weeks 6-9 +0.004.
- **A regular back missing (post hoc):** 28% of props, 60% of the gap; the books knew at kickoff and
  the backtest's model did not (the live board has the official availability reports since Nov 9).
- **Not the problem:** transfers and players new to FBS (about even with the books), underdogs by 7+
  (−0.006), recent role changes.
- The best weight toward the model, as a description: 0.25 game-day, 0.15 bet-time (the live nudge is 0.2).

Note: the college Props page shows the model's QB rushing chance, and the Parlays nudge moves QB
rushing overs toward it (at most 3 points), so both lean to the under on quarterbacks until this is fixed.

### Correcting the college QB rushing chance, pre-set test (Nov 13, 2026): A kept

`python experiments/cfb_qb_rush_calibration_test.py` (rule in the script and the Project doc
`claude/plan-cfb-qb-rush-calibration-test-2026-11-13.md`, written before the run). Two corrections of
the model's chance of the over for college QB rushing yards only, fitted walk-forward **without any
betting lines** (earlier seasons' QB games scored at synthetic lines at 0.7x, 1x and 1.3x the
projection): A, a logit shift; B, an isotonic recalibration. The fitted shift is stable: +0.30 (2024,
2025 and 2017-25), +0.28 to +0.29 at bet time.

Brier at the DK/FD QB rushing main lines, new minus current:

| | Props | Current chance / cleared | A: shift | B: isotonic |
|---|---|---|---|---|
| 2024 game-day | 258 | 35.0% / 50.0% | **−0.0154 ± 0.0043** | −0.0223 ± 0.0059 |
| 2024 bet-time | 261 | 35.8% / 50.6% | **−0.0147 ± 0.0040** | +0.0003 ± 0.0073 |
| 2025 game-day (holdout) | 309 | 34.9% / 47.9% | **−0.0128 ± 0.0039** | −0.0169 ± 0.0053 |
| 2025 bet-time (holdout) | 306 | 35.1% / 48.0% | **−0.0124 ± 0.0039** | −0.0014 ± 0.0060 |
| 2026 live (55 props, logged chances) | | | −0.0126 ± 0.0122 | −0.0183 ± 0.0146 |

**A is kept under the rule** (all four better, holdout 3.2 SE both kinds, 2026 live better); B fails at
bet time. Reported: QB rushing ladder rungs, A −0.0052 ± 0.0019 (2024) and −0.0066 ± 0.0019 (2025),
B much worse (+0.022); the Parlays nudge with A's chance, −0.0003 to −0.0006 (under 1 SE). The shifted
chance averages 42% against 48-50% cleared, so it closes about half the miss; at the lines the model
goes from 0.268 to 0.255 against the books' 0.250 (2025).

**Applied Nov 13, 2026 (Ryan's go-ahead), provisional:** `data/cfb/prop_params.json` `chance_shift`
`rush_yds|QB` = 0.30 (the 2017-2025 fit), applied in `props.PropModel.probs`; the board reproduces the
test exactly (2025 game-day −0.01282). On the Nov 13 slate the model-only QB rushing overs on the Parlays
page rose 6.1 points on average and the nudged QB rushing overs 1.0 point; running backs and every
other stat unchanged. Rechecked in January on the full 2026 season.

## Live college prop prices (Nov 1, 2026)

`nflmodel/cfbprops.py` (workflow **College props**) pulls DraftKings and FanDuel college player props
for games in the next 40 hours every morning (12:13 UTC) and again before each Saturday kickoff
wave (16:13, 20:13 and 23:13 UTC, games in the next 5 hours), about three snapshots a game and
800-1,000 credits a week. One file per game under `data/props/history_cfb_live/<season>/`, rewritten
each snapshot, so the last one before kickoff is kept for grading 2026 (the ladder reading and the
anytime-TD ranking lead in "College props against real lines" get rechecked on it).
`parlays.cfb_book_legs` turns them into Parlays-page legs exactly as that test found: books' no-vig
chance on two-sided lines, `CFB_RUNG_CAL` on alternate rungs, `CFB_TD_MARGIN` (17.5%) on anytime TD,
no model nudge, only lines the books post. The model's own college legs remain only for players
and stats the books don't post, still tagged "not market-tested".

## SRS (Simple Rating System) (Nov 2, 2026): no, with one college lead

`python experiments/srs_test.py` (results in `experiments/out/srs_test.json`). Classic SRS (margin
adjusted for opponents, every game this season equal, no home field, no shrinkage) and OSRS/DSRS,
recomputed before each week from that season's earlier games, added to the walk-forward game models.
Rule, set first: lower the average miss in both periods, the holdout by 2+ standard errors.

| Change in average miss (points) | Tuning | Holdout |
|---|---|---|
| NFL margin, SRS added | +0.008 ± 0.013 | +0.008 ± 0.003 |
| NFL total, OSRS/DSRS added | +0.006 ± 0.005 | +0.002 ± 0.005 |
| NFL margin, points rating swapped for SRS | +0.035 ± 0.022 | +0.055 ± 0.020 |
| College margin, SRS added | +0.002 ± 0.006 | +0.003 ± 0.002 |
| College total, OSRS/DSRS added | +0.009 ± 0.014 | −0.017 ± 0.007 |
| College total, points rating swapped for OSRS/DSRS | +0.014 ± 0.021 | −0.046 ± 0.013 |

Not kept anywhere: the board's points rating (ratings.py: home field, recency, last season at lower
weight, shrinkage) already carries what SRS does, and swapping it out makes NFL margins worse. The
one lead: college totals did better since 2021 with this-season-only scoring ratings (OSRS/DSRS),
though not on 2017-2019. A guess worth testing on its own: the college points rating leans on last
season too much for totals in the transfer-portal years. That needs its own test with a fresh
split (choose on 2021-2023, check on 2024-2025), not a decision from this one.

### Follow-up: college totals and last season's weight (Nov 2, 2026): not kept

`python experiments/cfb_totals_carry_test.py` (results in `experiments/out/cfb_totals_carry_test.json`).
Only the points rating feeding the college total model was rebuilt, with last season carried at
0.55 (current), 0.40, 0.25, 0.10 or 0 and a 9- or 15-game half-life. Rule, set first, on a fresh
split: choose on 2021-2023, keep only if it beats the current setting on 2024-2025 by 2 standard
errors. Chosen: carry 0 (9-game half-life), 0.044 ± 0.016 better on 2021-2023; on 2024-2025 0.028 ±
0.018 better (1.5 SE): **not kept**. Every lower carry did a little better since 2021 and made no
difference on 2017-2019, so the direction is consistent, but the size is small (0.03 points on a
12.6-point average miss). Recheck after 2026 with 2024-2026 as the check.

## Head-coaching changes (Nov 2, 2026): no, with one college lead

ELWAY and SP+ adjust for coaching changes; the board does not. NFL coaches from nflverse's
home_coach / away_coach; college from Wikipedia's FBS coaching-change tables, 2014-2025
(`data/cfb/coach_changes.csv`, every firing, interim and hire with its date; in `experiments/data/` until Nov 4, 2026).
Flags per team-game: **new** (a different head coach from the start of last season; about 21% of
NFL and 16% of college team-games) and **mid** (the coach changed earlier this season; about 2%).
Features: the new-coach difference all season and weeks 1-4 only, new coach times last season's
average margin (negated: does a new coach's team drift to the middle more than the ratings allow),
and the mid-season difference; for totals, the sums. `python experiments/coach_change_test.py`
(results in `experiments/out/coach_change_test.json`). Rule, set before running: kept only if the
average miss drops in tuning and holdout, the holdout by at least 2 paired standard errors.

| Added | NFL tuning | NFL holdout (2019 on) | College tuning (2017-19) | College holdout (2021-25) |
|---|---|---|---|---|
| Margin + new coach | +0.003 ± 0.004 | +0.002 ± 0.002 | +0.013 ± 0.010 | +0.005 ± 0.006 |
| Margin + new coach, weeks 1-4 | +0.002 ± 0.003 | −0.002 ± 0.002 | +0.002 ± 0.006 | −0.001 ± 0.001 |
| Margin + new coach × last season's margin | +0.011 ± 0.008 | −0.005 ± 0.003 | +0.005 ± 0.006 | **−0.026 ± 0.009** |
| Margin + mid-season change | 0.000 ± 0.005 | +0.002 ± 0.002 | −0.001 ± 0.003 | −0.010 ± 0.009 |
| Total + new coach | 0.000 ± 0.017 | +0.009 ± 0.012 | +0.004 ± 0.004 | −0.001 ± 0.002 |
| Total + mid-season change | +0.003 ± 0.004 | +0.003 ± 0.002 | +0.003 ± 0.004 | +0.002 ± 0.001 |

**Nothing is kept.** A new coach by itself tells the model nothing the ratings and the market
pull do not already carry, in either sport, and mid-season firings add nothing. The one lead is
college: a new coach's team regressing toward the middle beat the holdout by 2.7 standard errors,
but it was slightly worse on 2017-2019, so it fails the rule. It may be real for the transfer-portal
era (rosters now turn over with the coach), or a holdout fluke; it is on the near-miss list for the
2026 recheck and the January bundle test, not on the board.

## Playing surface, grass vs turf (Nov 2, 2026): no

nfelo adds a surface adjustment to home field when the visitors play at home on the other kind of
surface. From nflverse's per-game `surface` (gaps filled from the same stadium's other games; 4
games left unknown), each game is grass or turf, and each team's home surface is that of most of
its home games that season. Visitors were off their home surface in 53% of non-neutral games, and
44% of games were on turf. `python experiments/surface_test.py` (results in
`experiments/out/surface_test.json`). Rule, set before running: kept only if the average miss
drops in tuning and holdout, the holdout by at least 2 paired standard errors.

| Added | Tuning | Holdout (2019 on) |
|---|---|---|
| Margin + visitors off their home surface | +0.005 ± 0.006 | +0.008 ± 0.007 |
| Margin + split: turf team on grass / grass team on turf | −0.009 ± 0.012 | +0.004 ± 0.012 |
| Total + game on turf | +0.025 ± 0.009 | +0.004 ± 0.003 |

**Nothing here, and not a near-miss.** Playing away from their home surface makes no difference to
visitors beyond ordinary home field, and turf adds nothing to totals beyond the indoor flag the
model already has.

## Turnover-free pass and rush ratings (Nov 2, 2026): no

ELWAY backs turnovers out of its efficiency ratings as mostly random. The board's pass and rush
ratings were rebuilt without turnover plays (NFL: interception or fumble lost; college: cfbfastR's
turnover_vec), same plays and ridge otherwise, then added next to the originals and swapped in for
them. `python experiments/turnover_free_test.py` (results in `experiments/out/turnover_free_test.json`;
the college plays come from `cfb_downs_havoc_test.py`'s cache). Rule as usual: lower average miss
in tuning and holdout, the holdout by 2 paired standard errors. Seasons through 2025.

| Change | NFL tuning | NFL holdout (2019-25) | College tuning | College holdout (2021-25) |
|---|---|---|---|---|
| Margin, added | −0.004 ± 0.006 | +0.001 ± 0.009 | +0.003 ± 0.006 | −0.005 ± 0.006 |
| Margin, swapped in | −0.010 ± 0.008 | −0.003 ± 0.005 | +0.003 ± 0.006 | −0.003 ± 0.004 |
| Total, added | +0.003 ± 0.004 | −0.003 ± 0.002 | +0.001 ± 0.006 | 0.000 ± 0.003 |
| Total, swapped in | +0.005 ± 0.005 | −0.002 ± 0.003 | +0.001 ± 0.010 | +0.003 ± 0.007 |

**Nothing here, and not a near-miss.** With turnovers in or out, the ratings predict the same, in
both sports. This agrees with the rejected fumble-luck test: once plays are clipped and the points
and market ratings are in the model, turnover luck is not something the board is missing.

*Nov 4, 2026: re-judged under the keep rule and applied.* The NFL margin swap is better on every
measure, however small, so it went on the board (see "Re-judging past tests under the keep rule",
"Applied"). The counts now live in `data/cache/team_extra_<season>.csv` (`pnt_n, pnt_epa, rnt_n,
rnt_epa`, written by `nflmodel/extra.py`); the script reads them from there.

## Totals at the opening total (Nov 2, 2026): a lead, not proven

Until now NFL totals were graded only at the close (no historical opening totals). nfelo's games
file, already downloaded for the opening spreads, has opening totals with prices from 2024 (513
games through early 2026 with both a result and a close; teams off a Monday night left out, as for
the opening spreads). `python experiments/open_totals_test.py` (results in
`experiments/out/open_totals_test.json`). Two runs from `nfl_segments.py`: "early" (quarterbacks
blind: what is known when the opener is posted) and the full run. "Moved" is how far the total
went from open to close toward the model's side, in points. Rule, set before running: a lead (for
the live log, not the board) only if, at 3+ points, the opener return is above zero and the line
moves toward the model by more than two standard errors.

| Model off the opening total by | Early run: record, return | Moved toward model | Full run: record, return | Moved |
|---|---|---|---|---|
| 1+ | 176-148-3, +3.5% ± 5.2% | +0.50 ± 0.07 | 188-161, +2.7% ± 5.1% | +0.47 ± 0.07 |
| 2+ | 103-78-1, +8.4% ± 7.0% | +0.64 ± 0.10 | 109-88, +5.3% ± 6.8% | +0.69 ± 0.10 |
| 3+ | 58-47-1, +5.0% ± 9.2% | +0.66 ± 0.13 | 62-44, +11.3% ± 9.2% | +0.82 ± 0.13 |
| 3+, games under 10 mph wind | 41-38-1, −1.4% ± 10.6% | +0.64 ± 0.14 | 51-34, +14.3% ± 10.2% | +0.72 ± 0.15 |
| 4+ | 32-21-1, +14.7% ± 12.7% | +0.79 ± 0.21 | 29-20, +12.6% ± 13.5% | +1.02 ± 0.22 |
| Same 3+ sides at the close | 52-53, −5.3% | | 56-50, +1.0% | |

Average miss: model 10.16 (early) / 10.12 (full), opening total 10.10, closing total 10.06.

**It passes the lead rule.** The total moves toward the model's side between open and close, by
about two-thirds of a point at a 3+ gap, five standard errors from zero, and in games without wind
too (so it is not the recorded wind leaking in). The same bets at the close are flat, which is the
pattern of an opener edge: the market comes to the model's number, then prices it. **Not proven
as profit**: 106 bets is far too few (the returns are 0.5 to 1.2 standard errors), and the full
run uses news from later in the week that the opener did not have. Like the opening spreads, this
belongs in the live log (the board already records each game's opening total) before anything
changes on the board.

## Blending with nfelo's model (Nov 2, 2026): passes on paper, not trusted

nfelo publishes, per game since 2009, its Elo difference at the opener (team Elo plus home field,
bye, divisional, surface, time-zone and quarterback adjustments, regressed part-way to the
market). `python experiments/nfelo_blend_test.py` (results in `experiments/out/nfelo_blend_test.json`)
blends it (nfelo_dif_open / 25, nfelo's points conversion) with the board's early run, weight
chosen on 2014-2018, graded as the opening spreads are (2,681 games, Monday games left out). Rule,
set before running: a lead if the blend lowers the holdout miss by 2+ paired standard errors and
its 2+ opener bets return more than ours.

| Holdout, 2019 on | Average miss | 2+ off the opener: record, return | Line moved toward it |
|---|---|---|---|
| Board's early run | 10.12 | 327-272-16, +4.1% ± 3.8% | +0.55 |
| nfelo | 9.93 | 110-78-3, +11.6% ± 6.8% | +1.53 |
| Blend (95% nfelo, chosen 2014-18) | 9.93 (−0.19 ± 0.05 vs ours) | 120-84-3, +12.2% ± 6.5% | +1.51 |
| Opening spread | 9.96 | | |

It passes the rule, and is **not trusted**, for three reasons found on checking:
1. **nfelo knows the starting quarterback.** Its QB adjustment uses who actually started, which at
   the opener is unknown when a team changes starters during the week. In those games nfelo
   misses by 10.27 against the opener's 10.42; in the 2,085 games with no change it misses 9.83
   against 9.82, no better than the opener. The 1.5-point line moves toward nfelo are mostly
   that news arriving.
2. **nfelo is regressed toward the opening line**, so beating our model's miss is largely the
   market beating it (our early run misses 9.93 in no-change games, the opener 9.82).
3. **In-sample:** nfelo's file is rebuilt with settings tuned on these same seasons.

What is left, games with no quarterback change: nfelo 2+ off the opener 65-47-2, +10.6% ± 8.8%
(1.2 standard errors), the line moving 1.1 points toward it. Worth a clean check, which only a
forward record can give: save nfelo's numbers each week before the games, as published.

### nfelo as published (Nov 2, 2026): no edge

nfelo also archives the spreads it published before each game, 2021 on (saved weekly to
`data/nfelo_log/` by `nflmodel/nfelolog.py`): its model line before the pull toward the market,
with the quarterbacks it assumed at the time. These are a fair forward record.
`python experiments/nfelo_published_test.py` (results in `experiments/out/nfelo_published_test.json`),
1,515 games. Rule, set before running: a lead only if nfelo's 2+ bets return more than zero by two
standard errors at the close, or at the opener with the line moving toward it.

| 2021 to now | Average miss | 2+ off the opener | 2+ off the close |
|---|---|---|---|
| nfelo, published (before its market pull) | 9.94 | 313-271-17, +2.3% ± 3.8% | 323-296-11, +0.1% ± 3.8% |
| Board's early run | 10.04 | 298-265-13, +1.1% ± 3.9% | 291-304-15, −5.9% ± 3.9% |
| Opening / closing spread | 9.85 / 9.73 | | |

**No lead.** As published, nfelo is a little more accurate than our model and less accurate than
the opener, and its bets are about break-even: strong in 2021-2022 (+19% and +16% at the opener),
negative in 2024-2025. The 2019-on result from its rebuilt file (+12%) was mostly knowing the
quarterback who started. The weekly save continues as a cheap record; the blend is not pursued.

## Pass rate over expected (Nov 2, 2026): no for totals and pass attempts; tiny gain on carries

PROE is how often a team passes compared with what down, distance, field position, score and
clock say an average team would (nflfastR's xpass); nfelo shows it, the board did not use it.
Per team-game in neutral situations (downs 1-3, win probability 0.20-0.80, more than two minutes
left in the half), 2012 on, rated as of each game like the volume ratings (recent games weighted,
last season at half, shrunk by 4 games): each offense's PROE and each defense's PROE allowed.
`python experiments/proe_test.py <pbp dir>` (results in `experiments/out/proe_test.json`). Rule,
set before running: lower miss on 2014-2018 and on 2019 on, the holdout by 2+ standard errors.

| Added | Tuning (2014-18) | Holdout (2019 on) | Kept |
|---|---|---|---|
| Team pass attempts (volume model; miss 6.18) | −0.027 ± 0.010 | −0.006 ± 0.008 | no |
| Team carries (miss 5.59) | −0.003 ± 0.007 | −0.015 ± 0.006 | passes |
| Game totals (s_proe; miss 10.47) | −0.003 ± 0.016 | +0.018 ± 0.008 worse | no |

**Little here.** A pass-happy offense does not score more than its efficiency ratings already say,
and the volume model's recent pass attempts already carry the tendency. The carries gain passes
the rule but is 0.015 carries on a 5.6-carry miss (0.3%), on the older chain projections; the
board shows the New projections for backs' carries, so it is not applied without a recheck there,
which at this size is not worth it.

*Nov 4, 2026: applied under the keep rule* in both volume regressions (see "Re-judging past tests
under the keep rule", "Applied"). PROE now lives in `data/cache/team_extra_<season>.csv` (`proe_n`,
`proe_oe`, `nflmodel/extra.py`), rated by `players.tendency`.

## nfelo's WEPA, weighted EPA (Nov 2, 2026): no

WEPA (github.com/greerreNFL/wepa) reweights each play's EPA by its kind (turnovers in part,
special teams at a learned weight, defensive plays boosted), refitted each season on earlier
seasons only; its point-in-time file gives every team's WEPA in every game since 2000 with no
look-ahead. Each team-game's offensive WEPA was added to the board's engine as one more rated
metric (opponent-adjusted, decayed, one observation per game), ridge chosen on the tuning
seasons. `python experiments/wepa_test.py` (results in `experiments/out/wepa_test.json`). Rule as
usual: lower miss on tuning and holdout, the holdout by 2+ paired standard errors.

| Change | Tuning (before 2019) | Holdout (2019 on) |
|---|---|---|
| Margin + WEPA rating | +0.002 ± 0.003 | +0.001 ± 0.004 |
| Margin, points rating swapped for WEPA | +0.036 ± 0.015 | +0.021 ± 0.016 |
| Total + WEPA rating | 0.000 ± 0.005 | −0.004 ± 0.006 |

**Nothing here, and not a near-miss.** WEPA adds nothing to the board's pass, rush, success-rate,
points and market ratings, and is a worse stand-in for the points rating, matching the earlier
turnover-free and special-teams results.

## Middles between DraftKings and FanDuel (Nov 2, 2026): never worth it

When the two books hang different numbers, betting the better side at each wins both if the result
lands between them and otherwise pays the vig. `python experiments/middles_test.py` (results in
`experiments/out/middles_test.json`, every opportunity in `middles_test.csv`), the saved 2024-2025
backfill (Monday-noon "open" and last-before-kickoff "close" snapshots), per $1 on each side.
Expected value uses Pinnacle's no-vig line at the same snapshot as the centre and how often past
games landed on each integer result around their line (NFL through 2023, college 2014-2023), so
key numbers count as often as they occur. Rule, set before running: worth flagging only if both
expected and realized are above zero, the realized by 2 standard errors.

| Gap between the books | NFL spreads (open / close) | NFL totals | College spreads | College totals |
|---|---|---|---|---|
| 0.5+ point: how often | 222 / 199 of ~570 games | 239 / 198 | 781 / 779 of ~1,540 | 692 / 660 |
| 0.5+: expected / realized per pair | −6.7% / −5.8% (open) | −6.8% / −9.3% | −7.0% / −6.8% | −6.7% / −8.0% |
| 1+ point: how often | 72 / 47 | 122 / 91 | 221 / 176 | 341 / 282 |
| 1+: expected / realized | −5.0% / −3.6% (open) | −6.1% / −8.9% | −5.9% / −7.3% | −6.1% / −8.3% |
| 1.5+ point: how often | 7 / 6 | 3 / 0 | 16 / 21 | 10 / 6 |

**No.** The two books disagree on about a third of NFL games and half of college games, but almost
always by half a point to a point, and a half-point middle lands about 1% of the time while each
pair pays two vigs. Expected value is negative at every gap, for every league and market, and the
realized returns agree. Gaps that straddle 3 or 7 essentially never happen (none in the NFL, one in
college). Middles need a wider book selection or a line that moves after you bet (the opener, then
the other side later), not two books at the same moment.

## College rushing projections: three tests and one kept (Nov 3, 2026)

Prompted by Messiah Burch at Miami (OH): chain 71.9, recent per-game average 103.6, projection
95.4, season average 83.7. Scripts in `experiments/`, results in `experiments/out/`.

**1. `cfb_rush_blend_test.py`: chain, recent average, their plain average or the projection,
closest to actual RB rushing yards?** 32,000 player-games 2017-2025 (chain or projection >= 20).
Mean absolute miss: chain 29.7 / 28.0 (tuning / holdout), recent 31.4 / 29.5, average 29.9 /
28.1, projection 30.3 / 28.6. The chain "wins" by 8 SE on the holdout while running 8.9 yards
low: rushing yards are right-skewed, absolute miss is minimised by the median, and a low
center is rewarded. Not a usable result on its own.

**2. `cfb_rush_center_test.py`: each number as the center of the prop distribution, Brier at the
2025 DraftKings/FanDuel rushing-yards main lines** (1,097 props, 386 games): chain 0.2853,
recent 0.2654, average 0.2650, projection 0.2608, the books 0.2500. The chain is the worst center
(5.4 SE worse than the projection, calls 68% of props unders when 46% of overs hit); the
projection is the best of the four and still 2.6 SE worse than the books, as on Nov 1. Nothing
changed. Burch's 95 stands, and his line is priced off the books.

**3. `cfb_rush_group_calib_test.py`: rushing calibration per position group. Kept.** The
calibration fitted one rushing-yards regression on everyone who appeared (mostly receivers and
quarterbacks with a few carries), settling on about 0.71 x chain + 0.43 x recent; running backs
alone want about 0.76 / 0.40, prop-relevant backs 0.82 / 0.30, stable every season 2019-2025.
Rule, written first: fit `rush_yds` and `carries` per group (RB; QB; WR+TE), keep only if RB
rushing-yards RMSE improves on tuning and holdout, the holdout by 2+ SE, and the Brier at the
2025 lines is no worse. Result: RMSE 40.154 -> 40.141 tuning (2.3 SE), 37.950 -> 37.937 holdout
(2.9 SE); bias +0.10 -> -0.01 on the holdout; Brier 0.2612 -> 0.2604 (1.5 SE better). Passes,
and the gain is small: about a yard on a lead back's projection. `cfbmodel.players.GROUP_STATS`,
`CALIB_GROUPS`.

**4. `cfb_rec_group_calib_test.py`: receiving calibration per group (WR; TE; RB). Kept, on a
corrected rule.** Receptions and receiving yards were fit on one pool too. First rule (both stats
must pass; TE and RB not worse; Brier no worse per group with 100+ props): failed on WR
receptions' holdout (1.2 SE) and on the RB receiving-yards Brier (0.4 SE worse on 129 props).
The rule was wrong about what the bet is: college books post no receptions lines, so
receptions are an input to the yards (the chain and the prop distribution's volume), not a
bet. Corrected rule, set before reading it against the same numbers: receiving-yards Brier at
the 2025 lines better by 2+ SE overall and no group with 300+ props worse. Result: overall
0.2580 -> 0.2561 (3.0 SE; 1,960 props), WR 0.2577 -> 0.2563 (2.6 SE), TE 0.2581 -> 0.2530
(3.5 SE); RB 129 props, below the floor. Backtest RMSE, holdout: WR receiving yards 34.17 ->
34.10 (4.7 SE), RB 22.95 -> 22.35 (6.8 SE) with the bias falling from +5.2 yards a game to
+1.5, TE 25.01 -> 24.97 (2.0 SE); WR receptions 1.2 SE, RB receptions 5.6 SE. Ryan's call,
Nov 3: accuracy decides. `CALIB_GROUPS` is now per stat; groups not listed get the pooled fit.

**NFL, same change, not kept** (`experiments/nfl_rush_group_calib_test.py`). On the NFL board
the linear calibration is live for quarterbacks' rushing; for running backs it is one input to
the boosted step. Rule: QB rushing RMSE better on tuning (2014-18) and holdout (2019+), the
holdout by 2+ SE; RB boosted RMSE and the Briers at the 2023-2025 closing lines no worse. QB
RMSE 16.116 -> 16.033 tuning (2.7 SE) and 17.829 -> 17.767 holdout (1.5 SE, short of 2); RB
boosted 32.290 -> 32.323 (0.6 SE, no change); Brier QB lines 0.2563 -> 0.2543 (1.5 SE), RB lines
0.2606 -> 0.2599 (0.8 SE). Every measure points the same way as college on a tenth of the
starting-QB sample; filed as a near-miss to re-run after the 2026 season.

**NFL receiving, same change, not kept: it is a small loss** (`experiments/nfl_rec_group_calib_test.py`).
Live for tight ends' receiving on the NFL board (WR and RB receiving come from the boosted step).
Rule: TE receiving-yards Brier at the 2023-2025 closing lines better by 2+ SE, or TE RMSE better
on both periods (holdout 2+ SE); nothing worse by 2 SE. TE receptions RMSE 2.215 -> 2.220 on
tuning (3.4 SE worse), receiving yards 28.82 -> 28.89 (2.2 SE worse); both flat on the holdout
(0.7 SE); Brier at the lines 0.2583 -> 0.2581 (0.7 SE); boosted WR and RB within 1.6 SE. The NFL
tight-end pool (about 2,500 tuning games against 14,000 college WR games) is too small to stand
alone and does better borrowing from receivers. Not a near-miss; the pooled fit stays.

## Niche props: probe and the tackle stat-crew check (Nov 2, 2026)

**What the books post** (probe, 320 credits: four 2025 week-1 games, the board's pricing snapshot
and the close, via the Prop price backfill Action):

| Market | DraftKings | FanDuel |
|---|---|---|
| Tackles + assists | ~8-9 players a game, both snapshots | none |
| Kicking points, field goals | 2 kickers a game, close only | none |
| Sacks | a few, close only | ~6 a game |
| Longest reception | ~10 a game | ~8 a game |
| Defensive interceptions | none | none |

**Tackles and the home stat crew.** Tackles are recorded by each home team's stat crew.
`python experiments/tackle_crew_test.py <stats dir> <pbp dir>` (nflverse weekly player stats and
play-by-play, 2016-2025): tackles per opponent play credited to *visiting* defenses in each stadium
(so the crew is what stays the same). The crew effect is real but modest: a stadium's factor in one
season correlates 0.42 with the next, and averaged over 2023-2025 runs from 4% below the league
rate (LAC) to 5% above it (NYG). It does **not** help project a player's tackles: scaling his
season average by the crew (prior two seasons, shrunk) made the average miss slightly worse at every
strength (+0.0003 ± 0.0006, +0.002 ± 0.001, +0.006 ± 0.002 on a 2.0-tackle miss, 2018-2025).
Rule, set before running: worth pricing tackle props on only if it helped by 2+ standard errors.
It does not, so no tackle-price backfill was bought.

## College props: where the gap lives, and college-fitted distributions (Nov 3, 2026): nothing kept

Two read-only steps from the research memo on getting the college player model past the books
(`claude/college-props-inputs-2026-11-03.md` in the Project). Same props, projections and chances
as "College props against real lines" above: the 2025 DraftKings/FanDuel main lines, the board's
walk-forward 2025 player table, the NFL prop distributions. Rushing yards 1,106 props, receiving
yards 1,960.

**1. `cfb_props_gap_diag.py`: which props carry the gap** (results in `experiments/out/cfb_props_gap_diag.json`).
Each prop's contribution is (model - hit)^2 - (books - hit)^2. At a main line the books' no-vig
chance is 50.0% on every prop, so "beating the books" here means only one thing: the model's lean
off the line has to be right more often than its size claims.

- **Over-confidence is the whole gap.** Reliability by band of the model's chance: rushing props the
  model put at 23% cleared 45%; at 74%, 44%. Receiving: 37% cleared 43%; 64% cleared 46%. The best
  single shrink of the model's chance toward 50% is 0.2 for both stats (in-sample), and even shrunk
  the model only ties the books (rushing -0.0008 ± 0.0008, receiving -0.0003 ± 0.0005). Where the
  model and books disagree by 5+ points, the model's side won 54.2% of 759 rushing props (2.3 SE
  above a coin) and 51.3% of 1,042 receiving props (nothing). The model's lean carries about a
  fifth of the information it claims.
- **Role disagreements carry most of it.** Props where the projection sits 30%+ from the line are
  16% of rushing props and 73% of the rushing gap (model 22% above the line on average; 40% of them
  cleared); 20% of receiving props and 65% of that gap (model 50% above the line; 49% cleared).
  Within 10% of the line the model is even with the books on rushing (-0.0031 ± 0.0038). When the
  model has a player for far more than the books do, the books are right.
- **Not the availability rule as such.** Props on players the model did not expect (post hoc: he
  appeared without playing the previous game) are 2-4% of props and carry none of the gap. Props
  where an expected regular teammate at the position sat out (post hoc) are about 20% of props and
  carry 34% of the rushing gap, 24% of receiving: more than their share, not most of it.
- **Rushing is an early-season problem** (weeks 3-8: 44% of props, 78% of the gap; weeks 9-16:
  +0.0040 ± 0.0049, even with the books). **Receiving is the reverse** (weeks 9-16: 76% of the gap).
  Quarterback and running-back rushing props carry the gap in proportion to their numbers.

**2. `cfb_propdist_test.py`: college-fitted prop distributions.** Rule, written first: refit the
PropModel widths per stat and position on the 2017-2024 college walk-forward table (mean held equal
to the projection) with the isotonic correction fitted on synthetic lines on the same seasons; keep
only if rushing and receiving yards each improve at the 2025 lines by 2+ SE over the NFL-fitted
chances and no stat is worse by 2 SE. Decision version: widths + correction.

| Stat | Books | Current (NFL-fitted) | College widths + correction (vs current) | College widths only (vs current, information) |
|---|---|---|---|---|
| Rushing yards | 0.2500 | 0.2604 | 0.2604 (0.0000 ± 0.0025) | 0.2582 (-0.0022 ± 0.0020, 1.1 SE) |
| Receiving yards | 0.2500 | 0.2561 | 0.2600 (+0.0038 ± 0.0022, worse) | 0.2545 (-0.0017 ± 0.0006, 3.0 SE) |
| Passing yards | 0.2500 | 0.2526 | 0.2512 (-0.0015 ± 0.0007, 2.3 SE) | 0.2506 (-0.0020 ± 0.0008, 2.5 SE) |
| Passing TDs | 0.2422 | 0.2439 | 0.2419 (-0.0019 ± 0.0012, 1.7 SE) | 0.2415 (-0.0024 ± 0.0014, 1.7 SE) |

**Fails the rule; nothing changes.** The isotonic correction, fitted on lines around the model's own
projection, makes the chances *more* extreme at the books' lines (receiving spread from 50%: 0.074
→ 0.112) and undoes the widths' gain. The widths alone point the right way on all four stats and
clear 2 SE on receiving and passing yards, not rushing (1.1 SE): a near-miss (#6 in the Project's
near-miss list), with a 2021-2024 fit giving the same picture. *Nov 4, 2026: the widths-only version
was applied under the keep rule (see "Re-judging past tests under the keep rule", "Applied", and PROPS.md
"College prop widths").* Even the best version is still
+0.0045 (receiving) and +0.0082 (rushing) behind the books: the distribution is not the main story.
The main story is the diagnostic's: the centre of the model's number is what has to improve, on
the props where it disagrees with the books by 30%+, which is a role and volume question
(candidates 1-5 in the memo), with early-season rushing roles (portal and recruiting priors,
candidate 6) moved up the list.

## College early-season role prior from CFBD background data (Nov 3, 2026): no

Candidate 1 of the college-props memo, aimed at the 78% of the rushing-yards prop gap that sits in
weeks 3-8. `python experiments/cfb_role_prior_test.py` (results in `experiments/out/cfb_role_prior_test.json`);
data from the new **CFBD player data** Action (`cfbmodel/cfbd_pull.py`, `data/cfb/cfbd/`: recruiting
ratings, transfer portal, team returning production, rosters, 2014-2026; CFBD roster ids are the
board's ESPN player ids, 98% matched).

A back's carry share starts each season from a flat prior (half the position average, worth one
game). The candidate replaced it with a ridge-fitted prior share for running backs: decayed history
entering the season and how much of it there is, 247 composite rating and stars, class year, portal
transfer, the team's returning rushing usage, rank among the team's backs; fitted walk-forward on
2015 to the season before. Weight w pseudo-games from {1, 2, 4, 8, 16}, chosen on tuning.

Rule, written first: RB rushing-yards and carries RMSE in weeks 1-8 better on the holdout (2021+)
by 2+ SE and not worse on tuning (2017-19); Brier at the 2025 rushing lines in weeks 3-8 better by
2+ SE.

- **The prior predicts the early-season share well on its own**: RMSE of a back's first-eight-weeks
  carry share 0.114 against 0.142 from his history alone and 0.140 from the flat prior (holdout).
  Rating carries most of the weight; stars are missing for 54% of back-seasons (walk-ons, older
  classes, JUCO), class year for 27%.
- **In the chain it does not help, at any weight.** w = 1 (the tuning pick): rushing RMSE 37.681 →
  37.670 (0.5 SE), carries 5.259 → 5.263 (worse, 1.3 SE). Every heavier weight is worse on both
  periods, by 2.4 SE (w = 2) to 9.6 SE (w = 16) on holdout rushing yards. Why: the shares are
  renormalised within the team, so a prior that lifts one back's share lowers his teammates', and
  the backs who already have history (most of the props) lose accuracy to those who don't; the
  calibration's recent-average term already does the early-season catching-up the prior was meant
  to do, and the chain's decayed history (last season at 60%) is a better prior than the fitted
  one for anyone who played last year.
- **Lines**: weeks 3-8 Brier 0.2677 → 0.2671 (-0.0006 ± 0.0009, 0.7 SE); all weeks 0.8 SE.
  Receiving, same features, as information: RMSE flat (1.2 SE worse on holdout), lines 0.7 SE worse.

Not kept, not a near-miss. The books' early-season edge on roles is not recruiting and portal data
applied this way. What the data may still be for: putting roster backs with no history into the
team's first games (today they get no row, and no projection, until they have played), which the
2025 lines cannot test since props start in week 3.

## College defense against each position (Nov 3, 2026): passes for five pairs, not past the books

Candidate 2 of the college-props memo. `python experiments/cfb_dvp_test.py` (results in
`experiments/out/cfb_dvp_test.json`): the NFL board's defense-against-position rating
(`nflmodel/dvp.py`: log of what a defense allowed to a position over what the projections expected,
6-game half-life, last season at half weight, shrunk by 4 games; projection x exp(b x rating), b by
least squares) on the college walk-forward projections, 2017 on.

**Stage 1, the NFL rating as is: worse on every pair but one, on the tuning seasons it was fitted
on too** (WR receiving yards 34.60 → 34.85 tuning, holdout 5.0 SE worse; RB carries 8.5 SE worse). The
NFL rating counts a player who was expected but did not appear as 0 yards allowed. With no college
injury report that is common, and the rating was measuring the opponents' absences, not the defense.

**Stage 2, rule written before it ran: the same rating from players who appeared.** Decision per
pair: RMSE better on the holdout (2021+) by 2+ SE and not worse on tuning (2017-19, where b is
fitted); then Brier for that group at the 2025 lines (b refitted on 2017-2024) no worse.

| Pair | b (2017-24) | Tuning RMSE | Holdout RMSE | Holdout z | 2025 lines, group z | Applied |
|---|---|---|---|---|---|---|
| WR receiving yards | 0.26 | 34.601 → 34.577 | 33.394 → 33.350 | -5.9 | -0.5 (1,442 props) | yes |
| WR receptions | 0.34 | 2.126 → 2.124 | 2.051 → 2.048 | -5.3 | no lines | yes |
| RB rushing yards | 0.27 | 40.192 → 40.128 | 38.022 → 37.975 | -3.0 | -0.5 (789) | yes |
| RB carries | 0.41 | 5.555 → 5.544 | 5.277 → 5.269 | -3.2 | no lines | yes |
| QB passing yards | 0.14 | 94.009 → 93.758 | 88.812 → 88.482 | -4.8 | -0.9 (628) | yes |
| TE receiving yards | 0.10 | 24.953 → 24.954 (worse) | 24.378 → 24.373 | -3.8 | -0.7 | no: tuning worse |
| RB receiving yards | 0.11 | 27.674 → 27.624 | 23.415 → 23.312 | -3.8 | **+2.0 worse** (126 props) | no: lines worse |
| TE receptions | 0.14 | | | -0.3 | | no |
| RB receptions | 0.37 | | | -1.5 | | no |

Five pairs pass; college passing yards passes where the NFL's did not. **The gains are small** (a few
hundredths of a yard on a 33-yard miss, as on the NFL board), and **against the books it is nothing**:
rushing yards -0.0004 ± 0.0007, receiving -0.0001 ± 0.0004, passing -0.0012 ± 0.0014. The books price
the matchup. It goes on the college board as a projection input and a card fact, on Ryan's go-ahead
(it changes the live projections slightly); it does not count toward closing the gap to the books.

## College targets from CFBD play stats (Nov 3, 2026): coverage check fails for 2021-2024; stop

Candidate 3 of the college-props memo. The college receiving chain runs on catch share because
cfbfastR's play-by-play names the receiver on too few incompletions from 2021 on. CFBD's own
per-play player stats (`/plays/stats`, pulled by the **CFBD player data** Action's `targets` mode
into `data/cfb/cfbd/targets_<year>.csv` and `types_<year>.csv`) record a "Target" row for the
intended receiver of an incompletion, separately from "Reception". Rule, written first: targets
over receptions must sit near the NFL's 1.5 in 2021-2025, or the test stops.

The endpoint returns about 2,000 rows a call, so a year-and-week call is a sample of 5-11 games a
week (about 135 games a season); the ratios are what matter:

| Season | Games sampled | Targets / receptions | Incompletions with a named receiver |
|---|---|---|---|
| 2021 | 129 | 1.32 | 56% |
| 2022 | 130 | 1.25 | 43% |
| 2023 | 134 | 1.21 | 36% |
| 2024 | 142 | 1.20 | 34% |
| 2025 | 138 | **1.50** | **88%** |

**Stopped.** 2021-2024 have the same hole as cfbfastR (both parse ESPN's play text): a third to a
half of incompletions carry a receiver, so a target share built on them would be a catch share
with noise. 2025 is the first season with real coverage. A walk-forward model needs fitting seasons,
so this waits: after the 2026 season there will be two seasons of real targets (2025 and 2026 live),
enough to test "target share where the season's coverage is 85%+, catch share otherwise" on the
2025 + 2026 lines. Filed on the near-miss list's rechecks, not as a near-miss. Pulling full seasons
(by game, about 800 calls a season) is not worth CFBD calls until then.

## College backs: usage by down type and player PPA from CFBD (Nov 3, 2026): one kept, one near-miss

Candidate 4 of the college-props memo. `python experiments/cfb_usage_ppa_test.py` (results in
`experiments/out/cfb_usage_ppa_test.json`); data from the **CFBD player data** Action's `usage` mode
(`data/cfb/cfbd/usage_<year>.csv`: a player's share of his team's plays on standard vs passing downs,
per season; `ppa_<year>.csv`: per player per game average PPA). Each candidate is one column multiplied
into the last calibration step (`players.CAL_EXTRA`: raw x column next to the chain and the recent
average, fitted walk-forward), rules written first.

**(a) Game script by role.** `usage_script` = (passing-downs usage - standard-downs usage, from the
back's previous season; 57% of RB rows have one) x the projected margin / 10, on carries and rushing
yards. Rule: RB carries RMSE better on tuning and holdout (2+ SE), rushing-yards Brier at the 2025
lines better by 2+ SE.

| | Tuning 2017-19 | Holdout 2021+ |
|---|---|---|
| RB carries RMSE | 5.555 → 5.546 (3.7 SE) | 5.277 → 5.271 (3.2 SE) |
| RB rushing yards RMSE | 40.192 → 40.101 (3.6 SE) | 38.021 → 37.958 (4.0 SE) |
| 2025 rushing lines, Brier (1,106 props) | | 0.2604 → 0.2592, -0.0012 ± 0.0007 (**1.9 SE**) |

Passes the projection bar on every count; the lines bar by a hair short (1.87 SE against the 2
required). **Not kept by the rule; near-miss #7.** It is the largest move toward the books of any
college candidate so far (a tenth of the rushing gap). Re-run on 2025 + 2026 lines (+ 2024 once bought).

**(b) PPA as the efficiency prior.** `ppa_rush` = the back's decayed average rushing PPA per play over
his earlier games (8-game half-life, last season at 60%, centred on the season's RB mean, shrunk by
two games; 77% of appearing RB rows have history), on rushing yards. Rule: RB rushing-yards RMSE
better on both periods, holdout 2+ SE; Brier at the 2025 lines no worse.

| | Tuning 2017-19 | Holdout 2021+ |
|---|---|---|
| RB rushing yards RMSE | 40.192 → 40.151 (2.4 SE) | 38.021 → 37.992 (3.2 SE) |
| 2025 rushing lines, Brier | | -0.0001 ± 0.0004 (no worse) |

**Passes; kept, pending the board change** (it needs the PPA file refreshed in season: the CFBD pull
gains a weekly step, and the column enters `players.build`). Size: 0.03 yards on a 38-yard miss,
nothing against the books: an accuracy input, like defense vs position.

## College PFF role inputs: routes per pass play and snap share (Nov 4, 2026): receiving kept, rushing not

Item 2 of the Nov 3 handoff. `PFF_DATA_DIR=../pff-data python experiments/cfb_pff_role_test.py`
(scores in `experiments/out/cfb_pff_role_test.json`). Data: PFF Premium Stats from the private repo
rhyman7/pff-data (`receiving_summary` for routes, `offense_summary` for snap counts), read through
`cfbmodel/pff_data.py`; no PFF rows are committed here. PFF covers every division; rows are kept only
for the board's FBS teams (the game-model frame, 136 teams in 2025). Franchises are matched to board
teams by shared players (all 1,181 FBS team-seasons 2017-2025 matched), players by name within a
team-season, weeks by team and week. Receiving yards agree exactly on 86% of matched rows (the rest are
small stat-crew corrections).

**Inputs**, as of each game from earlier games only (8-game half-life, last season at 60%):
`route_share` = routes / team pass plays; `snap_share` = offensive snaps / team snaps (team = the most
any player of the team logged that week). 84% of 2025 WR/TE/RB rows have a route share, 90% a snap
share. Each enters the last calibration step as a `CAL_EXTRA` column: receiving chain (receptions,
receiving yards) both; rushing chain (carries, rushing yards) snap share.

**Rule, written before running** (handoff memo; script docstring): fit on 2024 (one-season calibration
window, the same for the current chain), score on 2025. Each chain is kept only if all three improve by
2+ SE: (1) 2025 RMSE (receiving yards WR/TE/RB, rushing yards RB); (2) Brier at the 2025 DK/FD main
lines (receiving yards / rushing yards); (3) floor rungs: 2025 over-only alternates whose books'
reading (`CFB_RUNG_CAL`) is 65-95%, model Brier vs the current chain (betting strategy #1). Walk-forward
2017-2025 only after a pass.

| Receiving chain | Current | With PFF | Change |
|---|---|---|---|
| Receiving yards RMSE, 2025 (9,213 player-games) | 29.449 | 29.309 | **3.7 SE better** |
| Receptions RMSE (9,168) | 1.815 | 1.807 | 3.4 SE better |
| Receiving-yards lines, Brier (1,958 props; books 0.2499) | 0.2557 | 0.2552 | -0.0005 ± 0.0009 (0.6 SE) |
| Floor rungs 65-95%, Brier (6,717 rungs, 397 games; books 0.1668) | 0.1697 | 0.1690 | -0.0008 ± 0.0005 (1.6 SE) |

| Rushing chain | Current | With PFF | Change |
|---|---|---|---|
| RB rushing yards RMSE (3,647) | 37.658 | 37.653 | 1.2 SE better |
| RB carries RMSE (3,862) | 5.160 | 5.154 | 2.2 SE better |
| Rushing-yards lines, Brier (1,104 props; books 0.2500) | 0.2597 | 0.2592 | -0.0005 ± 0.0008 (0.7 SE) |
| Floor rungs 65-95%, Brier (4,118 rungs; books 0.1580) | 0.1662 | 0.1659 | -0.0003 ± 0.0002 (1.2 SE) |

**Verdict: not kept, either chain.** Route share makes the receiving projections clearly more accurate
(3.7 SE on yards, 3.4 on receptions), but that does not reach the prices: at the main lines the Brier
gain is 0.0005 (0.6 SE) and the model stays 0.0052 behind the books (2.1 SE); on the floor rungs it
moves 1.6 SE, short of 2. Snap share adds nothing to the rushing chain at the lines
or the rungs. No walk-forward (the rule runs it only after a pass). Nothing touches the board.

Worth a recheck rather than a near-miss slot: the receiving floor-rung score (1.6 SE) on 2025 + 2026
lines, and on the 2024 college prop lines (re-run Nov 13, 2026: flat, +0.0000 ± 0.0008; closed, see "More college tests re-scored on 2024"). The other 50 PFF tables
(depth, concept, scheme, blocking, pass rush, coverage; pulled Nov 4) are untested.

**Re-judged the same day under the new keep rule (CONVENTIONS.md, "Model tests"): anything that makes
the model more accurate is kept, however small.** The receiving chain was better on every 2025 measure.
The walk-forward (`--walk-forward`, default seasons and calibration window) decides:

| Walk-forward 2017-2025 | Tuning 2017-19 | Holdout 2021+ |
|---|---|---|
| Receiving yards RMSE, WR/TE/RB (route + snap share) | 31.435 → 31.418 (3.7 SE better) | 30.179 → 30.057 (**10.1 SE better**) |
| RB rushing yards RMSE (snap share) | 40.187 → 40.191 (1.8 SE worse) | 38.195 → 38.198 (1.2 SE worse) |

- **Receiving chain: kept.** Better on every measure: 2025 RMSE, the 2025 main lines, the floor rungs and
  both walk-forward periods. Applied: `cfbmodel/pff_roles.py`, `players.CAL_EXTRA` (receptions,
  receiving yards); the Update college board Action reads the private PFF data.
- **Rushing chain: not kept.** Slightly better on 2025 alone but worse on both walk-forward periods.
## Re-judging past tests under the keep rule (Nov 4, 2026)

Ryan's keep rule (CONVENTIONS.md, "Model tests", #193): anything that makes the model more accurate is
kept, however small: better on every measure, worse on none. Every past "not kept" result in FEATURES.md,
CFB_FEATURES.md, PLAYERS.md, CFB_PLAYERS.md and PROPS.md was inventoried (about 300 candidates). The
ones that would flip on their original numbers were **re-run on today's model**, because most were
measured before later changes were kept. Outputs and logs: `experiments/out/rejudge_2026-11-04/`.
NFL game-model candidates were re-run on the board's frame with today's features by
`experiments/rejudge_nfl_game.py`. The original feature test added total-model candidates to the
pre-October model, without wind or snaps.

**Better on every measure on today's model (kept under the rule; each needs a plan before the board):**

| Change | Measures (tuning / holdout, change in average miss; or as stated) |
|---|---|
| NFL margin + special-teams EPA (`d_st`) | -0.0005 / -0.0010 |
| NFL margin, turnover-free ratings swapped in | -0.0097 / -0.0031 |
| NFL team pass attempts + PROE | -0.0272 / -0.0045 |
| NFL team carries: three overlapping versions all better (PROE -0.0028 / -0.0151; play-calling pace + neutral pass rate 5.607→5.599 / 5.590→5.578; defense volume "vs usual" swapped in -0.0095 / -0.0068) | head-to-head needed to pick or combine |
| NFL prop nudge cap `PULL_MAX` 3 → 7.5 points | Brier vs the 3-point cap -0.00011 (2024) / -0.00008 (2025); return +8.4% vs +5.6%, -2.3% vs -4.2%; CLV better both |
| College margin + coverage defenders missed last game (or the change version, -0.0020 / -0.0013) | -0.0111 / -0.0005 |
| College unknown-QB value -0.30 → -0.35 | better on QB-change and all games, both periods |
| College margin + drive value (`d_dve`; with finishing -0.0041 / -0.0045) | -0.0043 / -0.0042 |
| College margin + mid-season coaching change | -0.0013 / -0.0095 |
| College total + returning offensive production (overall version -0.001 / -0.002) | -0.002 / -0.004 |
| College total + line yards per rush | -0.0010 / -0.0015 |
| College prop widths fitted on college misses, widths only (near-miss #6) | 2025 lines vs current: pass TD -0.0024, pass yards -0.0019, rec yards -0.0010, rush yards -0.0021 |
| NFL total + rain; wet-game unders (2+ mm or snow) | rain -0.0079 / -0.0259; unders +15.9% / +15.3%. On recorded weather; live needs forecasts (forecast log recheck) |
| NFL defense in player projections (shadow version) | flips on its Nov 2 numbers; in the shadow test (fixed until judged after 2027) |

**No longer better on today's model:**
- **College rushing PPA prior ("apply b"):** worse. RB rushing RMSE is 0.8 SE worse on 2017-19 and 2.6 SE worse on 2021+; it was kept on Nov 3 before defense vs position went on the board. Not to be applied.
- **College usage by downs (near-miss #7):** a trade-off. Rushing yards are better (2.3 / 2.0 SE) and better at the lines (1.8 SE), but carries are 0.6 SE worse on 2021+.
- **NFL total + wind above 10 mph:** worse now that wind is in the model.
- NFL linebacker injuries: the Oct re-test supersedes the first test (trade-off / zero).

Trade-offs (better somewhere, worse somewhere) and incomplete results (a measure missing) are listed
in the Project doc `claude/keep-rule-rejudge-2026-11-04.md`; trade-offs go to Ryan, incompletes need
a re-run with the missing measure before they can be judged.

### Applied (Nov 4, 2026, Ryan's go-ahead): the combined checks

Changes interact, so each set was re-checked together before it went on the board, against the model
`main` had, on the frame the Update board Action builds (injuries, wind, and the role signals of
`game_roles.py`, which the re-judge frame did not have). A set is kept only if it is still better on
every measure; a piece that makes the set worse is dropped and named.

**NFL game model** (`experiments/apply_check_nfl_game.py`, `experiments/out/apply_check_nfl_game.json`).
Measures: the raw model's and the blended projection's average margin miss, tuning (2014-18) and
holdout (2019 on), paired by game; the spread record at the closing line (market-adjusted sides with
EV above 0) alongside.

| Set | Raw tuning | Raw holdout | Blend tuning | Blend holdout | Spread EV>0, holdout return |
|---|---|---|---|---|---|
| main | 10.248 | 10.021 | | | −1.2% (n 1028) |
| + special teams `d_st` | +0.0002 ± 0.0043 | +0.0002 ± 0.0037 | +0.0008 ± 0.0022 | −0.0008 ± 0.0014 | −1.2% (n 1048) |
| turnover-free swap | −0.0057 ± 0.0057 | −0.0044 ± 0.0047 | −0.0025 ± 0.0030 | −0.0006 ± 0.0019 | −1.0% (n 1077) |
| both | −0.0021 ± 0.0065 | −0.0027 ± 0.0055 | −0.0006 ± 0.0033 | −0.0014 ± 0.0023 | −1.6% (n 1090) |

- **Kept: the turnover-free swap** (`d_pnt`, `d_rnt` for `d_pass`, `d_rush` in `model.MARGIN_FEATS`;
  `features_ext.PRODUCTION_METRICS` gained `pnt`, `rnt`; the counts are columns of
  `team_extra_<season>.csv`). Better on all four accuracy measures and on the holdout spread record.
- **Dropped: special teams.** On the board's frame it is a trade-off on its own (raw miss a hair worse
  in both periods) and it makes the swap's set worse on every measure. The re-judge's −0.0005 /
  −0.0010 came from a frame without the role signals. Not applied; it stays a trade-off for Ryan.

**NFL prop nudge cap** (`experiments/props_cap.py` re-run on the chain above, `experiments/out/props_cap.json`):
`parlays.PULL_MAX` 3 → 7.5 points. Against 3 points: Brier −0.00014 ± 0.00013 (2024) / −0.00008 ± 0.00010
(2025), CLV better in both folds, return better on 2025 and worse on 2024 (18 bets at 3 points; the
test reports bets, it does not choose on them). Details in PROPS.md "How far the model may move a prop".
On this week's Parlays page, legs priced at the same book number moved a median 0 and at most 7 points.

**College game model** (`experiments/apply_check_cfb_game.py`, `experiments/out/apply_check_cfb_game.json`; rule in
the docstring). Head-to-heads, each piece added alone (raw / blend, tuning / holdout): coverage defenders
*missed last game* −0.016 / −0.002, −0.009 / −0.002 beats the change version (−0.004 / −0.001, −0.003 /
−0.000); drive value with finishing added nothing to dve alone; returning *offensive* production (raw
−0.002 / −0.003) over overall (−0.001 / −0.002). The margin set (coverage missed + drive value + mid-season
coaching change + unknown QB −0.35) together: raw −0.022 ± 0.012 / −0.017 ± 0.011, blend −0.009 ± 0.005 /
−0.007 ± 0.005, better on all; nothing dropped (drive and the coaching change were each mixed on the blend
alone). Holdout spread record at the close, EV>0 sides: −0.6% (n 1792) → +0.1% (n 1874). The total set
(returning offensive production + line yards): raw −0.003 ± 0.010 / −0.005 ± 0.004, blend +0.0001 ± 0.0007
/ +0.0000 ± 0.0004: mixed by a ten-thousandth on a projection that is 95% market; **Ryan's call: applied.**
Plumbing: `cfbmodel/extra.py` (play splits and drives from the same play-by-play download as
`team_games`, defenders missing from the box scores, `data/cfb/coach_changes.csv`); the rating engine
solves `lyd` and `dve` like the base metrics. The college spread card gained rows "Coverage defenders
out" and "Mid-season coaching change"; "Returning defensive production" became "Returning production".
Week 10 board: raw spreads move 0.41 on average, max 2.9 (the coaching-change teams); projected lines at
most 0.84; totals at most 0.06; no bet added or removed.

**NFL defense in the player projections: checked, not applied** (`experiments/apply_check_nfl_defense_players.py`,
`experiments/out/apply_check_nfl_defense_players.json`; rule in the docstring). Ryan had said to apply the shadow
test's player version now, but on today's chain (after the volume changes) it is mixed, so it stays in the shadow
test under its pre-registered rule (Ryan, Nov 4: "just move on"). RMSE change, tuning 2020-22 / holdout 2023 on:

| | Tuning | Holdout |
|---|---|---|
| WR rec_yds | -0.0138 ± 0.0182 | +0.0031 ± 0.0138 |
| TE rec_yds | -0.0102 ± 0.0172 | -0.0183 ± 0.0128 |
| RB rec_yds | -0.0031 ± 0.0088 | +0.0011 ± 0.0067 |
| QB ints | -0.0007 ± 0.0017 | -0.0008 ± 0.0012 |

Receiving-yards Brier at the real lines: 2023 pricing 0.2563 → 0.2563; 2023 close 0.2587 → 0.2592; 2024 pricing 0.2580 → 0.2585; 2024 close 0.2620 → 0.2622; 2025 pricing 0.2569 → 0.2564; 2025 close 0.2576 → 0.2571. The re-judge's −0.054 / −0.005 was measured on the
October chain. It would have moved this week's receiving projections by a median 0.35 yards (max 3.9).

**College prop widths** (near-miss #6; `experiments/cfb_propdist_test.py --save`, `experiments/out/cfb_propdist_test.json`):
the widths-only version, refitted on the chain above, is better than the NFL-fitted chances on every stat at the
2025 lines (passing TDs −0.0025, passing yards −0.0019, receiving yards −0.0010, rushing yards −0.0013) and
is applied through `data/cfb/prop_params.json` (PROPS.md "College prop widths").

**NFL team volume** (`experiments/apply_check_nfl_volume.py`, `experiments/out/apply_check_nfl_volume.json`
and `_pieces.json`; rule in the script's docstring), on the turnover-free spread model. The test's
measures: the team regressions' average miss on team-games, tuning (2014-18) / holdout (2019 on).

Pass attempts + PROE (offense's, and the opponent's allowed): **−0.0145 ± 0.0092 / −0.0035 ± 0.0079**, kept.

Carries, head-to-head of the three re-judged versions and their combinations (miss, change vs the
current 5.6107 / 5.5906):

| Carries version | Tuning | Holdout |
|---|---|---|
| PROE | 5.601 (+0.0094 ± 0.0088) | 5.572 (−0.0188 ± 0.0064) |
| play-calling (pace, neutral pass rate; team and opponent) | 5.553 (−0.0392 ± 0.0112) | 5.575 (−0.0157 ± 0.0074) |
| vs usual, in place of the raw count | 5.571 (−0.0206 ± 0.0065) | 5.581 (−0.0095 ± 0.0045) |
| PROE + play-calling | 5.563 (−0.0295 ± 0.0123) | 5.570 (−0.0211 ± 0.0085) |
| **PROE + vs usual** | 5.577 (−0.0151 ± 0.0101) | **5.564 (−0.0263 ± 0.0081)** |
| play-calling + vs usual | 5.561 (−0.0314 ± 0.0126) | 5.571 (−0.0198 ± 0.0084) |
| all three | 5.569 (−0.0229 ± 0.0134) | 5.565 (−0.0253 ± 0.0095) |

PROE alone is now a trade-off (it was better on both in the re-judge, before the spread model
changed). Five versions are unbeaten on both periods; the pre-set tie-break (lowest holdout miss)
picks **PROE + vs usual**, which went on the board (`players.CAR_FEATS`). Play-calling was not
plumbed in; it stays available in `roles.py` for a later head-to-head.

Through the player chain (projection RMSE, tuning / holdout; `_pieces.json` has each piece alone):
the carries piece improves RB carries −0.0031 ± 0.0015 / −0.0034 ± 0.0014 and rushing yards −0.004 /
−0.010 and touches nothing else; the attempts piece improves QB pass attempts −0.012 / −0.002,
completions −0.005 / −0.003, passing yards −0.022 / −0.046 and TE receiving, and makes WR targets
+0.0002 / +0.0001 and WR receiving yards +0.010 ± 0.004 / +0.002 ± 0.004 worse. At the real 2023-25
lines (Brier vs the books, both pieces): passing yards better in five of six snapshots (2024 close
+0.0005 worse), rushing yards better in two and worse in three by 0.0001-0.0003, carries (2025)
better at pricing and worse at the close, receiving yards flat; "all" −0.0002 to 0.0000. **Ryan's
call (Nov 4): apply both**; the team-level measures the test reports pass and the downstream
differences are noise-sized. The WR receiving-yards and rushing-yards line numbers are recorded here
as the mixed part of the result.

## Margin curve by total and spread size (Nov 5, 2026): no, both boards

Both boards price every spread side, alternate spread, teaser leg and derivative off one margin curve
per season (one width and one set of key-number multipliers for every game). Teaser and alternate-line
bettors usually condition on the total, so `python experiments/total_curve_test.py` (and `--cfb`) refits
the curve walk-forward exactly as production does and tries: **A** width scaling with the closing total,
**B** A plus key-number multipliers by total band, **C** A plus width growing with the spread's size.
Measures (log loss, paired by game): results against the closing spread moved ±0.5 to ±6.5 points, both
6-point teaser legs, and Wong legs only. Rule, set before running: kept only if better on all three in
both the tuning and holdout seasons (NFL 2014-18 / 2019-25; college 2017-19 / 2020-25).

| Candidate | NFL tuning (alts / teaser / Wong) | NFL holdout | College tuning | College holdout |
|---|---|---|---|---|
| A | -0.00001 / -0.00001 / +0.00015 | -0.00005 / +0.00012 / -0.00001 | +0.00001 / +0.00021 / +0.00056 | +0.00003 / +0.00029 / +0.00039 |
| B | -0.00003 / -0.00004 / -0.00085 | -0.00011 / +0.00010 / +0.00004 | +0.00005 / +0.00032 / +0.00007 | +0.00004 / +0.00033 / +0.00052 |
| C | -0.00001 / -0.00001 / +0.00015 | +0.00008 / +0.00048 / +0.00055 | +0.00001 / +0.00021 / +0.00056 | +0.00003 / +0.00029 / +0.00039 |

**None passes; nothing changes.** The fitted total exponent was 0 in most NFL seasons and 0.2-0.6 in
college, the spread-size term 0 in both, and every difference is a fraction of a standard error
(`experiments/out/total_curve_test_<league>.json`). The single curve, anchored to the market's line and
price, is already as well calibrated on alternate lines and teaser legs as these refinements.

Side finding, not a rule (Nov 5, 2026 consultant review): the curve puts both kinds of Wong leg at about
75%. Since 2019, closing lines, pushes set aside, underdog legs (+1.5 to +2.5 teased to +7.5/+8.5) cleared
77.6% (330) and favourite legs (-7.5 to -8.5 teased to -1.5/-2.5) 71.1% (159), below the 73.9% a two-team
teaser at -120 needs; on 2014-18 both cleared about 76%. The gap is 1.5 standard errors, so the board's
pricing is unchanged; it is a candidate for the live teaser record (`claude/betting-strategies.md`).

## The other PFF college tables in the player projections (Nov 13, 2026): four pass, two pairs

`python experiments/cfb_pff_tables_test.py` (rule in the script and the Project doc
`claude/plan-cfb-pff-tables-test-2026-11-13.md`, written before the run; private PFF data, scores only).
14 candidates from the PFF tables not used before (receiving, rushing and passing summaries; team
grades from team_overview), each as of the game from earlier games only and entering the chain's last
calibration step like the route and snap shares. Stage 1: walk-forward RMSE better on every stat in
2017-19 and 2021-25, the holdout by 2+ SE (2, not 1, for screening 14 at once). Stage 2: Brier at the
2024 and 2025 DK/FD main lines, game-day and bet-time projections, college widths, all four better.

| Candidate | Stage 1 (tuning z, holdout z) | Stage 2 (lines) |
|---|---|---|
| R1 yards per route run → rec yds | −0.5, **−2.8** | passes (all four −0.0002 to −0.0003) |
| R2 targets per route | +0.5 / +0.8 worse | — |
| R3 depth of target (receivers) | −2.4, −1.4 | — |
| R4 slot rate | −1.5, −1.1 | — |
| U1 yards after contact per carry | +1.4, +1.3 worse | — |
| U2 avoided tackles per carry | +0.1, −3.1 | — (tuning worse) |
| P1 PFF passing grade → pass yds | −2.0, **−2.9** | passes (2024 −0.0010, 2025 −0.0004) |
| P2 QB depth of target | +1.7 worse | — |
| T1 own run-block grade | worse on tuning | — |
| T2 opponent run-defense grade | −0.9 at best | — |
| T3 own pass-block grade → pass yds | −2.4, **−4.5** | fails (2024 worse) |
| T4 opponent pass-rush grade → pass yds | −2.5, **−3.5** | fails (2025 worse) |
| T5 opponent coverage grade → pass yds | −0.3, **−3.5** | passes (2024 −0.0010, 2025 −0.0003 to −0.0005) |
| T6 opponent coverage grade → receptions, rec yds | −2.5, **−3.5** | passes (2024 −0.0006 to −0.0008, 2025 −0.0002 to −0.0003) |

Two passers in each chain, so the pairs were run as the rule says; each beat both its singles on every
measure (receptions: R1 does not enter it, so the pair ties T6 there):

| Pair | RMSE tuning / holdout | 2024 lines (game-day / bet-time) | 2025 lines | vs books, 2025 |
|---|---|---|---|---|
| **Passing: P1 + T5** | 93.87 → 93.82 (1.5 SE) / 89.25 → 88.99 (**4.4 SE**) | −0.0020 ± 0.0009 / −0.0018 ± 0.0009 | −0.0006 / −0.0007 | −0.0006 (even with the books) |
| **Receiving: R1 + T6** | 31.46 → 31.43 (2.0 SE) / 30.02 → 29.98 (**4.5 SE**) | −0.0008 ± 0.0004 / −0.0009 ± 0.0004 | −0.0005 / −0.0005 | +0.0047 (still behind) |

**Kept under the pre-set rule, provisional: the two pairs.** Small gains (a quarter-yard on an
89-yard passing miss, 0.04 yards on receiving), the same direction in every season and at bet time.
Floor rungs (reported, NFL widths): receiving pair flat to better; passing pair worse on 2024
(+0.0004 ± 0.0005), better on 2025.

**Applied Nov 13, 2026 (Ryan's go-ahead), provisional:** `cfbmodel/pff_skill.py` (`pff_yprr`,
`pff_pass_grade`, `pff_opp_cov`) in `players.CAL_EXTRA`; the board's walk-forward reproduces the test
exactly (passing holdout 89.248 → 88.992, receiving 30.024 → 29.982). On the Nov 13 slate quarterback
passing projections moved 5.1 yards on average (95th percentile 12, at most 24) and receiving yards
1.5 (95th percentile 4.8). Rechecked in January on the full 2026 season; removed if worse there. Nothing from
the rushing tables helped; the line, depth-of-target and slot inputs did not pass.

## The college PFF pairs on the NFL projections (Nov 13, 2026): passing kept, receiving not

`python experiments/nfl_pff_pairs_test.py` (rule in the script and the Project doc
`claude/plan-nfl-pff-pairs-test-2026-11-13.md`, written before the run; private PFF data, scores only).
The two pairs that went onto the college board (above) built the same way on NFL data (league
constants 2014-18) and run through the board's full pipeline, game-day and bet-time tables, the Nov 12
template. Each pair kept only if better on every measure, each holdout gain at least 1 SE.

**Passing (the QB's PFF passing grade + the opponent's coverage grade in the passing-yards calibration): kept.**

| | 2014-18 | 2019 on (holdout) |
|---|---|---|
| Passing-yards RMSE, game-day (QBs with 10+ projected attempts) | 88.52 → 88.05 (2.8 SE) | 88.26 → 87.94 (**3.0 SE**) |
| Same, bet-time | 89.72 → 89.26 (3.0 SE) | 86.07 → 85.91 (**1.6 SE**) |

Brier at the 2023-25 DK/FD passing-yards lines: closing lines, game-day −0.0007 ± 0.0009 (books
0.2502, model 0.2536 → 0.2528); pricing snapshot, bet-time −0.0003 ± 0.0009 (books 0.2502). Better
everywhere, still behind the books.

**Receiving (yards per route run + opponent coverage, calibration and the boosted step): not kept, flat.**
Game-day holdout receiving-yards RMSE 27.182 → 27.190 (worse, 0.4 SE); receptions 2014-18 worse; the
lines −0.0001 ± 0.0003 (game-day) and −0.0001 ± 0.0004 (bet-time). The NFL boosted step already has PFF
route share and targets per route; this adds nothing. Do not re-test unless Ryan asks.

**Passing pair applied Nov 13, 2026 (Ryan's go-ahead), provisional:** `nflmodel/pff_passing.py` in
`players.build`, both columns in `players.CAL_EXTRA["pass_yds"]`; the module reproduces the test's
inputs exactly. On the week 10 slate starting quarterbacks' passing projections moved 5.4 yards on
average (at most 18); receiving and rushing unchanged. Rechecked in January on the full 2026 season.

## Quarterback value from PFF grades (Nov 5, 2026): kept, on the board

`experiments/qb_pff_grade_test.py` (rule written and committed before the first run). A
quarterback's value is his decayed EPA per dropback shrunk toward a prior; today every prior is
−0.13. Here each PFF NFL game (passing_summary, 2014 on; 8,212 quarterback games, 100% of
dropbacks matched to nflverse ids) is turned into an EPA-scale score by a walk-forward linear
map fitted on earlier seasons' games (game EPA per dropback on PFF's pass grade, alone or with
big-time and turnover-worthy throw rates; about +0.014 EPA per dropback per grade point), and a
quarterback's PFF value is his decayed, dropback-weighted score shrunk toward −0.13 with Pg
dropbacks. Versions: the EPA rating shrinks toward the PFF value instead of −0.13 ("prior"),
or the PFF value is blended into the rating ("blend"). Chosen on the tuning seasons 2015-2018
(2014 is PFF's burn-in), judged on the holdout 2019 on. Raw model, average miss:

| Version | Tuning margin, all / QB-change | Tuning total | Holdout margin, all / QB-change | Holdout total |
|---|---|---|---|---|
| Current model | 9.887 / 10.278 | 10.695 | 9.994 / 10.367 | 10.467 |
| Prior, grade, Pg 100 | 9.882 / 10.282 | 10.692 | 9.992 / 10.368 | 10.465 |
| Prior, grade, Pg 200 | 9.882 / 10.271 | 10.692 | 9.991 / 10.365 | 10.465 |
| **Prior, grade, Pg 400 (chosen)** | **9.884 / 10.265** | **10.693** | **9.991 / 10.363** | **10.466** |
| Prior, grade+BTT/TWP, Pg 100 / 200 / 400 | 9.885-9.886 / 10.270-10.293 | 10.688-10.691 | 9.992-9.993 / 10.364-10.368 | 10.465-10.466 |
| Blend, a 0.25 / 0.5 | 9.896 / 9.933, 10.231 / 10.244 | 10.688 / 10.697 | 9.998 / 10.009, 10.378 / 10.413 | 10.465 / 10.467 |
| Prior + blend 0.25 | 9.898 / 10.246 | 10.686 | 9.997 / 10.381 | 10.464 |

Chosen version against the current model (paired): tuning margin −0.003 (SE 0.007), QB-change
games −0.013 (SE 0.023), total −0.003 (SE 0.004); holdout margin −0.003 (SE 0.004), QB-change
games −0.004 (SE 0.012), total −0.001 (SE 0.003). Better on all six measures, so it passes the
keep rule; margin better in 9 of 12 seasons, total in 8 of 12. Small: the model margin moves
0.11 points on average (at most 1.35). Blending the grade into a starter's rating helps
QB-change games on the tuning seasons but hurts everything on the holdout: the grade earns its
place as the starting point for a quarterback with few dropbacks, not as a second opinion on an
established starter. Big-time and turnover-worthy rates add nothing over the grade. Props: not
affected (the player projections don't read the game model's quarterback rating).

Applied Nov 5, 2026 (Ryan's go-ahead): `nflmodel/pff_qb.py`, passed to the engine as
`qb_prior_model` by the pipeline. The production code reproduces the test's six numbers exactly.
Without the PFF data (no `.pff-data` checkout) the prior is −0.13, the old model.

## Whole-roster availability weighted by PFF grades (Nov 5, 2026): no

`experiments/pff_availability_test.py` (rule committed before the first run). Every non-quarterback
player who is known to be out before kickoff (Out or Doubtful on the injury report, or on a reserve
list: RES, PUP, NWT, SUS, RSN, RSR, EXE; game-day inactives not counted) is weighted by his usual
snap share (team's last 8 PFF games, decayed) times his PFF overall grade above a replacement level
(decayed over his earlier games, shrunk with 300 snaps). Summed by unit (OL, skill, front,
secondary) into home-minus-away margin features and both-teams total features, on top of the
production model (the QB prior, d_chg_ol, d_depth1_out and d_snap_drop included). Data: PFF
offense_summary and defense_summary 2014 on (247,514 player-games, linked by nflverse's players file;
the weekly rosters carry no pff_id for offensive linemen), nflverse injury reports and rosters.
Raw model, average miss:

| Version | Tuning 2015-18 margin / total | Holdout 2019+ margin / total |
|---|---|---|
| Current model | 9.843 / 10.693 | 9.958 / 10.466 |
| A offense/defense, replacement 60 | 9.920 / 10.701 | 9.956 / 10.475 |
| B four units, 60 | 10.044 / 10.701 | 9.957 / 10.475 |
| C offense/defense, 50 | 9.927 / 10.695 | 9.953 / 10.457 |
| D offense/defense, 70 | 9.864 / 10.702 | 9.966 / 10.472 |
| E as A, replacing d_chg_ol and d_depth1_out | 9.923 / 10.701 | 9.955 / 10.475 |

No version beats the current model on the tuning seasons, so nothing is carried to the holdout and
nothing is kept. Margin better in 6 of 12 PFF-era seasons, total in 7 (version D against the current
model). The closest to a trade-off is C (better on both holdout measures by 0.005 and 0.009, worse on
the tuning margin by 0.084): not close enough to argue for. Week 18 rest games carry the largest
values and swing the fits. The opener record at 2+ points of disagreement looks better with D
(holdout 393-287, +10.1%, against 382-289, +8.6%), but availability here is Friday's knowledge, which
the opener doesn't have, so that record is flattered by construction and isn't evidence.
Props: not applicable (the player projections don't read the game model's features).

## PFF prop inputs for the floors strategy, NFL (Nov 6, 2026): both chains mixed, Ryan's call

`experiments/nfl_pff_prop_inputs_test.py` (rule committed before the first run; two plumbing fixes in
the sanity check before any measure ran: PFF's own `team` field, and linking PFF team names to board
teams through offensive players). Added to the New projections (route share already in), as of each
game from earlier games: receiving — aDOT, slot share, contested-target rate, YAC per reception, the
opponent's coverage grade; rushing — yards before contact per carry, breakaway rate, zone share, the
opponent's run-defense grade. Same walk-forward as the board; scored on RMSE (tuning 2015-18,
holdout 2019-25), Brier at the 2023-25 DK/FD main lines and Brier on the floor rungs (alternate
rungs whose books' reading is 65-95%), pricing snapshot.

| Receiving chain | Current | With PFF inputs | Change |
|---|---|---|---|
| WR receptions RMSE, tuning / holdout | 1.8257 / 1.8054 | 1.8317 / 1.8054 | +0.0060 ± 0.0030 / +0.0000 ± 0.0015 |
| RB receptions RMSE | 1.4880 / 1.3954 | 1.4856 / 1.3963 | −0.0024 ± 0.0031 / +0.0010 ± 0.0017 |
| WR receiving yards RMSE | 28.261 / 27.555 | 28.311 / 27.566 | +0.050 ± 0.049 / +0.011 ± 0.026 |
| RB receiving yards RMSE | 15.180 / 13.796 | 15.192 / 13.804 | +0.012 ± 0.031 / +0.009 ± 0.017 |
| Main lines, Brier (10,356; books 0.24898) | 0.25388 | 0.25354 | −0.00034 ± 0.00047 |
| Floor rungs 65-95%, Brier (5,492; books 0.15952; 78.8% cleared) | 0.16610 | 0.16549 | −0.00061 ± 0.00048 |

| Rushing chain | Current | With PFF inputs | Change |
|---|---|---|---|
| RB carries RMSE, tuning / holdout | 4.4527 / 4.1566 | 4.4800 / 4.1482 | +0.0273 ± 0.0119 / −0.0084 ± 0.0059 |
| RB rushing yards RMSE | 24.976 / 24.716 | 25.017 / 24.702 | +0.041 ± 0.070 / −0.013 ± 0.039 |
| Main lines, Brier (4,311; books 0.24979) | 0.25360 | 0.25345 | −0.00016 ± 0.00095 |
| Floor rungs 65-95%, Brier (3,312; books 0.16294; 78.2% cleared) | 0.17266 | 0.17191 | −0.00075 ± 0.00084 |

Receiving: better on 3 of 10 (the projections get slightly worse; the small Brier gains are within
noise). Rushing: better on 4 of 6 (worse on the tuning seasons, carries by 2.3 SE; better on the
holdout and both Brier measures, all within noise). Neither is kept by the rule; both are Ryan's call.
The larger finding: on the floor rungs the books read the outcome far better than the model, with or
without these inputs (receiving 0.1595 vs 0.1661, rushing 0.1629 vs 0.1727, gaps of 4-6 SE). The
rungs that clear 78% of the time are already priced well by the books.

## Predicting the spread's move from the opener (Nov 6, 2026): mixed, leave as is

`experiments/line_move_predict_test.py` (rule committed before the first run; one crash fixed
before any measure). Target: closing minus opening spread. Opener-time model (last week's
starters, no late news, post-Monday games out), nfelo's openers, 3,316 games 2009 on, refitted
each season on earlier seasons. Gap-only (move ~ model minus opener, what the board implies) against
the full model (+ nfelo's rating gap without its QB adjustment, last game's starter under 75% of
dropbacks for each team, the opening spread).

| | Tuning 2014-18 | Holdout 2019+ |
|---|---|---|
| Average miss of the predicted move, gap-only | 1.2340 | 1.1743 |
| Full model | 1.2399 (+0.006 ± 0.005) | 1.1760 (+0.002 ± 0.003) |
| Bets at the opener, today's rule (model off the opener by 2+) | 203-157, +7.6% ± 4.9%, CLV +0.65 | 345-282, +4.9% ± 3.7%, CLV +0.54 |
| Full rule (predicted move 0.5+ points; threshold set on tuning) | 146-104, +11.4% ± 5.9%, CLV +0.85 | 264-216, +5.0% ± 4.3%, CLV +0.64 |

Better on 2 of 4 (both returns), worse on both move measures: mixed. The extra inputs don't predict
the move better than the gap alone; the full rule's better tuning return comes from betting fewer,
bigger disagreements (about 0.14 points of move per point of gap, so 0.5 points of predicted move
is a gap of about 3.5), and on the holdout it matches today's rule (+5.0% vs +4.9%). The one input
with a sizeable fitted effect: when the home team's starter threw under 75% of its dropbacks last
game, the line moves about 0.6 points toward the away team (2.7% of games): QB news the market
prices during the week. A lead for the backup-QB work, not a rule.

## Trenches matchup from PFF: pressure allowed against pass-rush win rate (Nov 6, 2026): no

`experiments/trenches_test.py` (rule committed before the first run). Per team, decayed over earlier
games: offense pressure allowed (pressured dropbacks / dropbacks), defense pass-rush win rate, and
the offense's pressure-to-sack rate (PFF passing_pressure and defense_pass_rush, 2014 on). Expected
pressure on each offense = its pressure allowed + the opposing pass-rush win rate (centred);
expected sacks = that × its pressure-to-sack rate relative to the league. Margin: away minus home;
total: the sum. Added to the production model. Raw model, average miss:

| Version | Tuning 2015-18 margin / total | Holdout 2019+ margin / total |
|---|---|---|
| Current model | 9.843 / 10.693 | 9.958 / 10.466 |
| A pressure | 9.822 / 10.702 | 9.955 / 10.461 |
| B sacks | 9.826 / 10.706 | 9.950 / 10.461 |
| C both | 9.820 / 10.709 | 9.954 / 10.463 |

Every version is worse on the tuning total, so none is chosen and none is kept; the QB passing-yards
props check (run only for a chosen version) did not run. Version A against the current model:
tuning margin −0.021 (SE 0.018), total +0.009 (SE 0.015); holdout margin −0.004 (SE 0.013), total
−0.005 (SE 0.007): all within noise, and the totals, where the trenches should matter most, go the
wrong way on the tuning seasons.

## Backup-QB starter pick in the player projections (Nov 6, 2026): kept, on the board

`experiments/backup_qb_pick_test.py` (rule committed before the first run; an earlier draft of the
rule, with different candidates, was replaced before anything ran). When last game's starter is not
among a team's pregame-active QBs (468 team-games since 2013), `players._pick_starter` gave the passes
to the active QB with the largest share, where a QB with no games starts at half the position
average and a season-long backup with a few passes sits near 0 (Week 9, 2026: Carson Beck over
Gardner Minshew). Candidates for that fallback only: most decayed pass attempts (volume), most
decayed starts (starts), unknown QBs ranked last (known).

| Fallback games | Tuning 2013-18 (139) pick right / starter pass-yds RMSE | Holdout 2019+ (286) |
|---|---|---|
| Current (largest share) | 74.1% / 124.5 | 55.9% / 147.8 |
| **Volume (chosen)** | **79.9% / 115.5** | **73.4% / 123.3** |
| Starts | 77.7% / 119.0 | 72.4% / 125.8 |
| Known | 78.4% / 120.4 | 61.9% / 140.3 |

Volume is better on all four measures, so it passes the keep rule. 116 picks change: 29 were right
before, 85 after. Over all team-games the pick is right 94.9% / 93.6% (tuning / holdout) against
94.6% / 92.4%. Props: fallback-game QB passing-yards main lines 2023-25 (74 lines, 35 games), Brier
0.2450 against 0.2453 (books 0.2497). Applied Nov 6, 2026 (Ryan's go-ahead): `players._pick_starter`.
Switch added Dec 17, 2026 (item U12): `config.QB_PICK_VOLUME` (True = this rule; False = the largest share,
exactly as before #227), so the What's live row `nfl-backup-qb-pick` has a flip and a shadow column. No board change.

## Fixes from the Nov 11, 2026 review, tested (Nov 11, 2026): none kept

`experiments/review_fix_tests.py nfl` (rules written first: the script's docstring and the Project doc
`claude/plan-review-fixes-tests-2026-11-11.md`; run with the PFF quarterback prior, so this is the
production model). The review is `claude/model-review-2026-11-11.md`.

**T1. `d_chg_ol` built the same way for played and upcoming games: not kept.** The played-game input
counts game-day inactives; the upcoming-game input cannot (it differs on 81% of played games). Both
versions were scored predicting from the bet-time input, which is what the board has:

| Average margin miss | 2014-18 | 2019 on |
|---|---|---|
| Fitted on the full-information input (now) | 10.104 | 9.956 |
| Fitted on the bet-time input | 10.130 | 9.960 |
| Difference (SE) | +0.026 (0.013) | +0.004 (0.003) |

Worse on both, so the fit stays as it is. The mismatch is real but refitting on the thinner input
does not help; the coefficient it gives (−6.5 against −2.3) overreacts.

**T2. The totals cap (`TOTAL_WEIGHT_CAP`, 0.05): stays; one small trade-off for Ryan.**

| Cap | Blend total miss 2014-18 | 2019 on | Totals flagged +EV, 2019 on |
|---|---|---|---|
| 0.05 (now) | 10.5750 | 10.3866 | 2 bets |
| 0.15 | 10.5756 | 10.3839 | 130 bets, 55.8%, +7.9% ± 8.4% |
| 0.25 | 10.5799 | 10.3855 | 191 bets, 52.4%, +1.5% ± 7.0% |
| none | 10.5934 | 10.3855 | 191 bets, 52.4%, +1.5% ± 7.0% |
| Closing line | 10.5753 | 10.3900 | |

No cap lowers the miss on both periods (0.15 is 0.0006 worse on 2014-18 and 0.0027 better on 2019 on,
with flagged totals above zero but inside one standard error), so by the rule the cap stays. 0.15 is
the trade-off. *Ryan, Nov 11, 2026: leave it at 0.05; recheck after the 2026 season, with 2026 as the
season none of the caps were chosen on.*

**T4. The blend weight sees this season's games: not kept.** Market-adjusted margin miss +0.0014
(SE 0.0034) on 2014-18 and −0.0002 (SE 0.0016) on 2019 on: mixed and inside the noise. This season it
would be 0.31 against 0.30.

## PFF unit ratings vs production (Nov 11, 2026): descriptive check

Ryan's question: track every position group by PFF grade; when chunks of a unit are missing, does
production fall? `experiments/pff_unit_check/` (method sent to Ryan before the run; not a model
test). Player rating = snap-weighted PFF grade over earlier games (20-week half-life, shrunk toward
55 with 200 snaps). Unit drop = rating of the lineup that played minus the team's usual lineup
(snap shares over its previous 3-8 games), both at today's ratings. Regulars missing = how many of
the unit's usual top N (OL 5, WR/TE 4, DL 4, LB 2, DB 4) took zero snaps. Production is measured
against the team's trailing average plus the opponent's trailing allowed. 2015-2025, 4,342
team-games, final regular-season week left out.

Per 1 grade point of drop (t value), all six units in one regression with a QB-change control:
own OL EPA/play +0.010 (3.1), sack rate −0.31 points (−4.0); own receivers EPA/play +0.011 (3.1),
points +0.40 (2.2); opposing LB points −0.35 (−2.7), rush EPA −0.009 (−3.0); opposing DL points
−0.30 (−1.4); opposing secondary −0.09 (−0.3); own backs nothing. The drop measure is partly game
script (blowouts put backups and extra defensive backs on the field), so the counts below carry
more weight.

| Regulars missing | Games | Points vs expected | Points vs closing team total | Cover |
|---|---|---|---|---|
| Own OL, 0 | 2,401 | +0.06 ± 0.22 | +0.41 ± 0.19 | 51.1% |
| Own OL, 1 | 1,526 | −0.01 ± 0.26 | +0.24 ± 0.23 | 49.2% |
| Own OL, 2+ | 415 | −1.40 ± 0.47 | −0.90 ± 0.42 | 45.9% |
| Own WR/TE, 2+ | 215 | −0.41 ± 0.67 | +0.42 ± 0.58 | 51.4% |
| Opposing DL, 2+ | 76 | −0.93 ± 1.15 | −0.56 ± 1.04 | |
| Opposing LB, 1+ | 813 | +0.90 ± 0.37 | +1.09 ± 0.33 | 52.7% |
| Opposing DB, 2+ | 203 | −1.10 ± 0.71 | −0.18 ± 0.63 | |

Own OL 2+ by period: 2015-18 −1.96 ± 0.81, cover 47.6% (105); 2019-25 −1.20 ± 0.57, cover 45.2%
(294); 2026 weeks 4-8 −2.84 ± 2.46, 4 of 15. This uses who actually played (inactives are named 90
minutes before kickoff), and it is one bucket of about fifteen: a lead, tested at bet time below.

## Two or more offensive-line regulars out, known at bet time (Nov 11, 2026): no

`experiments/ol_bettime_test.py` (rule committed before the first run; Project doc
`claude/plan-ol-bettime-test-2026-11-11.md`). Of the team's usual five linemen (PFF snap share over
its previous 8 games), how many are Out or Doubtful on the injury report or on a reserve list.
6,600 team-games from 2015: 0 out 4,673, 1 out 1,639, 2 out 260, 3+ out 28, so the two-plus flag
fires in 4.4% (against about 10% when counted from who actually played: most of the gap is
game-day inactives and Questionable players who sit). Raw model, average miss:

| Version | Tuning 2015-18 margin / total | Holdout 2019+ margin / total |
|---|---|---|
| Current model | 9.843 / 10.693 | 9.951 / 10.466 |
| A flag 2+ | 9.847 / 10.713 | 9.949 / 10.468 |
| B count to 3 | 9.865 / 10.697 | 9.951 / 10.467 |
| C flag 2+, replacing d_chg_ol | 9.836 / 10.713 | 9.950 / 10.468 |

No version beats the current model on both tuning measures (every version is worse on the tuning
total, A by 0.020 with SE 0.008), so nothing is carried to the holdout and nothing is kept. Holdout
differences are all under one standard error (A: margin −0.0025, SE 0.0080; total +0.0018, SE 0.0026). `d_chg_ol` already carries what the injury
report knows about the line.

Props (reported, current projections; the first run printed an "actual minus projection" figure
from the wrong column, removed from the script): QB passing-yards main lines at DK/FD 2023-25 with
the flag on: 115 lines, 63 QB-games, over rate 60.0%, Brier books 0.2507, model 0.2504, actual
minus line +14.3 yards (SE 10.6). With one out: 645 lines, over 51.2%; none out: 1,901 lines, over
50.6%. No lean to the under behind a depleted line; if anything the other way, at 1.3 SE.

**Paper record from Nov 13, 2026 (`nflmodel/olwatch.py`, `data/ol_watch/`).** The market gap in the
descriptive check came from absences known only near kickoff, which this test could not see. Since
the confirmed-news rows in `data/overrides.csv` now reach `ol_core` before kickoff, every board build
logs each team with two or more of its five linemen out, with its spread and implied team total at
that moment and at the last build before kickoff, and grades it afterwards. Rule written before any
result: nothing is bet or shown from it; about 25 to 30 flags are expected in the rest of 2026, too
few to read; it is read after the 2027 season on the combined record and becomes a model test only if
the flagged teams fall short of the flag-time team total by at least 2 standard errors. The five
linemen are the game model's, not the PFF regulars of the descriptive check.

## A probability-weighted starting quarterback (Nov 11, 2026): mixed, not kept

`experiments/uncertain_qb_test.py` (rule approved by Ryan and committed before the first run; Project
doc `claude/plan-uncertain-qb-test-2026-11-11.md`; run with the PFF quarterback prior, so this is the
production model). The idea came from an outside review of the repo: the game model takes one starter
per team, and when last game's starter is Questionable the board keeps him until the daily QB check
switches it. Candidate W runs the model with the incumbent and with the backup
(`players._pick_starter`'s fallback) and averages by the incumbent's chance of starting (the earlier
start rate at his Friday practice level, walk-forward). Baseline B0 is the model with the incumbent.
Both use the bet-time offensive-line input.

Flagged games: 161 team-games in 159 games, 2016-2026. The incumbent started 62%: 91% after a full
practice (35), 55% limited (105), 48% none (21). When he sat, the backup pick was the quarterback who
started 74% of the time (61).

| Flagged games, W minus B0 (SE) | Tuning 2016-18 (41 games) | Holdout 2019 on (118) |
|---|---|---|
| Average margin miss | 9.79 → 10.05, +0.26 (0.28) | 11.10 → 11.01, −0.09 (0.12) |
| Average total miss | 13.50 → 13.32, −0.18 (0.21) | 11.50 → 11.21, −0.29 (0.11) |
| Brier, win chance | 0.2013 → 0.2049, +0.0036 (0.0071) | 0.2322 → 0.2300, −0.0022 (0.0034) |
| Brier, cover chance at the opener | 0.2418 → 0.2416, −0.0002 (0.0087) | 0.2545 → 0.2547, +0.0002 (0.0039) |

Mixed: worse on the tuning margin and win chance, flat on the cover chance, and only the total is
better in both periods (holdout 2.6 SE). Not kept. Over all 2,007 games from 2019 the margin miss
moves 9.956 → 9.951 (−0.005, SE 0.007).

What the total result is: with the incumbent, the raw model's total ran 3.4 points high in these
games in both periods, and W lowers it by 0.6 to 1.1. The board's total is 95% the market's
(`TOTAL_WEIGHT_CAP` 0.05), so applying the total half alone would move a shown total by about 0.03
to 0.05 points. It is one measure of four, found in a test that failed; a lead, not a result.

**Second question: is the model's side against the opener worse in board-flagged games** (incumbent
Questionable after a limited or no practice, the `qshade.qb_flags` trigger)? Bet-time forecast, graded
at −110:

| | Tuning 2016-18 | Holdout 2019 on |
|---|---|---|
| Board-flagged games | 14-12, +2.8% ± 19.0%, weight 0.52 ± 0.96 | 46-39, +3.3% ± 10.4%, weight 0.06 ± 0.37 |
| Other games | 356-305, +2.8% ± 3.7%, weight 0.59 ± 0.22 | 880-771, +1.8% ± 2.3%, weight 0.55 ± 0.11 |
| Return gap, flagged minus other | 0.0% ± 19.4% | +1.6% ± 10.6% |

The rule asked for the flagged games' return to be lower by at least 1 standard error in the holdout.
It is not lower. No hold rule is proposed; the "QB questionable" tag stays as information. The weight
is lower in the holdout's flagged games (by 1.3 SE) and not in tuning; with 85 games that is not
evidence either way. The other games' record is flattered by the backtest knowing each game's actual
starter and injuries, which the opener did not.

Props: no player projection is touched; no prop moves.

Limits: 41 tuning games; the report is Friday's, so this is the late-week case; the opener stands in
for the mid-week line. The forecast log (`data/forecast_log/`, from Nov 11, 2026) is what a mid-week
version of this test would read once a season of it exists.

## Offensive-line input: linemen the name match loses (Nov 11, 2026): flat, not kept under the rule; applied as a data correction (Ryan's call)

**Relabeled Dec 4, 2026 (decision 0.2, fix D4): a data correction, not a model gain.** It fits nothing to results and fixes an input known to be wrong, so it stays on and is not rechecked as a model change (`data/whats_live.json` row `nfl-ol-name-match`, `kept: fix`).

`experiments/ol_name_match_test.py`, rule in the docstring and committed before the first run (Project
doc `claude/plan-late-availability-2026-11-11.md`). Run without the private PFF data (flat quarterback
prior), so this is not exactly the production model.

**The defect.** `injuries._season` matches a team's core players, named as the snap counts spell them,
to the injury report and the weekly roster by normalised full name. Where the files spell a player
differently ("Paris Johnson" / "Paris Johnson Jr.", "Delmar Glaze" / "DJ Glaze", "Samuel Cosmi" /
"Sam Cosmi") the roster lookup finds nothing and he counts as off the roster, so unavailable, in every
game, in the fit and on the live board. It has grown as the snap counts dropped suffixes:

| | 2014-17 | 2018-20 | 2021-24 | 2025 | 2026 |
|---|---|---|---|---|---|
| Team-games where the offensive-line share differs once names are matched | 1% to 9% | 9% to 14% | 19% to 20% | 24% | 21% |
| Average share of the line counted missing: as is / matched | 0.10 / 0.09 | 0.11 / 0.09 | 0.14 / 0.10 | 0.155 / 0.100 | 0.107 / 0.058 |

On the Nov 11 board, 9 of the 14 core linemen counted as out were this error. All six groups are
affected (team-games that differ, 2012 on: OL 11.7%, DB 12.6%, DL 8.1%, WR/TE 6.4%, LB 4.8%, RB 1.0%).

**Candidate.** The same input with a looser match used only when the exact one fails, within the team:
the names agree once a Jr./Sr./II/III/IV suffix is dropped; or same last name and first initial with
only one such player on the team. `d_chg_ol` differs in 23.6% of games from 2014.

**Result** (average miss, played games with a closing spread; change is candidate minus current):

| Measure | Tuning 2014-18 (1,335) | Holdout 2019 on (2,096) | 2026 alone (136) |
|---|---|---|---|
| Raw model margin | 10.1042 → 10.1043, +0.0001 (SE 0.0083) | 9.9537 → 9.9565, +0.0028 (SE 0.0056) | −0.0188 (SE 0.0247) |
| Market-adjusted margin | 10.0353 → 10.0375, +0.0022 (SE 0.0046) | 9.8061 → 9.8065, +0.0003 (SE 0.0022) | −0.0073 (SE 0.0078) |

Flat: every difference is inside one standard error, and none is lower on tuning or holdout. Not kept
under the rule. The coefficient on `d_chg_ol` goes from −2.31 to −2.41 with the matched names. On this
week's 27 upcoming games the board's margin would move by 0.08 points on average and 0.20 at most (raw
model 0.52 at most).

Totals: no injury input, nothing moves. Props: the player projections do not read the offensive-line
group; none changed. They do read the defensive-back and linebacker groups (`opp_miss_db`,
`opp_miss_lb`), and the shadow test reads the pass catchers; the same match fails there at the rates
above. Not fixed or tested here.

A trade-off for Ryan, since the current input is known to be wrong: match the names for correctness
(accuracy unchanged on 3,431 games), or leave the fitted model alone.

**Applied anyway (Ryan, Nov 11, 2026): the offensive line's names are matched** (`injuries.alias_map`,
`ALIAS_GROUPS = ("ol",)`), because the input was wrong as it stood and accuracy is the same either way.
Every season's `miss_ol` in `data/cache/injury_groups_<season>.csv` was rebuilt (953 team-games changed,
2013 on; no other column moved). Provisional: re-run this test with the 2026 season complete and the PFF
data at the January recheck. The other groups keep the exact match until tested with a props check.

## Projected unit matchup gaps from PFF grades (Nov 13, 2026): no

`experiments/unit_matchup_test.py` (rule committed before the first run; Project doc
`claude/plan-unit-matchup-test-2026-11-13.md`). Ryan's question: the private unit tracker now sets
each offensive unit against the defensive unit it faces this week; should the game model use it?
The Nov 5 and Nov 11 tests added what was missing from a unit. This one adds the unit's level and
sets it against the unit across from it: line v defensive line, receivers v secondary, backs v
linebackers, at bet-time knowledge (usual lineup, less players Out, Doubtful or on a reserve list,
their snaps passed to depth players; each unit rating against the league average that week).

Raw model average miss, margin / total, tuning 2015-18 (1,068 games) then holdout 2019 on (2,097):

| Version | Tuning | Holdout |
|---|---|---|
| Current model | 9.841 / 10.693 | 9.950 / 10.462 |
| A three gaps, projected | 9.870 / 10.723 | 9.943 / 10.463 |
| B one gap (mean of three), projected | 9.843 / 10.706 | 9.949 / 10.453 |
| C shift only (what the week's absences move) | 9.847 / 10.751 | 9.966 / 10.471 |
| D three gaps, usual lineup (no injury information) | 9.872 / 10.735 | 9.939 / 10.466 |

- No version beats the current model on both tuning measures (none on either), so nothing is
  carried to the holdout and nothing is kept.
- Reported, not used: the holdout differences are all within about 1 standard error (A margin
  -0.008 ± 0.009; B total -0.009 ± 0.012; D margin -0.012 ± 0.011; C worse on both).
- The closing spread already explains 43.5% of version B's margin feature: the gap is mostly how
  good the two teams are, which the ratings and the line already carry. The shift from a week's
  absences is small (SD about 1 grade point per matchup against about 4 for the level).
- How often regulars are out at bet time, of 6,512 team-games: offensive line two or more 4.4%,
  receivers 3.1%, secondary 2.7%, defensive line 1.6%, linebackers 0.7%.
- Props (reported): QB passing-yards main lines at DK/FD 2023-25 by thirds of the offense's
  projected receivers-v-secondary gap. Bottom third: 863 lines, over 49.0%, actual minus line -1.6
  yards (SE 3.4). Middle: 907, 52.6%, +3.6 (3.3). Top: 891, 51.6%, +5.9 (3.2). The top third is
  1.8 SE, under the 2 SE bar for its own test; the model's Brier is worse than the books' in the
  top and bottom thirds (0.2528 and 0.2542 against 0.2501 and 0.2502).
- Reading: with the Nov 5 and Nov 11 results, three framings of PFF unit strength (value missing,
  a two-linemen flag, matchup gaps) add nothing to the game model at bet time. What remains open
  is game-day absences, which `data/ol_watch/` records from Nov 13, 2026.

## NFL: pulling back projections that sit well above a player's season average (Nov 18, 2026): a trade-off, not applied

Lead: the Weekly Review's Best Matchups page (2026 weeks 7-10) showed listed NFL players reaching
their typical game less often than similar unlisted players. Rule written before the run: Project doc
`claude/plan-nfl-lift-shrink-test-2026-11-18.md`. Script `experiments/nfl_lift_shrink_test.py`,
output `experiments/out/nfl_lift_shrink_test.json`.

The change tested, after the final projection: `new = proj - b * max(0, proj - (1+T) * season
average)`, players with 3+ earlier games this season, b per stat fitted on earlier seasons only.
Versions A T=0, B T=0.25, C T=0.50; A was chosen on tuning for all three stats.

| Stat | Tuning RMSE game-day | Tuning RMSE bet-time | Holdout RMSE game-day | Holdout RMSE bet-time | Brier, closing lines | Brier, pricing snapshot |
|---|---|---|---|---|---|---|
| Passing | -0.141 (se 0.086) | -0.228 (0.100) | -0.125 (0.105) | -0.142 (0.117) | **+0.0034 (0.0012) worse** | **+0.0031 (0.0012) worse** |
| Rushing | -0.023 (0.028) | -0.038 (0.035) | -0.063 (0.027) | -0.093 (0.031) | **+0.0006 (0.0003) worse** | +0.0003 (0.0004) worse |
| Receiving | -0.068 (0.014) | -0.048 (0.012) | -0.009 (0.011) | -0.021 (0.010) | **+0.0011 (0.0002) worse** | **+0.0009 (0.0003) worse** |

(Negative = candidate better. Tuning 2014-18, holdout 2019-25, Brier at 2023-25 DK/FD main lines.)

- Mixed on every stat: yardage error a hair better (0.1% to 0.3%), the calls at the books' lines
  worse on all six prop measures, most by 2.5 to 5 standard errors. Under the rule that is a
  trade-off for Ryan, not a keep. Recommendation: do not apply; the board is used for the calls at
  the lines, and those get worse.
- The lead is real on average but small: players projected 25%+ above their season average finished
  under the projection by 2.4 yards rushing (se 0.6, n 2,146) and 1.6 receiving (se 0.3, n 5,801) in
  the holdout, and 18 passing (se 9, n 75). The fitted pull-back over-corrects (after it they run
  1.1 to 1.3 yards over), and b drifts down across seasons.
- Fitted b in the holdout: passing 0.43-0.57, rushing 0.24-0.28, receiving 0.28-0.36. Share of
  player-games touched by version A: 29% passing, 40% rushing, 40% receiving.
- Nothing in the model, boards or Best Overall list changed.

## NFL: an in-season drift correction for the player projections (Nov 18, 2026): not applied

Lead: the Weekly Review's Players page showed NFL players reaching Typical 55% of the time in
2026 (reminder item 1, "projections running low"). A look across seasons first: 2019-25 the
projections are centred (receivers, tight ends and backs within about 1 yard, 48-52% reaching
Typical; quarterbacks who started 3 to 6 yards high), and 2026 is the odd one (wide receivers
+2.9 yards, 54%). So the test was whether a season's running miss should nudge the rest of that
season. Rule written before the run: Project doc `claude/plan-nfl-season-drift-test-2026-11-18.md`.
Script `experiments/nfl_season_drift_test.py`, output `experiments/out/nfl_season_drift_test.json`.

`new = proj x (1 + k x r)`, r = the position group's running (actual - projected) / projected that
season from earlier weeks. A: k fitted on earlier seasons. B: k = 0.5. C: as A, r from the last 4
weeks only.

| Stat | Chosen on tuning | Tuning RMSE gd / bt | Holdout RMSE gd / bt | Brier closing / snapshot |
|---|---|---|---|---|
| Passing | C | -0.087 (0.027) / -0.048 (0.013) | -0.271 (0.096) / -0.238 (0.092) | **+0.0009 (0.0008) / +0.0013 (0.0008) worse** |
| Rushing | none | A, B, C each worse on one tuning table | not read | not read |
| Receiving | C | -0.015 (0.007) / -0.015 (0.010) | **+0.007 (0.004) / +0.007 (0.005) worse** | **+0.0002 (0.0001) / +0.0004 (0.0001) worse** |

- Passing is a genuine trade-off: yardage error 0.3% better on the holdout (about 2.7 standard
  errors), the calls at the DraftKings/FanDuel lines worse by 1.2 to 1.6. Recommendation: do not
  apply; the gain is small and the props check goes the wrong way.
- Receiving: the tuning gain did not hold up; worse on the holdout and at the lines. Rushing:
  nothing to carry forward.
- What it would be doing now (r through week 10, 2026): WR +6.3%, RB receiving +1.8%, TE -1.3%,
  QB +1.0%, RB rushing +0.2%. With receiving k near 0.2 that is about +1% on wide receivers.
- Reading: this season's wide-receiver gap is real so far (about 2.5 standard errors) but past
  seasons say a gap like it does not carry forward reliably. Nothing changed.

## College: a nudge from each team's recent misses against the model (Nov 18, 2026): no

Lead: the Weekly Review's PIT @ CIN read asked whether the model runs behind on some teams. A
check of every team (Project doc `claude/team-rating-bias-check-2026-11-18.md`) found nothing in
the NFL and, in college, team averages wider than luck with about a tenth of a team's last-four
average miss showing up in its next game (0.10 ± 0.03 on 2017-19, fitted on those same games).
Ryan said yes to a pre-set test. `experiments/cfb_recent_miss_test.py`, rule in its docstring;
plan `claude/plan-cfb-recent-miss-test-2026-11-18.md`.

The change: model margin + b × (home team's recent average miss − away's), model total + b ×
(home's recent average total miss + away's), b for each season fitted on the walk-forward
seasons before it. Raw model average miss, margin / total, tuning 2017-19 (2,203 games):

| Version | Tuning | Change (± paired SE) |
|---|---|---|
| Current model | 12.345 / 13.468 | |
| A last four games (three minimum) | 12.350 / 13.479 | +0.005 ± 0.020 / +0.011 ± 0.013 |
| B season to date, shrunk | 12.336 / 13.482 | −0.009 ± 0.025 / +0.014 ± 0.015 |
| C last four, each miss capped at ±21 | 12.340 / 13.481 | −0.005 ± 0.018 / +0.013 ± 0.017 |

- No version is better on both tuning measures (totals are worse in all three), so nothing is
  carried to the holdout and nothing is kept. The holdout seasons were not read.
- Reading: the carry-over is real but small, and once the coefficient has to come from earlier
  seasons instead of the same games, the gain on margins is inside the noise and totals lose.
  The ratings already move with each game; what is left over is too little to use.
- The closing line already holds it in both leagues: a team's recent misses against the model do
  not predict its next cover (NFL −0.01 ± 0.04, college 0.00 ± 0.03).
- No props check: nothing passed, so no prop number can move.

## A boosted-trees step for the college player projections (Nov 17, 2026): a trade-off, not kept

`python experiments/cfb_boosted_props_test.py` (rule in the script and the Project doc
`claude/plan-cfb-boosted-props-test-2026-11-17.md`, written before the run; private PFF data, scores only;
results in `experiments/out/cfb_boosted_props_test.json`). One candidate: the NFL's boosted last step
(`nflmodel/players_ml._model()`, settings unchanged) after the college chain, for RB carries and rushing
yards and WR/RB receptions and receiving yards, walk-forward by season. Inputs: the chain's projection
and parts, shares, team volume, game context, defense, PFF route/snap share and the kept PFF pair,
defense vs position, and role-change columns (teammates' raw shares, rank in the group, last game's
share minus the decayed share, games this season, new team). Rule: better on all 20 measures, each
holdout RMSE gain 1+ SE.

Stage 1, RMSE current → boosted (z of the paired squared-error difference; negative is better):

| Stat | Game-day tuning 2017-19 | Game-day holdout 2021-25 | Bet-time tuning | Bet-time holdout |
|---|---|---|---|---|
| Receiving yards (WR/RB) | 33.00 → 33.08 (+1.2) | 31.75 → 31.62 (**−3.5**) | 33.23 → 33.36 (+2.2) | 31.88 → 31.72 (**−4.0**) |
| Receptions (WR/RB) | 1.977 → 1.991 (+3.7) | 1.912 → 1.899 (**−5.6**) | 1.989 → 2.006 (+4.5) | 1.914 → 1.905 (**−3.9**) |
| Rushing yards (RB) | 40.19 → 40.63 (+3.8) | 38.19 → 37.76 (**−5.7**) | 40.52 → 41.05 (+4.5) | 38.13 → 37.69 (**−5.6**) |
| Carries (RB) | 5.549 → 5.559 (+0.6) | 5.300 → 5.181 (**−9.8**) | 5.585 → 5.576 (−0.6) | 5.315 → 5.190 (**−9.9**) |

Stage 2, Brier at the DK/FD main lines (receiving yards WR/RB and rushing yards RB pooled; college books
post no receptions or carries mains), boosted minus current: 2024 game-day −0.0003 ± 0.0013, bet-time
−0.0004 ± 0.0013; 2025 game-day −0.0009 ± 0.0012, bet-time −0.0011 ± 0.0013. All four lower, none
distinguishable from zero. Gap to the books: 2025 bet-time +0.0070 → +0.0058.

**Not kept under the rule:** the tuning seasons are worse on 7 of 8. Every holdout measure is better by
3.5-9.9 SE and all four line measures are lower. By season (game-day, reported after the run, not part of
the rule), the tuning loss is 2018, the first season the step can be trained (on 2017 alone): rushing
yards RMSE +1.24 in 2018, +0.03 in 2019, then −0.30 to −0.54 in every season 2021-25; receiving yards
+0.29, −0.07, then −0.09 to −0.19. 2017 has no earlier season to train on and is unchanged.

Reported, not judged:
- Role-change slice, projection 30%+ off the line: lower in all four (−0.0036 to −0.0058; 2025 bet-time
  −2.3 SE). Where a regular teammate sat out: worse in 2024, better in 2025.
- Floor rungs (game-day, NFL widths): rushing better in both seasons (2025 −0.0031, −3.2 SE); receiving
  worse in 2024 (+0.0012 ± 0.0013), flat in 2025.
- By stat at the lines: receiving lower in three of four, rushing in three of four (2024 game-day
  rushing +0.0007 ± 0.0029).

Process note: the first run trained on every row marked active, which in college includes players
expected to play who never appeared (zeros), and every projection came out lower (all 16 stage-1
measures worse). The chain's calibration trains only on players who appeared, so the step was changed to
match before any line was scored; rule and measures untouched.

Ryan's call (Nov 17, 2026): leave it off and recheck in January. The step trained on 2017-2025 is
scored on 2026 alone (the four stats' RMSE, game-day and bet-time, and Brier at the 2026 live college
main lines); it comes back as an apply candidate only if 2026 is better on all ten measures.

## Prop spread that widens after a role change (Nov 17, 2026): trade-offs in both leagues, not kept under the rule; two pieces applied, switched off Dec 4, 2026 (waiting)

**Switched off Dec 4, 2026 (decision 0.2, fix D4), now waiting.** The stat split was chosen after the results, and the NFL piece was refitted through 2026 and would have been rechecked on 2026. Off is the same refit without the term (decision 0.2): NFL, the six role-change fits in `data/prop_params.json` refitted without it on 2019 to date; college, `carries|RB` and `rush_yds|RB` in `data/cfb/prop_params.json` refitted without it on 2017-2024 with today's projections (`experiments/d4_role_change_off.py`). `rolechange.APPLIED` is empty (`rolechange.ROLE_ON` keeps the list). On the Dec 4 board: NFL receiving prop chances moved 0.45 pts on average (max 4.3), college RB rushing 0.14 (max 1.5); projections unchanged. It goes back on only if its pre-set recheck on unseen data passes the keep rule (Project doc `claude/january-recheck-clean-windows.md`); anything less keeps it off. `data/whats_live.json` lists it under `waiting`, and the shadow columns log the board with it on.

`python experiments/role_change_spread_test.py --league cfb|nfl` (rule in the script and the Project doc
`claude/plan-role-change-spread-test-2026-11-17.md`, written before the run; scores only, results in
`experiments/out/role_change_spread_test_<league>.json`). One term added to the prop distributions'
spread: u = |share in the last appearance − decayed share coming in| (carries; catches in college,
targets in the NFL), capped at 0.30, in the negative-binomial dispersion (counts) and the per-play
gamma shape (yards), for RB carries and rushing yards and WR/TE/RB receptions and receiving yards.
Projections do not change. Baseline: the same fit on the same rows with the term at zero; the saved
isotonic correction in both. Rule: better on every measure, each holdout log-likelihood gain 1+ SE.

**College (11 of 14 better; not kept)**

| Measure | Tuning 2017-19 | Holdout 2021-25 |
|---|---|---|
| Log-likelihood gain, receptions | +0.0008 (2.3 SE) | +0.0013 (3.5 SE) |
| carries | +0.0008 (2.0 SE) | +0.0013 (5.2 SE) |
| receiving yards | **−0.0003 (−1.2 SE)** | +0.0017 (5.5 SE) |
| rushing yards | +0.0021 (4.6 SE) | +0.0017 (6.4 SE) |

Brier at the DK/FD main lines (receiving and rushing yards, WR/TE/RB): 2024 **worse**, game-day +0.0003
± 0.0002 and bet-time +0.0004 ± 0.0003 (receiving yards carries it); 2025 slightly better (−0.0001 /
−0.0001). Floor rungs: 2024 −0.0002 ± 0.0002, 2025 −0.0006 ± 0.0002 (3.4 SE; gap to the books +0.0064
→ +0.0058).

**NFL (10 of 11 better in direction, receptions under the 1 SE bar; not kept)**

| Measure | Tuning 2014-18 | Holdout 2019 on |
|---|---|---|
| Log-likelihood gain, receptions | +0.0003 (1.0 SE) | +0.0001 (**0.5 SE**, under the 1 SE bar) |
| carries | +0.0029 (2.9 SE) | +0.0028 (2.7 SE) |
| receiving yards | +0.0012 (4.1 SE) | +0.0005 (2.4 SE) |
| rushing yards | +0.0035 (3.6 SE) | +0.0018 (2.2 SE) |

Main lines 2023-25: close, game-day −0.0001 ± 0.0001 (1.8 SE); pricing snapshot, bet-time −0.0001 ±
0.0001. Floor rungs 2025: **worse**, +0.0002 ± 0.0001 (rushing yards +0.0009 ± 0.0004).

Reported, not judged:
- Rows with u ≥ 0.15 (4% of college carries rows, 3% of catches; NFL 4% and under 1%): college rushing
  better (holdout 4.4 SE) and college receiving worse (−2.9 SE); NFL rushing worse on the holdout (−2.7
  SE). The term helps on average but does not reliably help the players it is aimed at.
- Fitted terms (latest holdout fit): positive on reception and carry dispersion in both leagues (wider
  after a change); the yards-shape terms vary in sign by group.
- Chances move little: average |change| at the main lines 0.7-0.9 points in college, 0.3-0.4 in the NFL;
  on rungs 0.9-1.0 and 0.5.

Process notes: (1) The first college run started the candidate's six-parameter fit cold, and the
optimizer stalled below the baseline in sample (receptions and receiving yards fit the training seasons
worse with the extra term, which a nested model cannot do at its optimum); every holdout measure came out
worse. The candidate now starts from the baseline's optimum with the term at zero, so it can only match
or beat it in sample. Rule and measures untouched. (2) The candidate's yards fit gets 900 iterations
against the baseline's 600 for the extra parameter. (3) The NFL walk-forward table starts in 2014, so the
NFL tuning seasons are 2014-18. (4) QB props are not scored (the term does not apply to them).
(5) The plan's "this week's move on the first two rungs" is reported as the average move on the scored
lines and rungs instead.

Not applied; nothing on the boards changed. A version for college rushing alone (where the log-likelihood,
the high-u rows and both seasons' rungs agree) was found on these seasons and would need 2026 to judge.

**Applied Nov 17, 2026 (Ryan's call), provisional: the two pieces that passed, by stat.** Split by
stat, NFL receiving (receptions + receiving yards, WR/TE/RB) missed only the receptions holdout bar
(+0.0001, 0.5 SE, right direction) and college rushing (RB carries + rushing yards) missed only rushing
yards at the 2025 bet-time main lines (+0.0001 ± 0.0003). Both carry the term (`nflmodel/rolechange.py`,
`rolechange.APPLIED`); college receiving and NFL rushing do not. Fits: NFL receptions and receiving yards
refitted with the term on the production table, 2019-2026 (`experiments/props_calibration.py
--role-change`; the other parameters within a little of the saved ones, the term positive on reception
counts: wider after a change); college carries and rushing yards on 2017-2024 (`experiments/cfb_propdist_test.py
--role-change`). The college refit also brings those two fits up to today's projections (the saved
college widths dated from Nov 4, 2026): of this week's average chance moves on college rushing props (0.5
points at the projection, 0.7 at 80% of it, 0.8 at 65%), about 0.3 / 0.5 / 0.6 is the term itself against
the same refit without it. NFL receiving this week: 0.3 / 0.5 / 0.6 points. Projections do not change.
Rechecked in January on 2026 alone, with the two pieces not applied (Project doc
`claude/january-recheck-additions.md`).

## Weekly Review: college shut-outs counted on the Players page (Nov 18, 2026)

Ryan's ask: count the college "no stats recorded" players properly (about 200 a week were left
out because the public data can't say whether they played). PFF's offensive snap counts (private)
now sort them: shut out (played his usual snaps, a real zero), limited, sat, or unknown. The page
adds a second scorecard with the shut-outs counted and the four totals; no player's row says
which he was (licensed data). `nflmodel/reviewplayers.py`, `review/index.html`.

Weeks 1-11, 2026: of 2,330 no-stat players, 452 were shut out, 201 limited, 987 sat, 690 unknown
(611 of those in week 1, a box-score gap). Counting the shut-outs moves the college scorecard
from 38.8% met / 50.5% reaching Typical to 37.4% / 48.7%. By position, reaching Typical: QB 51.2%
to 51.0%, RB 50.7% to 50.3%, WR 50.1% to 47.9%, **TE 50.5% to 44.2%**. Lead for a pre-set test:
college tight ends (and to a lesser degree receivers) with a 15+ yard projection are shut out
more often than the projection allows.

## College: counting shut-outs in the receiving projections (Nov 18, 2026): trade-offs, nothing applied

Lead: the college Players page with shut-outs counted (tight ends over 15 projected yards reach
Typical 44%). Cause confirmed: `players.player_rows` keeps a player-game only when he has a pass
attempt, carry or catch, so a game played without one is treated as a game missed, and every
receiving projection is "yards if he records a stat". Rule written before the run: Project doc
`claude/plan-cfb-shutout-test-2026-11-18.md`. Script `experiments/cfb_shutout_test.py`, output
`experiments/out/cfb_shutout_test.json` (scores only).

How often it happens (2021-25, on the field by PFF's snap counts, at the Players page minimums):
tight ends 19% of player-games, wide receivers 10%, backs 1%. The projections for those rows run
5.1 yards high (tight ends) and 4.2 (wide receivers) once the zeros are counted.

A: `proj x (1 - p0)`, p0 from projected receptions. B: shut-outs as zero games in the history,
chain rebuilt. Rows: on the field, a shut-out scores 0. B was chosen on tuning for both positions.

| | Tuning RMSE gd / bt | Holdout RMSE gd / bt | Bias after (holdout gd) | Brier at DK/FD lines, 2024 gd/bt, 2025 gd/bt |
|---|---|---|---|---|
| TE, B (chosen) | 22.54 to 21.96 / 22.86 to 21.99 | 22.46 to 21.97 (10 se) / 22.65 to 21.90 (15 se) | -5.07 to +0.15 | **all four worse**: +0.0004, +0.0009, +0.0025, +0.0008 (each about 1 se or less) |
| TE, A (reported) | 22.28 / 22.50 | 21.90 (13 se) / 21.96 (14 se) | -0.59 | all four better: -0.0008, -0.0016, -0.0025, -0.0050 (each about 1 se or less) |
| WR, B (chosen) | 34.55 to 34.22 / 34.78 to 34.33 | 33.40 to 33.08 (13 se) / 33.54 to 33.12 (17 se) | -4.18 to -0.79 | 2024 better (-0.0003, -0.0007), **2025 worse** (+0.0017, +0.0011; 2.4 and 1.6 se) |
| WR, A (reported) | 34.41 / 34.56 | 33.13 (14 se) / 33.21 (16 se) | -0.85 | +0.0009, -0.0001, +0.0009, +0.0007 |

- Under the rule both positions are **trade-offs** (the chosen version is better on the four
  yardage measures by 10+ standard errors and worse at the lines). Nothing applied.
- For tight ends, version A is better on all eight measures, but it was not the version chosen on
  tuning, so it is not a keep; it goes to Ryan as the trade-off worth considering.
- Props counts: 253-309 tight-end lines and 1,295-1,506 wide-receiver lines per measure; 19-23
  tight ends and 62-64 receivers a year had a line, took a snap and recorded nothing.
- Process note: the first run's B changed nothing (the chain drops rows with no attempt, carry
  or catch), which left A as the only version and showed "kept" for tight ends. B was fixed with a
  negligible reception count on the added rows and the whole test rerun; these are the rerun's numbers.
- A's curve is too flat: it predicts a 9% shut-out chance for tight ends projected for 4+ catches
  (actual 1%) and 25% at 1-1.5 (actual 31%).
- Not done from the plan's reported list: the share reaching Typical before and after.

## College: a shut-out chance in the receiving prices and Typical (Nov 18, 2026): corrected; tight ends no, wide receivers a trade-off

Follow-up to the entry above (Ryan's pick). The projection stays as it is; the odds become
`over = (1 - p0) x the model's over`. p0 by position from projected receptions (P1), or with PFF
route share, snap share and his own earlier shut-out rate added (P2). Rule written before the run:
Project doc `claude/plan-cfb-shutout-pricing-test-2026-11-18.md`. Script
`experiments/cfb_shutout_pricing_test.py`, output `experiments/out/cfb_shutout_pricing_test.json`.

**Correction (same day).** The first run of this test, and the entry first written here (#333),
were wrong. The "at his own Typical line" measure for bet-time projections included players who
appeared without being expected. The board never lists them, and 96% of them clear the Typical
the table gives them, so bet-time looked calibrated (50.5% for tight ends) when it is not. The
claim that "the prices already hold the shut-out chance" came from that error and is withdrawn.
Rows now need `active == 1`; the whole test was rerun and these are the rerun's numbers.

Reaching Typical, expected players who took the field, bet-time, shut-outs counted, by season
2017 to 2026 (11 weeks): tight ends over 15 projected yards 37, 38, 40, 41, 35, 40, 40, 38, 41, 39%;
wide receivers over 20: 44, 43, 43, 45, 42, 44% and the same since. Every season; 2026 is not
a cold run. 27-33% of those tight ends and 16-17% of the receivers record nothing.

Brier at each player's own Typical line, candidate minus current (se):

| | Tuning game-day | Tuning bet-time | Holdout game-day | Holdout bet-time | DK/FD lines 2024 gd / bt, 2025 gd / bt |
|---|---|---|---|---|---|
| TE, P1 | **+0.0027 (0.0018) worse** | -0.0154 (0.0020) | not read | not read | not read |
| TE, P2 | **+0.0020 (0.0018) worse** | -0.0170 (0.0021) | not read | not read | not read |
| WR, P2 (chosen) | -0.0004 (0.0006) | -0.0079 (0.0007) | **+0.0003 (0.0004) worse** | -0.0071 (0.0004) | -0.0001, -0.0010, **+0.0016, +0.0009** (se about 0.001) |

- Tight ends: a large gain at bet-time, but worse on the game-day table, so by the rule nothing
  went to the holdout. Wide receivers: a trade-off (bet-time much better, game-day flat, the
  lines split by year). Nothing applied.
- The game-day table knows who suited up, so it holds players the board never showed; the board
  is a bet-time product. A cleaner test would judge only what the board lists.
- At real lines the effect is small either way: players with a line average a 7% shut-out chance.

## College: the shut-out chance judged on the board's own players (Nov 18, 2026): tight ends kept (provisional, not yet applied), wide receivers a trade-off

Ryan's pick after the corrected entry above. Rule written before the run: Project doc
`claude/plan-cfb-shutout-board-test-2026-11-18.md`. Script `experiments/cfb_shutout_board_test.py`,
output `experiments/out/cfb_shutout_board_test.json` (scores only). **The yardstick was chosen after
seeing the day's earlier results**, so a keep here is weaker than usual: judged again on 2026
weeks 12+ and in January.

`over = (1 - p0) x the model's over`; p0 fitted on expected players only (P2: projected receptions,
PFF route share, snap share, his own earlier shut-out rate; chosen on tuning for both positions).
Scored: bet-time projections, expected players who took the field, TE over 15 projected yards,
WR over 20. Brier, candidate minus current (se):

| | Own Typical line, tuning 2018-19 | Own Typical line, holdout 2021-25 | DK/FD lines 2024 | DK/FD lines 2025 | Verdict |
|---|---|---|---|---|---|
| TE | -0.0186 (0.0031) | -0.0171 (0.0016), 10.9 se | -0.0028 (0.0039), 253 lines | -0.0008 (0.0039), 288 lines | **Kept, provisional** |
| WR | -0.0081 (0.0010) | -0.0070 (0.0006), 11.3 se | -0.0010 (0.0012), 1,295 lines | **+0.0019 (0.0012) worse**, 1,452 lines | Trade-off |

- Tight ends, holdout: 38.7% reached the current Typical (the model says 50%); the candidate
  says 35.5%. Typical drops from 18.9 to 11.3 yards on average, and 53% reach the new one.
  The fix also holds away from the middle (reported): at 60% of Typical the model says 62.8%,
  51.4% happened, candidate 45.3%; at 150% the model says 37.4%, 26.3% happened, candidate 26.0%.
- Predicted against actual shut-out rate for tight ends by projected catches: up to 1.5: 56% / 65%;
  1.5-2: 43% / 44%; 2-3: 23% / 22%; 3-4: 9% / 8%; 4+: 4% / 2%.
- The two real-line gains for tight ends are each well under 1 standard error; the rule only asks
  that they not be worse.
- 2026 weeks 1-11 (already seen): tight ends -0.0179 (0.0040), wide receivers -0.0096 (0.0016).
- **Not applied.** Applying it changes college tight-end odds and Typical on the board, Props and
  Parlays pages: plan and before/after sample to Ryan first.

## NFL: air yards, WOPR and interception luck, from the "Hidden Stats" betting guide (Nov 18, 2026): nothing kept

Ryan shared ilovefootballseason.com's advanced-metrics guide and said yes to pre-set tests of the
three ideas in it the board had not tested. Rule written before the run: Project doc
`claude/plan-air-yards-wopr-twp-tests-2026-11-18.md`. Scripts `experiments/air_yards_wopr_test.py`
(tests 1 and 2) and `experiments/twp_int_luck_test.py` (test 3), outputs in `experiments/out/`
(scores only, never PFF rows). The board's full pipeline, game-day and bet-time; tuning 2014-18
(2015-18 where PFF is an input), holdout 2019-25; DK/FD lines 2023-25. Candidate minus current
(paired se); negative is better.

**1. Unrealized air yards in receiving yards (WR, TE).** A: the share of his air yards that went
uncaught (decayed, shrunk by 300 air yards). B: the article's last-3-games (air yards − receiving
yards) ÷ air yards. In the receiving-yards calibration and the boosted step.

| | Tuning game-day | Tuning bet-time | Holdout game-day | Holdout bet-time | Lines, close | Lines, pricing |
|---|---|---|---|---|---|---|
| Current (RMSE / Brier) | 31.511 | 31.519 | 29.698 | 29.750 | 0.25705 | 0.25590 |
| A (chosen) | −0.002 (0.034) | −0.007 (0.040) | **+0.010 (0.022)** | **+0.031 (0.023)** | **+0.00021 (0.00027)** | **+0.00004 (0.00039)** |
| B | **+0.000 (0.031)** | −0.025 (0.035) | not read | not read | not read | not read |

Better on 2 of 6, and those two by a twentieth of a standard error. Not kept. Reported: the
"buy-low" fifth (highest uncaught share, 3,995 player-games 2019-25) finished +0.3 ± 0.4 yards
against the current projection, the rest +0.1 ± 0.2. No bounce-back the projection is missing.
Their receiving-TD rate was 16.3% against the board's 15.1% (the rest: 21.2% against 18.6%), so
no extra touchdown signal either.

**2. Air-yards share / WOPR in receptions and receiving yards (WR, TE, RB).** A: air-yards share
minus target share. B: WOPR (1.5 × target share + 0.7 × air-yards share) against the position
average. In both calibrations and the boosted step.

| Tuning | Rec yards game-day | Rec yards bet-time | Receptions game-day | Receptions bet-time |
|---|---|---|---|---|
| Current RMSE | 28.918 | 28.918 | 2.0597 | 2.0664 |
| A | −0.006 (0.028) | **+0.024 (0.029)** | **+0.00001 (0.0016)** | −0.0027 (0.0017) |
| B | −0.035 (0.028) | **+0.021 (0.031)** | **+0.0016 (0.0018)** | −0.0010 (0.0018) |

Neither version is better on every tuning measure, so nothing went to the holdout or the lines.
Not kept. Target share already carries what WOPR says about the average game.

Reported, and the one lead here: among WR/TE projected 25+ yards who played (2019-25, game-day),
split into thirds by WOPR within the same projection band:

| WOPR third | Player-games | Projected | Actual | Cleared 80% of projection | Cleared 60% |
|---|---|---|---|---|---|
| Low | 4,267 | 46.8 | 45.2 | 52.8% | 64.4% |
| Middle | 4,260 | 47.2 | 47.7 | 54.9% | 67.6% |
| High | 4,260 | 47.8 | 49.9 | 56.8% | 68.3% |

High minus low: +4.1 ± 1.1 points at 80% of the projection, +4.0 ± 1.0 at 60%. This is a
look at the holdout that the rule did not judge, on the game-day table, with 80% and 60% of the
projection standing in for Typical and a floor rung. The spread is not tighter for the high third
(sd of actual ÷ projection 0.78 against 0.75): the gap is in the middle of the distribution, not
a steadier floor. A pre-set test on the floor rungs and Typical would be its own plan.

**3a. Turnover-worthy plays in the quarterback's interceptions projection.** His PFF
turnover-worthy plays per dropback (decayed, shrunk by 200 dropbacks, against the league's 3.8%)
in the interceptions calibration. Projected starters who started, 10+ projected attempts. No
interception lines in the history (93 in the 2026 live log), so the price measure is the Brier of
the chance of 1+ interception (Poisson on the projection).

| | Tuning 2015-18 | Holdout 2019-25 |
|---|---|---|
| RMSE game-day (0.9206 / 0.8761) | −0.0020 (0.0007) | −0.0010 (0.0011), 0.95 se |
| RMSE bet-time (0.9174 / 0.8723) | −0.0022 (0.0009) | −0.0008 (0.0012), 0.68 se |
| Brier, 1+ interception (0.2505 / 0.2502) | −0.0011 (0.0003) | **+0.00001 (0.0005)** |

Better on 5 of 6, the holdout gains under 1 standard error and the holdout Brier flat. Not kept;
the closest of the three, and a January-recheck candidate if Ryan wants it.

**3b. Interception luck in the game model.** Quarterback side: (interceptions − league rate ×
turnover-worthy plays) per dropback for the game's starter. Defense side: (interceptions − league
rate × (interceptions + dropped interceptions)) per opponent dropback. Decayed, shrunk by 200
dropbacks (set before the run; the plan had no shrink), added to the production margin and total
models. Average miss, tuning 2015-18 (1,068 games):

| | Margin (9.841) | Total (10.693) |
|---|---|---|
| A, QB side | **+0.052 (0.029)** | −0.006 (0.014) |
| B, QB side + defense | **+0.051 (0.029)** | −0.009 (0.017) |

Margin worse in both, so nothing went to the holdout. Not kept. The plan doc said turnover-free
ratings had been rejected; that was wrong: they were applied to the margin model on Nov 4
(`d_pnt`, `d_rnt`), so the margin already ignores interceptions, which fits this result.
Reported, "fade the lucky team": against the closing spread 2015-25, the luckiest fifth of
team-games went 583-599 (49.3%), the unluckiest fifth 583-599 (49.3%), everyone else 1787-1755
(50.5%). Nothing to bet.

## NFL: receivers whose WOPR is high for their projection (Nov 18, 2026): 14 of 15, a trade-off; applied provisionally (Ryan's call)

Follow-up to the WOPR side table above, Ryan's yes. Rule written before the run: Project doc
`claude/plan-wopr-standing-test-2026-11-18.md`. Script `experiments/wopr_standing_test.py`, output
`experiments/out/wopr_standing_test.json`. **The 2019-25 holdout had already been read for this
idea** (the side table), so 2026 weeks 1-10 are the unseen check.

After the final receiving-yards projection, WR and TE: `new = proj × (1 + b × z)`. z is how far his
WOPR sits above or below the usual WOPR for his projection (a line fitted by position on earlier
seasons, in spreads, held to ±2.5); b is one number fitted on earlier seasons (0.09-0.10 in 2016-18,
falling to 0.05 game-day / 0.06 bet-time by 2026). Version A (10+ projected yards) was chosen on
tuning over B (25+). It moves a projection 2.1 yards on average, 5.3 at the 90th percentile.
WR/TE who played, projected 10+ yards; candidate minus current (paired se):

| Measure | Game-day | Bet-time |
|---|---|---|
| RMSE, tuning 2014-18 (30.87 / 30.95) | −0.074 (0.034) | −0.100 (0.035) |
| Brier at own Typical line, tuning | −0.0004 (0.0003) | −0.0006 (0.0003) |
| RMSE, holdout 2019-25 (29.23 / 29.30) | −0.021 (0.026), **0.8 se** | −0.052 (0.029), 1.8 se |
| Brier at own Typical line, holdout | −0.0002 (0.0002) | −0.0005 (0.0002) |
| DK/FD main lines 2023-25 (close / pricing snapshot) | **+0.00003 (0.00037)** | −0.0007 (0.0006) |
| Floor rungs 65-95%, 2025, pricing snapshot | | −0.0003 (0.0005) |
| RMSE, 2026 weeks 1-10 (30.01 / 30.13) | −0.058 (0.069) | −0.141 (0.074), 1.9 se |
| Brier at own Typical line, 2026 weeks 1-10 | −0.0004 (0.0005) | −0.0006 (0.0006) |

Better on 14 of 15. The miss is the closing lines with game-day projections (flat), and the
game-day holdout RMSE gain is under 1 standard error, so it is not kept by the rule: a trade-off
for Ryan. Every bet-time measure is better, and all four 2026 measures are. The books still read
the rungs far better than the model (0.1581 against 0.1646 after the change).

The side table again, with the real Typical line (WR/TE projected 25+ yards, thirds by WOPR within
the same projection band), high third minus low third:

| | Actual minus projected | Reached Typical | Cleared 60% of projection |
|---|---|---|---|
| Game-day 2014-18 | +8.4 ± 1.0 yards | +8.5 ± 1.4 pts (56.5% v 47.9%) | +7.2 ± 1.4 |
| Bet-time 2014-18 | +9.2 ± 1.0 | +8.9 ± 1.4 (56.7% v 47.8%) | +8.7 ± 1.4 |
| Game-day 2019-25 (the lead) | +3.7 ± 0.7 | +3.5 ± 1.1 (54.1% v 50.6%) | +4.0 ± 1.0 |
| Bet-time 2019-25 | +4.2 ± 0.7 | +4.6 ± 1.1 (54.1% v 49.5%) | +4.6 ± 1.0 |
| Bet-time 2026 weeks 1-10 | +5.8 ± 2.7 | +2.2 ± 4.0 (51.9% v 49.7%) | +5.0 ± 3.8 |

The gap shows in every period and has narrowed since 2019. Typical's Brier was scored on 2015 on
(the prop model has too little history to fit before then).

*Applied Nov 18, 2026 (Ryan's call), provisional:* `nflmodel/woprstanding.py`, called from
`pipeline.run` after the boosted and Questionable steps and before defense-vs-position (wide
receivers on the New projections, tight ends on the current ones). Constants in
`data/wopr_standing.json` (`--write-constants`): b 0.0523 and the WOPR-on-projection lines, fitted
on game-day projections 2014-2025. That is the game-day b; the bet-time measures above used the
bet-time fit (0.063), so the board's nudge is a little smaller than the one scored at bet time.
The module reproduces the test's 2026 game-day candidate to 0.002 yards. On the week 11 slate
(147 WR/TE, before defense-vs-position) it moves a projection 1.5 yards on average, 3.9 at the
90th percentile, from −3.9 to +6.9. Typical, prop chances and Parlays legs follow the projection.
January recheck: Project doc `claude/january-recheck-additions.md`.

## NFL floor rungs: where the model loses to the books (Nov 18, 2026): a diagnosis, no leads, nothing changed

Plan written before the run: Project doc `claude/plan-floor-rung-diagnosis-2026-11-18.md`. Script
`experiments/floor_rung_diagnosis.py`, output `experiments/out/floor_rung_diagnosis.json`. Rungs the
books read at 65-95% (`parlays.RUNG_CAL`), over only. 2025: 14,298 rungs in 272 games, pricing
snapshot, bet-time projections. Check: the 2026 live log, 1,964 graded rungs in 43 games; the log
starts in week 8, so the check is weeks 8-10, not the 1-10 the plan named.

**The gap is about two-thirds calibration, one-third sorting.** 2025 Brier 0.1678 model, 0.1619 books
(+0.0059 ± 0.0013). Calibration miss 0.0040 model against 0.0000 books; sorting 0.0045 against 0.0063.
The model reads these rungs too low: it says 75.1%, 78.6% cleared, the books said 78.7% (2026: 72.8%,
79.3%, 78.6%). Rushing is the worst (70.3% said, 77.8% cleared), receiving next (75.3%, 78.9%);
passing is slightly high (80.4%, 78.8%). Re-reading the model's rung chance (isotonic, fitted on
2025 weeks 1-9) removes about half the gap out of sample: +0.0078 to +0.0045 ± 0.0013 on 2025 weeks
10-18, +0.0084 to +0.0034 ± 0.0022 on 2026. The rest is the books sorting rungs better.

**When they disagree, the books are right.**

| | Rungs (2025) | Model said | Books said | Cleared | 2026: model / books / cleared |
|---|---|---|---|---|---|
| Model 5+ points above | 1,539 | 80.7% | 72.9% | 74.7% | 82.8 / 74.2 / 73.5 (102) |
| Within 5 | 7,642 | 79.0% | 79.2% | 79.7% | 77.8 / 78.6 / 80.3 (920) |
| Model 5+ below | 5,117 | 67.6% | 79.6% | 78.0% | 66.8 / 79.0 / 79.0 (942) |

Betting the rungs the model calls 5+ points safer, at the better DK/FD price: −5.9% ± 2.4% a leg
on 2025 (1,308 bets; price closing line value +1.1% ± 0.2%), −8.3% ± 7.7% on 2026 (102). Every
floor rung: −6.8% ± 0.9% and −6.1% ± 2.4%. Three average legs with a 25% boost: about −4% (model's
picks) and −8% (any), legs treated as independent.

**The ten cuts: no cell met the lead bar.** Model minus books, 2025 (2026 in brackets):
passing +0.0003 (−0.0055 ± 0.011), receiving +0.0067 (+0.0121), rushing +0.0091 (+0.0151); QB −0.0003,
RB +0.0105, WR +0.0069, TE +0.0067; projection low / middle / high third +0.0131 / +0.0032 / +0.0014;
rung under 50% of the main line +0.0087, 50-70% +0.0055, 70-90% +0.0008; books' reading 65-75% +0.0051,
75-85% +0.0056, 85-95% +0.0074; listed on the injury report +0.0037, not listed +0.0060; role changed
+0.0165, steady +0.0037; favourite by 7+ +0.0047, within 7 +0.0058, underdog by 7+ +0.0083; total above
44.5 +0.0051, at or below +0.0072; weeks 1-6 +0.0045, 7-12 +0.0068, 13-18 +0.0064. Quarterbacks were
the one cell to meet the 2025 bar (model level with the books); on 2026 their rungs cleared 73.9%
against the books' 77.4%, so not a lead. The model is level with the books on passing rungs and on
rungs within 30% of the main line, and behind everywhere else.

**Seen along the way, about the books' reading and not the model (outside the plan's lead rule; the
returns below were added after seeing the cuts):**

| Cell | 2025 cleared v books said | Return a leg | 2026 weeks 8-10 | Return a leg |
|---|---|---|---|---|
| Team projected to lose by 7+ | 73.3% v 78.4% (1,499) | −13.1% ± 2.8% | 69.0% v 77.9% (216) | −18.2% ± 7.4% |
| Team projected to win by 7+ | 80.5% v 78.8% (2,195) | −4.6% ± 2.3% | 81.6% v 78.4% (299) | −3.4% ± 5.0% |
| Role changed (`rolechange` 0.10+) | 84.5% v 79.3% (2,470) | −0.1% ± 1.5% | 81.8% v 79.5% (324) | −4.0% ± 4.0% |
| Role steady | 77.3% v 78.5% (11,828) | −8.0% ± 1.1% | 78.8% v 78.4% (1,640) | −6.5% ± 2.7% |

Margin and total here are the model's game projection, not the market's. On 2026 the role-change
gap held for receiving rungs (88.9% v 79.2%, 126) and not for rushing (77.3% v 79.7%, 198). None of
these is profitable; the underdog cell is a rung to avoid, the role-change cell the nearest to
break-even. Each would need its own pre-set test on week 11 on before it means anything.

## The ChatGPT review's follow-ups (Nov 19, 2026): the college big-underdog quarterback term applied, nothing else kept

Ryan shared a ChatGPT review done on copies of the repos. Its findings were re-run here under pre-set
rules (Project docs `claude/plan-book-self-consistency-test-2026-11-19.md`,
`claude/plan-cross-book-props-test-2026-11-19.md`, `claude/plan-chatgpt-player-changes-test-2026-11-19.md`;
results `claude/book-consistency-tests-results-2026-11-19.md`,
`claude/chatgpt-player-changes-test-results-2026-11-19.md`). Its code was not seen.

**College quarterbacks on teams projected to lose by more than 7: a trade-off, 7 of 8**
(`experiments/chatgpt_player_changes_test.py`). Term: passing yards minus b x (projected losing margin
beyond 7), b fitted on earlier seasons (2.8 to 3.6 yards a point; 2.87 for 2026). Starters, all rows:
RMSE 92.90 to 91.45 / 92.74 to 91.32 on tuning (game-day / bet-time), 88.30 to 86.47 (8.3 se) / 87.83 to
86.15 (7.8 se) on the holdout. On the affected rows the projections ran 30 yards high (holdout bias
−30.6 to −4.3). Brier at DK/FD passing lines: better in 2024 (−0.0018, −0.0020) and level in 2025
(−0.00001, **+0.00005**, each well inside 0.003 se). The same term for favourites did nothing, as the
review found. 2026 so far, affected rows: RMSE 89.9 to 83.0. **Applied provisionally on Ryan's call
(Nov 19, 2026)** with the slope frozen at 2.871 from the 2026 season (`players.underdog_qb`,
`data/cfb/qb_underdog.json`); by size of margin the term holds (2021-25 bias after it: −13.8 at 7-12 points,
−3.9, +2.0, +17.1 and −0.3 at 27+). Rechecked in January on college games after Nov 19, 2026 only (its clean
window; Project doc `claude/january-recheck-clean-windows.md`): the rows behind the Nov 19 call were read.

**College TE / WR pull-down above 15 / 20 yards: not kept (6 of 8 and 5 of 8).** Fitted as the average
miss, the constant is about half a yard: the projections are not high on players who record a stat.
The review's 2.3 to 2.5 yards and its better "average error" come from receiving yards being skewed:
moving a forecast towards the middle outcome (5.3 to 6.0 yards lower for tight ends, 7.3 to 8.3 for
receivers) improves the average miss and worsens RMSE by 7 to 15 se. The boards already show that
number as Typical.

**The review's blended second estimate** is a pull towards the book's line, not a projection change; the
college main-line nudge already does this in chance terms. Not tested.

**The book against itself, and one book against the other (NFL, no model):** neither is a strategy
(`experiments/book_self_consistency_test.py`, `experiments/cross_book_props_test.py`). A quarterback's
passing line against his receivers' lines at the same book carries no information (Brier changes inside
1 se, passing worse on the 2025 holdout). One book's main line priced off the other's: +0.7% ± 8.5%
(2023-24) and +7.7% ± 9.6% (2025) at the pricing snapshot with closing line value −0.8% and −0.3%; with
the previous seasons' lean, −13.9% and −7.5%. The review's replay (+6.0%, +14.8%) was not reproduced.
Rungs priced off the other book: −29% on 2025, almost all long shots where the curve's tail is too fat;
the one-bet-per-player rule crowded out the low rungs (25 picks), which would need their own test.

**The college zero-catch gap the review found:** 620 targeted, no-catch player-games are missing from
the 2026 archive, all of them players the board had not projected (`cfbmodel/archive.BOX` has no
`targets`, so `nflmodel/archive.box_actuals` never sees the target). No projection score or prop grade
is affected. Not fixed yet.

## NFL: an underdog term in the yardage projections (Nov 19, 2026): passing a trade-off (4 of 6), nothing applied

Leads: the college big-underdog quarterback term the same day, and the floor-rung diagnosis's cell (rungs
on teams projected to lose by 7+ clearing under the books' prices). Rule written first (Project doc
`claude/plan-nfl-underdog-term-test-2026-11-19.md`); `experiments/nfl_underdog_term_test.py`. Term:
projection minus b x (projected losing margin beyond T), b fitted on earlier seasons; T = 7, 3 or 0.

**Passing yards: a trade-off, better on 4 of 6, worse at the lines.** All three versions were better on
tuning; T = 0 was chosen (about 2.9 yards a point). RMSE 87.95 to 87.55 / 89.15 to 88.33 on 2014-18
(game-day / bet-time) and 88.30 to 86.97 (6.3 SE) / 86.24 to 85.25 (4.3 SE) on 2019-25. Underdog
quarterbacks ran 21.6 yards high on the holdout (6.4 after). **Brier at the 2023-25 DK/FD lines was
worse both ways: +0.0042 ± 0.0018 at the close and +0.0039 ± 0.0019 at the pricing snapshot.** The
average over every quarterback row includes early exits and benchings; against a posted line the lower
number called the side worse. Not applied.

**Rushing and receiving yards: nothing.** No version was better on both tuning measures; the projections
are level for underdogs (rushing +1.1 to −0.3 yards by margin, receiving +0.6 to −1.2). The rung
diagnosis's underdog cell is therefore about the books' rung prices, not about these projections.

## College: outside computer ratings as an input to the margin model (Nov 20, 2026): not kept; worse on the holdout

Lead: public college models on GitHub that feed ESPN FPI and other ratings into their spread model.
Rule written first (Project doc `claude/plan-cfb-outside-ratings-test-2026-11-20.md`);
`experiments/cfb_outside_ratings_test.py`, committed before its first run (dd66a74). Data: The
Prediction Tracker's season files, 2015-2026, fetched by the Outside ratings Action into
`data/cfb/outside/` (data checks: `claude/cfb-outside-ratings-step0-data-checks-2026-11-20.md`).
**Run conditionally** (Ryan's choice): the check that the source does not revise predictions after
games could not be done before the run. A revision leak would flatter the idea, and it lost anyway.

The change: one new input in the market-residual margin fit, the outside prediction minus the closing
spread. A = the file's average of all systems; B = the 23 systems present every season (FPI, Sagarin,
Massey and others); C = A plus a separate weight for weeks 1-4.

**Tuning 2017-19 (2,206 games):** every version moved the average miss by under 0.006 points, all inside
one standard error. A was better on 4 of 6 measures, B on 5, C on all 6 (miss 12.174 to 12.169; side of
the closing line 53.1% to 53.4%; bet-time miss 12.169 to 12.163), so C went to the holdout.

**Holdout 2021-25 (3,755 games), version C: worse on 5 of 6.** Average miss 12.087 to 12.098
(+0.011 ± 0.007); side of the closing line 52.9% to 51.7% on 3,732; bet-time miss 12.113 to 12.127
(+0.014 ± 0.006), bet-time side 52.4% to 51.1%. Only the RMS miss was better (15.266 to 15.262).
Weeks 1-4, where the extra weight was aimed, were the worst part: miss +0.054 ± 0.020, side 52.0% to
49.1%. The early-season weight flipped sign across seasons (+0.29 in the 2019 fit, −0.18 in 2026),
which is what fitting noise looks like.

**2026 so far (634 games):** miss 11.732 to 11.744 (+0.013 ± 0.014), side 51.7% to 53.0%.

By the rule this is a trade-off on the count (7 of 12) and it fails where it matters: the holdout miss
is worse by more than one standard error. Not applied. The fitted weight on the outside gap is small
and positive (0.07 to 0.18), so the public ratings carry a little signal the line has not fully
absorbed, but not enough to survive out of sample at this model's size. Measures: the plan's text named
four kinds while saying twelve; the script used the stricter twelve (miss, RMS, side on both frames).

## A batch run while Ryan was away (Nov 20, 2026): nothing kept

Plan with every rule, written before any run: Project doc `claude/plan-batch-tests-2026-11-20.md`; scripts
committed (817cb1f) before any ran. The college tests are in CFB_FEATURES.md under the same heading.
Dropped before testing: a win-total preseason prior (the free nflverse win-totals file stops at 2020, so
the holdout would have two seasons) and a draft-position quarterback prior (test 6 above, October).

### T3 and T3b. A market weight from recent accuracy, nfelo's idea: better on tuning, worse on the holdout

`experiments/recent_accuracy_weight_test.py`: board number + c × (raw model − line) × the two teams'
recent edge over the line (last 4 or 8 games; or its sign), c fitted on earlier seasons. On 2014-18 all
three versions cut the average miss by about 0.019 (± 0.009 to 0.010) and the RMS miss, **but the rule as
written could not be passed**: the term never moves a number across the line (0 sides changed of 1,244),
and the rule needed a strictly better side win rate. That was a flaw in my rule. A corrected rule (miss
and RMS better, side not worse) was written before the holdout was opened (Project doc
`claude/plan-batch-tests-addendum-t3b-2026-11-20.md`; `experiments/nfl_recent_accuracy_followup.py`).

Under it version B (last 8 games) was chosen and on 2019-25 it was **worse on both**: average miss 9.835
to 9.841 (+0.006 ± 0.008), RMS 12.710 to 12.715, 2 sides changed of 1,749. Not kept. The fitted c was
negative every season (−0.05 to −0.25), the opposite of nfelo's direction: a recent run of the model
beating the line for two teams says to trust its next disagreement less, which is regression to the
mean, and it did not hold out of sample either.

### T5. Does a bigger gap win more? (`experiments/gap_size_diagnostic.py`): not on the holdout

| Board number off the closing spread by | 2014-18 | 2019-25 | 2026 so far |
|---|---|---|---|
| under 0.5 | 175-175, 50.0% | 424-366, 53.7% | 38-41 |
| 0.5 to 1 | 180-155, 53.7% | 248-236, 51.2% | 31-21 |
| 1 to 2 | 198-155, 56.1% | 186-181, 50.7% | 7-7 |
| 2 or more | 116-90, 56.3% | 58-50, 53.7% | none |

On the tuning seasons the win rate climbs with the gap; on the holdout it is flat (the smallest and
largest buckets tie at 53.7%). The gap does not rank NFL sides out of sample.

### T4. Player projections in four situations (`experiments/nfl_player_situations_test.py`): nothing kept; one lead, and it is the final week, not division games

Ryan's Weekly Review ideas (Nov 18), each as a term after the board's final projection, twelve cells
(four situations by passing, rushing and receiving yards). Run-time change, no rule change: the two
price measures (Brier at the DK/FD lines, about ten minutes a cell) were computed only for cells still
able to pass, that is better on all four RMSE measures.

| Situation | Passing yards | Rushing yards | Receiving yards |
|---|---|---|---|
| S1 First game back after missing one | not better on tuning (29 rows) | tuning better, holdout worse (+0.022 ± 0.013) | not better on tuning |
| S2 Last game's miss carries over | tuning worse (+0.10 ± 0.03) | tuning better (−0.13), holdout worse (+0.020 ± 0.033) | tuning better, holdout flat (+0.0001) |
| S3 Division game | **trade-off, 4 of 6** | not better on tuning | not better on tuning |
| S4 Facing a former team | too few rows (13) | too few (57) | not better on tuning (157 rows) |

Eleven cells stop on tuning or the holdout. Nothing is kept.

**S3, passing yards.** Better on all four RMSE measures and strongly on the holdout (88.30 to 87.60
game-day, −0.70 ± 0.16; 86.24 to 85.64 bet-time, −0.60 ± 0.16), with a steady fitted cut of about 7% of
the projection. **Worse at the lines:** Brier +0.0022 ± 0.0014 at the DK/FD close and +0.0012 ± 0.0014
at the pricing snapshot. Not applied.

Why, looked at afterwards (exploratory): it is not a division effect. Since 2010 every final-week game
is a division game, and that is where the miss sits.

| Quarterback rows, actual minus projection | 2014-18 | 2019-25 |
|---|---|---|
| Division games, final week | −30.4 ± 7.5 (160) | −40.2 ± 6.3 (224) |
| Division games, other weeks | −12.2 ± 3.1 (808) | −16.1 ± 2.6 (1,124) |
| Non-division games | −10.1 ± 2.1 (1,632) | −13.8 ± 1.8 (2,414) |

In the final week, starters rest or leave early and the projection does not know it; in every other
week division games are within two or three yards of the rest. A flat cut on all division games fixes
the average and mis-prices the ordinary ones, which is why it is better on RMSE and worse against the
books, who already price the final week. The lead is a **final-week term** (or better, a "nothing to
play for" flag). Both periods have now been seen for it, so it cannot be tested fairly on them: its
honest test is the 2026 final week (Jan 3, 2027), named now on the January list. The general −10 to
−14 yards on quarterback rows is the known gap between an average that includes early exits and a
typical game (the "Typical" number).

The other three situations: a player's first game back, his last game's miss and a former opponent add
nothing the projection lacks. The fitted signs were what a fan would guess (first game back −5% for
receivers, a small positive carry-over of last week's miss for runners), and none survived out of
sample.

## NFL: goal-line zones, tracking stats and cap-weighted injuries (Nov 22, 2026): nothing kept

Ryan asked which stats were not being tracked and said to test three. Rule written before the run:
Project doc `claude/plan-three-untracked-stats-tests-2026-11-22.md`. Scripts
`experiments/goal_line_zones_test.py`, `experiments/tracking_stats_test.py` and
`experiments/cap_injuries_test.py`, outputs in `experiments/out/` (scores only). Candidate minus
current, paired standard error in brackets; negative is better. Nothing on the boards changed.

**1. Finer goal-line zones in the touchdown projections: not kept, 6 of 10.** The projections already
share touchdowns out by red-zone targets, red-zone carries and carries inside the 5. Tested: end-zone
targets added to the receiving share (A), league touchdown rates by zone for targets and carries (B),
and B's rushing half alone (C). On tuning 2014-18 A was better on every measure it changes (anytime-TD
Brier −0.00022 (0.00013) game-day, −0.00016 (0.00010) bet-time; receiving-TD RMSE −0.0010 and −0.0009).
B was better still on receiving (anytime Brier −0.00078 game-day) but its rushing half made rushing-TD
RMSE worse (+0.0001), and C was worse on all, so the carry zones add nothing to the inside-the-5 rule.
A on the holdout 2019-25: anytime-TD Brier **+0.00016 (0.00011)** game-day and **+0.00019 (0.00010)**
bet-time, receiving-TD RMSE −0.0001 and −0.0002 (both under 1 SE). Against the 2025 DraftKings/FanDuel
anytime-TD prices: **+0.00022 (0.00022)** at the close and **+0.00024 (0.00021)** at the pricing
snapshot (books 0.1156 and 0.1105 against the board's 0.1182 and 0.1120). Reported: the weekly top-15
list, 2019-25, 1,026 of 2,280 scored now and 1,033 with A; 2026 so far 88 of 165 either way.

**2. Tracking stats (Next Gen Stats) in the player projections: not kept, nothing reached the holdout.**
2a, RB rushing yards, tuning 2019-21: rush yards over expected (A) +0.084 (0.079) game-day and +0.045
bet-time; with the 8-in-the-box share added (B) +0.012 game-day, −0.094 bet-time. 2b, WR/TE receiving
yards, tuning 2017-18: separation (A) +0.015 game-day, −0.018 bet-time; with yards after catch over
expected (B) +0.017 and +0.055. No version was better on both tuning measures. The inputs exist for
64% of RB and 71% of WR/TE player-games (the weekly files need 10 carries or 5 targets).

**3. Cap-weighted non-QB injuries in the game model: not kept, nothing reached the holdout.**
`injuries.py`'s core players and its definition of unavailable, each player weighted by his contract's
share of the cap (93% matched), as a change against the team's last four games. Tuning 2014-18, margin
miss: one number (A) **+0.048 (0.024)**, offense and defense apart (B) +0.056 (0.032), A in place of
`d_chg_ol` (C) +0.054 (0.026); total miss +0.015 (0.024) in all three. Worse on both, so the Friday
check and the props check were not run.

Test 1 and test 3 were run twice with identical output; test 2 once (about 70 minutes).

## NFL: new absences only, and injury news the line ignores (Nov 26, 2026): nothing kept

Lead: on the Nov 26 board the model had Buffalo by 6.2 over Kansas City against a line of 2.5, with 2.6
points from `d_depth1_out` (two more Chiefs skill starters out). One had been out since Week 10; the
other was a fullback at 1% of the snaps. Rule written first: Project doc
`claude/plan-injury-news-tests-2026-11-26.md` (amended once, before any scoring run, to add version D).
Scripts `experiments/new_absences_test.py`, `market_shrug_test.py`; scores in `experiments/out/`.
Tuning 2014-18, holdout 2019-25. Six measures each: raw margin miss, board margin miss and the Brier
of the cover chance at the closing spread, on both periods. Candidate minus current, paired standard
error in brackets; negative is better. Nothing on the boards changed.

**1. Count only new absences: not kept, 3 of 6 (worse on the whole holdout).** Of the 2,471 starters
counted out in 2014-25, 35.7% had also missed the team's previous game and 15.5% averaged under 40% of
the snaps (98% of fullbacks, 30% of running backs). Versions, each in place of `d_depth1_out`: a
starter counts only if he had a snap in the team's previous game (A); the count minus the team's
average over its previous four games (B); new and continuing absences as two inputs (C); only
starters at 40%+ of the snaps (D). Tuning (1,335 games), raw / board / Brier: A +0.014 (0.021) /
+0.004 (0.012) / +0.00016 (0.00037); B +0.033 (0.042) / +0.028 (0.023) / +0.00088 (0.00069); C −0.001
(0.007) / +0.002 (0.007) / +0.00014 (0.00020); D −0.023 (0.020) / −0.003 (0.011) / −0.00016 (0.00033).
Only D was better on all three, so D went to the holdout (1,960 games): raw **+0.010 (0.008)**, board
**+0.0068 (0.0032)**, Brier **+0.00019 (0.00010)**. Reported, 2026 through Week 11 (164 games): +0.040
(0.024), +0.011 (0.007), +0.00028 (0.00022). The plain count stays: the starters the team has already
been without, and the low-snap ones, carry information on the seasons that count.

**2. The market shrug: not kept, nothing reached the holdout.** News points = the season's weight on
`d_depth1_out` times the starters out on this week's report whose roster status the week before had
them available; a news game has 1.0+ either way and an opener. Tuning: 365 news games of 1,204 with an
opener; 184 shrugs (the line moved zero or away from the news between opener and close), 181 followed.
Versions on news games: drop the news points on a shrug (A) +0.071 (0.062) / +0.057 (0.031) / +0.00144
(0.00097); cap them at the line's move (B) +0.043 (0.069) / +0.046 (0.035) / +0.00113 (0.00107); halve
them on a shrug (C) +0.029 (0.031) / +0.025 (0.015) / +0.00064 (0.00047). Worse on every measure in
every version. Part 1 points the other way from the idea: in shrug games the final margin beat the
closing line toward the news by 3.1 (1.05) points; in followed games −0.3 (0.97). As a record against
the close (`market_shrug_record.py`, added after the run, tuning only): news side 104-78-2 on a shrug
(72-46-1 where the line moved away, 32-32-1 where it did not move), 78-94-9 where the line followed.
A lead found on the tuning seasons, not a result: the holdout was not read, so it can still be tested
with a rule written first. (Read on Dec 23, 2026: a trade-off, 4 of 5; see "The market shrug lead on its
holdout".)

Both tests were run twice with identical output. No error was found in a judged measure.

## The Nov 29, 2026 backfills (5M plan; Ryan's 2.5M cap)

Pulled: Pinnacle/DK/FD game lines for NFL 2020-2022 and 2026 and college 2021-2023 and 2026; NFL props 2023-2024 receptions, rush attempts, anytime TD and the three yardage ladders; college props 2023. Rules written before the data was read: Project doc `claude/plan-5m-backfill-tests-2026-11-29.md`; results: `claude/backfill-5m-results-2026-11-29.md`. Nothing on the boards changed.

- **NFL totals 3+ off the opener at Pinnacle's price, 2020-2022 (unseen):** 145 bets, 79-60, +9.9% ± 7.9%, closing line value +3.6% ± 1.0% against Pinnacle's close (+1.09 points). With 2023-2025 (127 bets, CLV +1.4% ± 0.7%) it is the one NFL rule that beats the sharp close on six seasons. Spreads 2+: +5.1% ± 6.5%, CLV −0.6% ± 0.7%.
- **NFL price tier at the Monday open, 2020-2022:** 62 bets, −5.8% ± 12.7%, CLV +3.0% ± 1.1%.
- **College weeks 5+ opener spreads at Pinnacle's price, 2021-2023 + 2026** (`experiments/out/cfb_opener_split_2021_23_26.json`): 2+ off 547-475, +2.8% ± 2.9%; 3+ off 376-322, +3.5% ± 3.6%; weeks 1-4 −10.7% and −13.2%. Holds under the Nov 20 reading: a lead for January and the 2027 prediction. College totals 3+ off the opener: −4.4% ± 3.2% on these seasons.
- **Frozen rung re-reading map (Nov 18) on 2023 and 2024 rungs** (`experiments/backfill_5m/rung_rescore_2023_24.json`): Brier better than the raw model chance by 0.0046 ± 0.0024 (2023, 1,903 rungs) and 0.0080 ± 0.0014 (2024, 7,643). The books' reading is still better than both.
- **Hit-rate rungs (not kept Nov 2) with 2023-24 ladders:** 2023 −2.8% ± 4.1%, 2024 −6.3% ± 2.8%. Closed.
- **Model ladder bets** (`props_ladders.py --season 2023/2024`): nothing passes; closing line value in EV terms −14% to −22%.
- **Model-agreed unders (strategy 4) with 2023-24 receptions and carries:** pricing snapshot 2023 +4.8% ± 3.2%, 2024 −1.6% ± 2.3%, 2025 +9.0% ± 3.2%. Still decided on the 2026 live rows in January.
- **College props nudge on 2023 lines** (`experiments/backfill_5m/cfb_props_nudge_2023.json`): all stats −0.00045 ± 0.00031 against the books (game day), −0.00036 ± 0.00031 (bet time); passing yards worse (+0.00085 ± 0.00077). Not worse overall: the provisional nudge stays for its January recheck.

**Tier 2, same day (NFL 2023-2025: Wednesday/Friday game lines and per-game derivatives and alternates at the open and close; 118,071 credits).** Rules: Project doc `claude/plan-tier2-nfl-midweek-derivs-2026-11-29.md`; scripts `experiments/backfill_5m/tier2_friday.py`, `tier2_derivs_wong.py`; outputs `experiments/out/tier2_*.json`. Nothing passed; nothing on the boards changed.

- **T7, the Friday model at real Friday prices (reported):** spread side 2+ points off Pinnacle's Friday line, 273 bets, +5.6% ± 5.7%, closing line value −0.2% ± 0.4% (+0.45 points); 3+ off, 151 bets, +2.0% ± 7.8%. At the better of DK/FD: +3.2% ± 5.7% and CLV −1.1% ± 0.4%. The game-day model at the same prices is no worse (2+: +8.2% ± 5.8%). The no-starters model at Wednesday's line: 2+ +1.7% ± 5.3%, CLV −0.7%. No flat-price edge by Friday; the Friday weight is still decided in January. (Flat quarterback prior, no role features in this run.)
- **T8, derivatives at the open against the board's own curve (bar: 30+ bets, return and CLV above 0 by 2 SE):** 96 DK/FD bets with EV 1%+, +7.7% ± 8.7%, CLV +1.5% ± 0.6% against Pinnacle's derivative close. Team totals 53 bets, −3.0% ± 12.2%, CLV +2.1% ± 0.8%; first-half totals 27 and spreads 16 bets, too few. CLV clears 2 SE, return does not: not passed. At the close (651 bets) −3.4% ± 3.6%.
- **T9, Wong legs as DK/FD alternate spreads at the close (reported):** 231 legs, 71.4% cleared (underdogs 77.0%, favourites 60.8%). The alternate price averages 1.31 (break-even 76.4% a leg); a −120 two-teamer needs 73.9%. Two legs parlayed at alternate prices pay 1.72 on average against the teaser's 1.83, so the teaser is the better price. Singles at the alternate price: −5.6% ± 4.0% (underdogs +0.4% ± 4.6%).

**The rest of T1 on 2023-2024, same day** (`experiments/backfill_5m/t1_rest_2023_24.py`, `experiments/out/t1_rest_2023_24.json`; no credits). Nothing changes.

- **`RUNG_CAL` against the raw de-vig of the same price (65-95% band):** Brier gain +0.00004 ± 0.00106 on 2023 (1,903 rungs) and +0.00152 ± 0.00072 on 2024 (7,643). Not worse on either season, better on 2024: `RUNG_CAL` stays. Against the raw implied chance: +0.0014 and +0.0039.
- **The frozen main-line curve against `RUNG_CAL`:** −0.00020 ± 0.00052 (2023) and −0.00018 ± 0.00036 (2024); its EV 3%+ flags went −10.8% (23 bets) and −5.8% (55). Still not kept.
- **Every-game floor rungs (adjusted floor, best tagged rung):** 2023 170 bets, 68.2% cleared at an implied 85.9%, −21.1% ± 4.2%; 2024 540 bets, 78.7% at 83.5%, −6.8% ± 2.5%. Floor rungs lose on both seasons.
- **Anytime TD, the ten highest board chances a week with a posted price:** 235 of 440 scored (53.4%; board 51.5%, price 54.6%), −1.8% ± 4.9% at the better DK/FD price. The chance is well calibrated and there is no edge at the price. (The live list's eligibility rules were not rebuilt.)
- **Not run:** the college PFF pairs and quarterback rushing rescore on 2023 (needs the private PFF data).

**T10 finished, same day: two provisional college prop changes on the 2023 lines** (`experiments/backfill_5m/cfb_t10_pff_qbrush_2023.py`, `experiments/out/cfb_t10_pff_qbrush_2023.json`, aggregate numbers only; run with the private PFF data). Rule: removal recommended only if worse than the version without by 1+ SE. Neither is; both stay provisional for January.

- **PFF skill pairs (Nov 13):** Brier with minus without, all four stats: +0.00008 ± 0.00037 game-day (4,121 props), −0.00005 ± 0.00041 bet-time. Passing yards +0.0002 ± 0.0011, receiving yards +0.0001 ± 0.0006. No measurable difference on 2023.
- **QB rushing chance shift (0.30):** −0.0204 ± 0.0055 game-day (216 props), −0.0195 ± 0.0055 bet-time: better by about 3.6 SE. The overs cleared 51.9%; the model said 39.9% with the shift and 33.1% without.

## Elastic net in the game model, and the props pruning test (Nov 29, 2026): nothing changes

Ryan asked whether Lasso is worth trying. Two pre-set tests, rules written first (Project docs
`claude/plan-elastic-net-game-model-test-2026-11-29.md`, `claude/plan-props-pruning-test-2026-11-29.md`;
results `claude/elastic-net-and-props-pruning-results-2026-11-29.md`). No board change, no credits.

**Elastic net in place of ridge** (`experiments/elastic_net_game_test.py`, `experiments/out/elastic_net_game_test.json`).
15 settings per fit (Lasso share 0.25/0.5/0.75 x penalty 0.25-64 times the board's), chosen on tuning alone.
At share 0 it reproduces the board's ridge exactly (checked to 1e-10).
- NFL margin, college margin (the market-residual stack), college total: no setting better than the board
  on every tuning measure; nothing carried to the holdout. Best NFL margin setting: average miss -0.0008 on
  tuning, side win rate worse.
- NFL total: a "trade-off" in name only. The 0.05 weight cap leaves the board's total where it was:
  average and RMS miss equal to four decimals, 1 side changed of 1,280 tuning games and 3 of 1,871
  holdout games (holdout over/under win rate 51.62% to 51.56%). Not kept.
- The chosen NFL total setting zeroed no input. Ridge stays everywhere.

**Props pruning: each addition switched off alone on today's full board** (`experiments/props_pruning_test.py`,
`experiments/props_pruning_cfb_qbrush.py`; scores in `experiments/out/props_pruning_test_*.json` and
`props_pruning_rerun_*.json`). "Without minus with": positive = the board is worse without it.
Every item that could be scored stays: switching it off makes at least one holdout measure worse by 1+ SE.
- NFL PFF route share: bet-time receptions +0.0045 ± 0.0018, receiving yards +0.046 ± 0.022, main lines at the close +0.00074 ± 0.00036.
- NFL PFF passing pair: passing-yards RMSE +0.33 ± 0.11 (game-day holdout); main lines slightly better without (-0.0003 ± 0.0009, noise).
- NFL WOPR standing: receiving yards +0.072 ± 0.022 (bet-time holdout), floor rungs +0.0010 ± 0.0003. Its constants were fitted on 2014-25, so this favours it.
- NFL per-start QB rushing: carries +0.084 ± 0.020, main lines +0.0052 ± 0.0025 (game-day).
- NFL boosted step: carries, receptions and receiving yards 3.8-5.7 SE worse without it on the holdout. **RB rushing yards is the exception**: better without it on tuning and holdout (holdout -0.24 ± 0.12 game-day, -0.16 ± 0.13 bet-time) and on the RB rushing floor rungs (-0.0042 ± 0.0018). Found by looking at every season, so it is a lead only; 2026 so far goes the other way (+0.08 ± 0.34).
- NFL role change, receiving (rerun of `role_change_spread_test.py --league nfl` on today's tables): receiving-yards log-likelihood worse without by 3.2 SE (holdout); receptions under 1 SE; pooled 2025 floor rungs better without (2.5 SE, includes the rushing pieces that are not applied).
- NFL over-lean shade: not re-run. It uses only the books' prices, nothing else on the board, so its with/without numbers are the Nov 9 test's.
- College PFF skill pairs: passing yards +0.26 ± 0.06, receiving yards +0.041 ± 0.009 (game-day holdout); 2026 passing slightly better without (-0.17 ± 0.16, reported).
- College QB rushing shift: main lines +0.013 to +0.016 (3.2-3.7 SE) and rungs +0.005 to +0.007 (2.8-3.5 SE) worse without. Even with it the model reads these lines worse than the books.
- College role change, rushing: carries and rushing-yards log-likelihood worse without by 5.8 and 9.3 SE (holdout); pooled 2024 main lines better without (2.1 SE).
- College props nudge: the books alone are worse than the nudge on 19 of 20 measures, 2024 all-stats by 3.2-3.3 SE.
- Not scorable on 2017-25: the college big-underdog QB term (applies from 2026; 2026 reported, 1.6-1.8 yards RMSE worse without, 3.5-3.7 SE) and the college Questionable/GTD shading (the official reports start in 2026). Both stay with their January rechecks.
- No two items qualified to come off, so no overlap runs.
- Disclosed: the first verdict pass counted a measure that did not move (difference and SE both 0) as "worse by 1 SE"; fixed before any verdict was reported and re-read from the saved scores. The plan named `cfb_qb_rush_calibration_test.py` for the college QB rushing shift, but on today's code its baseline already carries the shift, so the shift was switched off directly instead.

## NFL: starting quarterbacks' rushing touchdowns (Dec 1, 2026): nothing kept

Lead: the BUF at NE week 13 game check had Josh Allen's anytime TD at 31% against DraftKings' 59% no-vig.
Projected starters who started run about 30% low on rushing TDs (0.130 projected vs 0.187 actual a game,
2019 on) while their carries are on target. Rule written and approved before the run: Project doc
`claude/plan-qb-rush-td-test-2026-12-01.md` (holdout 2019-26, prices 2023-26 at Ryan's sign-off). Script
`experiments/qb_rush_td_test.py`, scores `experiments/out/qb_rush_td_test.json`; run twice, identical.
Nothing on the boards changed.

Versions: A, the projected starter's TD share from his per-start carries (`carries_qp`) plus his own
last step on per-start rushing TDs (`rush_td` added to `QB_RUSH`), teammates untouched; B, A with QB
scoring rates per red-zone and inside-the-5 carry (2014-18: 1.33x and 1.39x all carriers'); C, B inside
the team's shared split (teammates lose what the QB gains).

**No version was better on every tuning measure, so the holdout and prices were not read.** Tuning
2014-18, candidate minus current, paired SE (negative is better):

| | A | B | C |
|---|---|---|---|
| QB anytime-TD Brier, game-day (2,529) | −0.00065 (0.00050) | −0.00063 (0.00050) | −0.00062 (0.00050) |
| QB anytime-TD Brier, bet-time (2,407) | **+0.00015 (0.00044)** | **+0.00015 (0.00043)** | **+0.00015 (0.00044)** |
| QB rushing-TD RMSE, game-day | −0.0020 (0.0009) | −0.0020 (0.0009) | −0.0020 (0.0009) |
| QB rushing-TD RMSE, bet-time | −0.0012 (0.0008) | −0.0012 (0.0008) | −0.0012 (0.0008) |
| RB/WR/TE anytime Brier, game-day / bet-time | | | −0.00005 / −0.00006 |
| RB rushing-TD RMSE, game-day / bet-time | | | **+0.00047 (0.00024) / +0.00032 (0.00019)** |

Reading: every version fixes the level (bet-time mean chance 10.1% now, 12.5% candidate, 11.5% scored;
Murphy reliability 0.00066 to 0.00052) but loses separation (resolution 0.00295 to 0.00273). The lift
goes to the wrong quarterbacks: by projected carries (bet-time, tuning), 0-2 carries 7.1% to 10.3%
against 6.3% scored, 6-8 carries 22.9% to 21.7% against 39.5%. The linear last step on (chain, form)
pulls everyone toward the average starter. The QB scoring rates (B) change almost nothing once the last
step is refitted. On 2014-18 the bet-time level gap was small (1.4 points); the large gap the lead
showed sits in 2019 on. Not tested: a last step that keeps the spread (e.g. a ratio on the chain, or a
Poisson fit), which would need its own plan, and 2019 on has now been looked at for this question.

## NFL: a QB rushing-TD last step that keeps the spread, stage 1 screen (Dec 1, 2026): closed by the rule

Follow-up to the entry above. Rule written and approved before the run: Project doc
`claude/plan-qb-rush-td-spread-test-2026-12-01.md`. Script `experiments/qb_rush_td_spread_test.py`
(committed before its first run), scores `experiments/out/qb_rush_td_spread_test.json`; run twice,
identical. Every season to 2026 week 12 had been looked at, so this stage was a screen: a version goes to
the January stage (games after Nov 30, 2026) only if better than current on all 10 measures. Nothing on the
boards changed.

Versions (starter only, on the per-start chain): D, a ratio k × chain; E, Poisson log-link on chain and
per-start form; F, his own per-start TD rate shrunk toward k × chain (m = 8 to 32 pseudo-starts).

| Candidate minus current (SE) | D | E | F |
|---|---|---|---|
| QB anytime Brier, game-day, 2014-18 | +0.00027 (0.00057) | −0.00058 (0.00053) | −0.00023 (0.00067) |
| QB anytime Brier, bet-time, 2014-18 | +0.00119 (0.00049) | +0.00009 (0.00046) | **+0.00045 (0.00046)** |
| QB rushing-TD RMSE, game-day / bet-time, 2014-18 | −0.0003 / +0.0012 | −0.0019 / −0.0015 | −0.0009 / −0.0001 |
| QB anytime Brier, game-day / bet-time, 2019-26 wk 12 | +0.00019 / +0.00027 | −0.00028 / +0.00033 | −0.00023 / −0.00007 |
| QB rushing-TD RMSE, game-day / bet-time, 2019-26 wk 12 | −0.0014 / −0.0018 | −0.0010 / −0.0004 | −0.0025 / −0.0026 |
| DK/FD anytime prices 2023-26: close (1,818) / pricing (1,722) | −0.00015 / +0.00005 | −0.00006 / +0.00081 | −0.00070 / −0.00033 |
| Better on | 4 of 10 | 7 of 10 | **9 of 10** |

No version better on all 10, so by the rule the idea is closed and January reports only. F missed on one
measure (bet-time 2014-18 Brier, about 1 SE worse) and was better on the other nine, including both
price measures and every 2019-26 cell. It is the only one that lifts the running QBs (2019-26 bet-time,
6-8 projected carries: 31.0% → 37.7% against 42.1% scored; Allen 33.9% → 39.9% against 49.3%; Hurts
39.4% → 47.1% against 53.2%) but it also lifts pocket passers too far (0-2 carries 7.5% → 10.1% against
8.0%). On the same priced starts the books' Brier is 0.1204 (close) and 0.1222 (pricing); the board
0.1241 / 0.1235, F 0.1234 / 0.1232: F closes about a fifth of the gap. (The first two runs printed a wrong
books' figure, implied probability passed where odds were expected; reported-only, fixed, judged
measures unchanged, rerun twice identical.) Price matching: 98-99% a season at the close for 2023-25, 76% for 2026 (the live log's
close snapshot covers few week 9-12 games); whole games without prices, not leaning by player.

## NFL: the rushing and receiving low tail, and our yardage curve against three simple ones (Dec 2, 2026): not kept, decided on tuning

`python experiments/yardage_tail_family_test.py` (rule in the script and the Project doc
`claude/plan-yardage-low-tail-and-family-test-2026-12-02.md`, written before the run; results
`claude/yardage-tail-family-tuning-2026-12-02.md`, output `experiments/out/yardage_tail_family_tuning.json`).
Two tests, each with two pieces judged on their own: R (RB rushing yards) and C (receiving yards, WR/TE/RB).
Only the yards curve changes. Test 1, the early-exit part refitted on the yards outcome: 1A its own exit
chance and fraction, 1B exit chance by usage share, 1C no exit. Test 2, simple curves with the mean held
at the projection: 2A gamma, 2B lognormal, 2C hurdle gamma. Tuning on DK/FD 2023-25 (fits on 2019 to the
season before; board projections, game-day at the close and bet-time at the pricing snapshot): Brier at
the main lines (close; pricing), Brier and log loss on the floor rungs (books' reading 65-95%).

**No version was better on all four tuning measures in either piece, so the 2026 holdout is not read.**
- Receiving 1A: main lines better (−0.00027 ± 0.00006 close, −0.00030 ± 0.00007 pricing), floor rungs worse
  (+0.00067 ± 0.00019 Brier, +0.0016 ± 0.0006 log loss). 1B the same. 1C worse at the main lines.
- Rushing: 1A/1B within 2 SE either way; 1C (no exit) worse on the rungs (+0.00113 ± 0.00028).
- Every simple curve was worse on every measure in both pieces: gamma +0.008 to +0.015 Brier on the rungs,
  lognormal +0.021 to +0.036, hurdle gamma +0.002. Our compound beats all three at real lines.
- The refits do not lift the rung chance: rushing rungs cleared 78.2% (books 79.1%), the model says 71.2%,
  the best refit 71.1%, no exit at all 70.3% (the per-play spread takes the weight back). Receiving: 77.8%
  cleared, model 74.4%. The rung gap is not a shape the outcomes support; it agrees with the Oct 31 reading
  (books' information on which rungs are safe).
- Disclosed: the first run's gamma and lognormal fits used the compound's 1,500-step limit and the WR
  lognormal stopped short; fixed (fit to convergence) before any verdict; 2A/2B receiving numbers moved a
  little, no verdict changed. Run twice after the fix, identical output.

## Passing on a missing player's usage: the 0.85 share floor (Dec 2, 2026): NFL carries kept, applied Dec 10, 2026 (provisional); NFL targets a trade-off (waiting)

**NFL carries applied Dec 10, 2026 on Ryan's go-ahead** (`config.CAR_SHARE_NO_FLOOR = True`; `data/whats_live.json` row
`nfl-car-share-no-floor`, live, kept by the rule; January recheck on games from Dec 11, 2026). Before applying, a
diagnosis and a no-harm check (Project doc `claude/apply-plan-nfl-carries-no-floor-2026-12-10.md`; PRs #589, #590):
- Why bet-time moved little: in 45% of the backup slice the regular played the week before, so the bet-time arm
  (last week's roster status) didn't know he was out and neither version moved; with the absence known, those
  backups go 5.95 -> 6.98 carries (actual 7.68). The boosted step keeps about 70% of the share-step change.
- On the week-14 board the change moves every RB a little (refitted calibration and boosted step; mean 0.6
  carries, 3.0 rushing yards) and WR receiving yards (mean 1.4).
- No-harm check on receiving (rule written before the run, `experiments/carries_no_floor_receiving_check.py`):
  passes, no receiving measure worse by 1 SE (12 measures; 2026 receiving yards +0.023 +/- 0.034 on the point
  estimate). Run twice, identical.

Plan written before the run: Project doc `claude/plan-vacated-usage-allocation-test-2026-12-02.md`.
Script `experiments/vacated_usage_test.py` (committed before its first run), scores
`experiments/out/vacated_usage_test_nfl_nfl_car.json`, `..._nfl_tgt.json`, `..._cfb.json`.
Lead: the Dec 2 usage look (Project `claude/usage-looks-results-2026-12-02.md`) found
backups ~4.5 carries low when the lead back is known out; `raw_projection` divides active shares by
max(total, 0.85), so usage vacated beyond 15% goes to nobody. Versions per piece: A no floor, B a
lower floor (0.50-0.75, chosen on tuning), C same position first. Nothing on the boards changed.

| NFL, A (no floor) minus current, SE | Carries piece (car_share) | Targets piece (tgt_share) |
|---|---|---|
| Stat 1 RMSE game-day tuning / holdout | −0.118 (0.019) / −0.118 (0.015) | −0.0015 (0.0017) / −0.0031 (0.0014) |
| Stat 1 RMSE bet-time tuning / holdout | −0.020 (0.013) / −0.015 (0.009) | −0.0001 (0.0017) / −0.0015 (0.0011) |
| Stat 2 RMSE game-day tuning / holdout | −0.061 (0.093) / −0.270 (0.071) | −0.025 (0.021) / −0.047 (0.015) |
| Stat 2 RMSE bet-time tuning / holdout | −0.063 (0.067) / −0.071 (0.053) | −0.026 (0.022) / **+0.017 (0.013)** |
| Main lines, close + game-day 2023-25 | −0.0043 (0.0012), 11,936 | −0.0004 (0.0002), 39,509 |
| Main lines, pricing + bet-time 2023-25 | −0.0014 (0.0009), 7,051 | −0.0003 (0.0002), 22,527 |
| Floor rungs 65-95%, 2025 close | −0.0043 (0.0014), 4,450 | −0.0009 (0.0003), 10,507 |
| 2026 game-day RMSE (not worse) | −0.110 / −0.524 | −0.003 / −0.024 |
| Verdict | **KEPT, 13 of 13** (provisional) | trade-off, 12 of 13 |

Stat 1 / 2: carries / rushing yards (RB); receptions / receiving yards (WR/TE/RB). B and C did not beat
the current board on every tuning measure in either piece, so A was chosen in both. Every tuning and
holdout season had been looked at in the lead, so the keep is weaker than usual; 2026 to date was
the unseen check and the January recheck judges it on the full 2026 season. Most of the carries gain is
at game-day (absences known); at bet-time it is smaller (carries 1.7 SE, rushing yards 1.3 SE), and the
live board decides absences from the injury report like bet-time: to be looked at before applying.
College pieces (CFB_FEATURES.md): not kept.

## A skewed curve for totals, for the alternate totals (Dec 3, 2026): not kept

From the outside review (the totals curve low on overs well below the closing total). Plan and amendments before any
scoring: Project docs `claude/plan-football-alternate-totals-skew-test-2026-12-03.md` (+ amendments); results
`claude/football-alternate-totals-skew-results-2026-12-03.md`. Script `experiments/alt_totals_skew_test.py`, output
`experiments/out/alt_totals_skew_test.json`. Each curve fitted walk-forward on the seasons before, centred so the
closing total is a coin flip, scored at ten offsets from -17.5 to +17.5.

| League (tuning seasons) | A: skew-normal | B: log scale |
|---|---|---|
| NFL (2015-19, 1,335 games) | worse on all five measures (Brier +0.00012 ± 0.00011) | worse on all five (Brier +0.00074 ± 0.00032) |
| College (2018-20, 1,978 games) | worse on all five (Brier +0.00014 ± 0.00009) | worse on four of five (Brier +0.00064 ± 0.00030) |

Neither version beat the board's curve on tuning in either league, so the holdout was not read for them and nothing is
kept. The fitted skew is real (about 1.5), but a skewed base lifts the chance of the over at both ends, and the high
end was already right: at +17.5 the NFL curve said 9.3% and 9.8% happened; the skew-normal says 10.7% and the log
scale 14.3%. The review's gap is a recent NFL pattern, not a shape the earlier seasons show: on 2015-19 the board's
curve was within half a point at -17.5 and -14; on 2020-25 overs cleared 93.7% and 88.8% there against 91.8% and
86.6%. College shows no such gap in either period. A plain normal curve with its width fitted the same way as A and B
(a reference) is indistinguishable from the board's.

## NFL win chance, version C (Dec 3, 2026): Ryan's call on a trade-off; switched off Dec 4, 2026 (waiting)

**Switched off Dec 4, 2026 (decision 0.2, fix D4), now waiting.** It was worse on the 2014-18 tuning seasons. `config.NFL_WIN_ADJ = False`. On the Dec 4 board, NFL moneyline win chances moved 1.1 pts on average (max 2.7); spreads, totals, props, college and stakes did not change. It goes back on only if its pre-set recheck on unseen data passes the keep rule (Project doc `claude/january-recheck-clean-windows.md`); anything less keeps it off. `data/whats_live.json` lists it under `waiting`, and the shadow columns log the board with it on.

From the Benter-style log-odds test (Project docs `claude/plan-nfl-moneyline-logodds-step-test-2026-12-03.md` and
`claude/nfl-moneyline-logodds-results-2026-12-03.md`; `experiments/nfl_ml_logodds_test.py`, PR #507). Version C refits
the board's win chance with the market's in log-odds, `logit p = a + b·logit(fair_ml) + c·logit(board)`, walk-forward from
2010. It failed the keep rule: worse on 2014-18 (Brier +0.00033 ± 0.00042, log loss +0.00121 ± 0.00114), better on
2019-25 by 1.3-1.5 SE on all three measures (Brier −0.00036 ± 0.00024, log loss −0.00075 ± 0.00056, moneyline profit
+0.015 ± 0.010 a game). Ryan kept it as a trade-off on Dec 3, 2026.

By season (C minus the board):

| Season | Brier | Board units | C units |
|---|---|---|---|
| 2014 | +0.00040 | +21.0 | +30.8 |
| 2015 | +0.00006 | +39.7 | +39.9 |
| 2016 | +0.00023 | +10.1 | +10.1 |
| 2017 | +0.00039 | −16.6 | −5.2 |
| 2018 | +0.00055 | +18.3 | +0.9 |
| 2019 | −0.00034 | −7.6 | −11.4 |
| 2020 | −0.00121 | −13.3 | +5.9 |
| 2021 | −0.00085 | +2.3 | +15.7 |
| 2022 | −0.00028 | −13.3 | −10.6 |
| 2023 | +0.00052 | −2.5 | −10.8 |
| 2024 | −0.00010 | −1.9 | +6.0 |
| 2025 | −0.00028 | −2.0 | −3.4 |

Accuracy improved in 6 of the 7 holdout seasons. Almost all of the moneyline gain came in 2020-21, so don't expect the
return to repeat. The weights have drifted toward the market (b from −0.30 in 2015 to +0.34 in 2025; 2026: a −0.055,
b 0.356, c 0.667), so in recent seasons it mostly shrinks the board's number toward the market's. It doesn't fix the
+300-or-longer moneylines (−60% on 48 holdout bets); that is the separate cap test, graded Jan 12, 2027 on the
number before C.

**What changes:** NFL moneyline win chances and EV (Model leans, the price table and the moneyline rows), and parlays with
moneyline legs. Moneylines are still never a bet outside the price tier, which needs no model, so no stake changes.
The edge haircut is measured on the moneylines priced without C (`backtest.pre_win_adj`); measured with C it would
rise from 0.09 to 0.31 on the Dec 3 cache and resize every NFL stake the factor sizes. On the Dec 3 cache the board's
code reproduces the test's C to within 0.00003 on all 3,283 games. **Recheck:** the full 2026 regular season against
the board's number without C (Brier, log loss, EV>0 moneyline return); removed if worse on any.

## How many seasons the passing-yards calibration uses (Dec 3, 2026): NFL six seasons applied (a 5-of-7 trade-off, Ryan's call), switched off Dec 4, 2026 (waiting)

**Switched off Dec 4, 2026 (decision 0.2, fix D4), now waiting.** Most of 2021-26 was looked at before its plan. `players.OWN_HISTORY = {}`. On the Dec 4 board, QB passing-yards projections fell 4.5 yds on average (max 15.8) and passing-yards over chances 2.0 pts (max 9.5). It goes back on only if its pre-set recheck on unseen data passes the keep rule (Project doc `claude/january-recheck-clean-windows.md`); anything less keeps it off. `data/whats_live.json` lists it under `waiting`, and the shadow columns log the board with it on.

The boards call `players.walk_forward(ptable, first_test=season)`, which ties the calibration history to
the season being built: the previous season only in the NFL, the previous two in college (and one earlier
season for the college defense-against-position step). Every player test scores up to six
(`claude/board-fit-vs-test-fit-2026-11-19.md`). Ryan asked for one, two, three and six seasons to be
compared for passing yards. Rule written first (`claude/plan-passing-calibration-history-test-2026-12-03.md`);
`experiments/passing_history_test.py`; results `claude/passing-calibration-history-results-2026-12-03.md`.
The college half is in CFB_FEATURES.md.

**NFL, six seasons against the board's one: a trade-off, better on 5 of 7.** Chosen on 2014-18, where two,
three and six all beat the board (six: 88.431 to 88.051 game-day, 2.8 SE; 89.415 to 89.260 bet-time, 1.3 SE).
On 2019-25 the yards are level: RMSE 88.197 to 88.269 game-day (**worse, 0.5 SE**) and 86.330 to 86.240
bet-time (better, 0.6 SE). At the 2023-25 DK/FD main lines six seasons is better both ways: −0.00224 ±
0.00105 at the close with game-day projections (0.25508 to 0.25284; books 0.25020) and −0.00257 ± 0.00132 at
the pricing snapshot with bet-time (0.25345 to 0.25088; books 0.25016); the gain is reliability (0.0053 to
0.0030, 0.0054 to 0.0029). The 2025 floor rungs are level (**+0.00003 ± 0.00091**; 0.16068 to 0.16071, books
0.16045). The board's fit says 49.0% over at the main lines, six seasons 50.1%, the result 51.2%.

Lines matched 89-93% a season (under the 95% mark every season; the same props for both fits). Most of
2021-26 had been looked at for one against six before the plan was written. Two errors in the first run were
fixed before the report (history reaching before 2013; two-sided alternates counted as main lines); the
verdict was 5 of 7 before and after.

**Applied provisionally on Ryan's call (Dec 3, 2026), NFL passing yards only:** `players.OWN_HISTORY =
{"pass_yds": 6}`, so the board's passing-yards calibration uses up to six seasons (never before 2013) whatever
season is being built; every other stat keeps the board's fit. Checked on the full table: the board path's
2026 passing yards equal the tested six-season fit exactly, attempts, completions, touchdowns, interceptions
and receiving are unchanged, and the tests' walk-forward is unchanged. Rechecked in January on games after
the change. College: left as it is, and closed (CFB_FEATURES.md).

## Weather under teasers on forecasts, NFL + CFB (Dec 4, 2026): not kept

Rule set before the run (Project `claude/plan-weather-under-teaser-2026-12-04.md`; `experiments/weather_under_teaser.py`): under teased +6 in outdoor games. NFL: forecast wet (2+ mm or any snow) with recorded kickoff temp above 35F, or forecast wind 15+ mph, 1 day ahead. CFB: forecast wind 15+ mph, 1 day ahead (no college rain forecast). Break-even 73.9% a leg. Tuning 2024 (the only season with 1-day forecasts), holdout 2025, each at the close and the open; holdout must clear by 1 SE.

| | Tuning close | Tuning open | Holdout close | Holdout open | Passed |
|---|---|---|---|---|---|
| NFL | 11-4 (73.3%) | 11-4 (73.3%) | 20-5 (80.0% ± 8.0) | 17-4 (81.0% ± 8.6) | 0 of 4 |
| CFB | 18-7 (72.0%) | 20-5 (80.0%) | 15-10 (60.0%) | 15-10 (60.0%) | 1 of 4 |

Nothing on the boards changed. The NFL lean is the wind half (forecast 15+ mph: 7-0, 16-3, 2-2 in 2024-26); forecast rain is 4-4, 5-2, 3-1. Luck check: 11.5 of 36 NFL cuts would clear tuning by chance, 11 did. Logged DK/FD alternate-total ladders price the under 6 points above the line at about -216 (NFL) and -196 (CFB), well below the teaser's -282-a-leg equivalent: a lead, not tested. Results: `claude/weather-under-teaser-results-2026-12-04.md`.

**Corrected Dec 28, 2026.** The -216 and -196 above were read about 1 point too low on the ladder: the "line" was taken as the rung nearest even money, which sits about 1 point below the books' closing total (819 of 1,134 game-books, 0.97 points on average). They are the price about 5 points above the closing total, not 6. At 6 above, on the stored NFL closes of 2024-25, the better of DraftKings and FanDuel is about -241 (break-even 70.7%) in ordinary outdoor games and -248 (71.3%) in forecast-wind games, so the gap to the teaser's 73.9% is about 3 points, not 5. The college -196 was not re-measured (no college closing alternate totals are stored). The lead was then checked and closed: see "NFL forecast-wind under as a single alternate total: a price check (Dec 28, 2026)" below.

## NFL current-line sides and moneylines at weight 0 (Dec 4, 2026; fix E2): not kept, decided on tuning

Rule set before the run (Project `claude/plan-nfl-current-line-weight-zero-2026-12-04.md`; `experiments/nfl_current_line_weight_zero_test.py`, run twice, identical output). Lead: on 2026 live games the model earned −0.40 ± 0.49 at the current line, and the market alone beat the Friday weight by 0.137 ± 0.076 points after Nov 19 (Dec 3 review). Candidate Z: current-line spreads and moneylines priced from the market alone (projection = line), as the final week already is; current = the walk-forward Friday weight (0.51 in 2014 down to 0.15 in 2025; 0.158 for 2026, matching the board). The board's model on the Friday reconstruction, closing lines, final week left out, Z minus current, SE clustered by game.

| Tuning 2014-18 (1,335 games) | Current | Z | Z − current |
|---|---|---|---|
| Average margin miss | 10.053 | 10.080 | +0.027 ± 0.040 (worse) |
| RMS margin miss | 13.052 | 13.082 | MSE +0.78 ± 1.13 (worse) |
| Spread Brier (1,297) | 0.24962 | 0.25082 | +0.00119 ± 0.00143 (worse) |
| Win Brier (1,329) | 0.21191 | 0.21356 | +0.00165 ± 0.00115 (worse) |

Worse on all four tuning measures, so the holdout (2019-25, and the 2023-25 CLV measure) was not read and the props check was not run. Murphy: the current number's edge is separation (spread resolution 0.00117 vs 0; win 0.0334 vs 0.0315), at some cost in calibration (spread reliability 0.00155 vs 0.00028). 2014-18 by season: Z worse in 4 of 5 (better only in 2017, −0.12 ± 0.08). Nothing on the boards changed.

Reported, not judged (2026 is where the lead came from): the forecast log's current-line games, market minus shown, −0.080 ± 0.052 on 99 games and −0.159 ± 0.076 on 30 after Nov 19. Correction to the Nov 19 plan: the opener tier is not independent of the weight (`sheet.annotate` needs EV > 0 at the current line, priced from the weighted projection), so weight 0 would drop most current-line opener-tier sides; 2026 has 14 of them, CLV −3.5% ± 2.3%. Results: `claude/nfl-current-line-weight-zero-results-2026-12-04.md`.

## The NFL rung reading (RUNG_CAL) refit or a flat margin, and the Parlays rung nudge at 0 (Dec 4, 2026; fix E4): not kept, decided on tuning

Rule set before the run (Project `claude/plan-rung-cal-flat-margin-2026-12-04.md`; `experiments/rung_cal_flat_margin_test.py tuning`, run twice, identical output; `experiments/out/rung_cal_flat_margin_test.json`). Lead: the Dec 3 review found `parlays.RUNG_CAL` no better than a flat 10% margin on 2026's rungs, reading 1-2 points low below 50%, and the rung nudge (`W_RUNG`) adding nothing. Two pieces, judged separately. Version minus current, Brier, SE clustered by game, each DK/FD price a row (negative = better).

**The reading.** A: isotonic refit on 2025 + 2026 weeks 8-13 (the stored 2026 weeks 1-7 snapshots hold no alternate markets), read at `RUNG_CAL`'s points. B: implied / 1.10. Tuning 2023 (10,601 prices, 137 games) and 2024 (42,949, 277).

| | 2023 all | 2023 floor 65-95% | 2023 below 50% | 2024 all | 2024 floor | 2024 below 50% |
|---|---|---|---|---|---|---|
| A refit | +0.00004 ± 0.00017 | −0.00003 ± 0.00007 | +0.00002 ± 0.00015 | −0.00010 ± 0.00011 | +0.00008 ± 0.00004 | −0.00016 ± 0.00010 |
| B flat 10% | +0.00011 ± 0.00014 | +0.00070 ± 0.00043 | −0.00002 ± 0.00021 | −0.00010 ± 0.00010 | +0.00019 ± 0.00031 | −0.00020 ± 0.00015 |

A 3 of 6, B 2 of 6: nothing went to the holdout (2026 weeks 14-18 stay unread for this question). The flat margin is level overall but worse on the floor rungs in all three seasons (2026 weeks 8-13, reported: +0.00057 ± 0.00049): it reads a 90% implied rung at about 84% when 87-92% cleared. `RUNG_CAL` does read long shots low in every season (2024, 35-50% implied: read 37.7%, cleared 40.0%); A fixes most of that (38.9%) and gives a little back on the floor rungs. `RUNG_CAL` stays.

**The nudge.** `W_RUNG = 0` against 0.25, 2026 weeks 8-13 live log, one row per rung (18,787 in 73 games): all rungs +0.00004 ± 0.00029, floor −0.00036 ± 0.00053. 1 of 2, flat: not to the holdout; `W_RUNG` stays. It moves 98.5% of rungs by 1.25 points on average; the model's chance alone is worse than the books' reading by +0.0055 ± 0.0012. Value is scored on the books' number, so the nudge has never made an edge. Nothing on the boards changed.

College: `CFB_RUNG_CAL` can be tested now. The grades live in `docs/cfb/props/2026_w<week>.json` (weeks 11-13, about 27,800 graded rungs, are unused by any rung-reading test; week 10 was the Nov 13 test's holdout). Not run here; its January recheck should score weeks 11 on. Results: `claude/rung-cal-flat-margin-results-2026-12-04.md`.

## The books' no-vig or a capped blend as the prop price (Dec 5, 2026; fix E8): NFL Props section passed tuning (holdout in January); the rest not kept or trade-offs

Rule set before the run (Project `claude/plan-e8-books-price-props-2026-12-05.md`; `experiments/e8_books_price_test.py --nfl` / `--cfb`, each run twice, identical output; `experiments/out/e8_books_price_test_{nfl,cfb}.json`; NBA in bb-value-board `experiments/e8_books_price_nba.py`). Lead: the Dec 3 review found the model's prop chance worse than the books' in all three leagues. **A** = the books' no-vig over chance (power method, DK/FD averaged; NFL with the live over-lean shade). **B** = A moved 20% toward the model, at most 3 points (legs 25+ points apart stay at A). Five pieces, judged separately; version minus current, Brier, SE clustered by game. Tuning: 2024 and 2025 lines. Holdout: forward, read in January.

| Piece (current) | A | B | Verdict |
|---|---|---|---|
| P1 NFL Props section headline (the model) | 5 of 5 (−0.005 to −0.011, 3-10 SE) | 5 of 5 | **A to the holdout** (B − A −0.0001 ± 0.0002, so the tie-break picks A) |
| P2 NFL Parlays two-sided legs (20% blend, 7.5-point cap) | 2 of 5 | 2 of 5 | not kept; the blend stays |
| P3 College Props section headline (the model) | 7 of 8 | 7 of 8 | trade-off: both miss on passing TDs (A +0.0022 ± 0.0021, B +0.0011 ± 0.0017) |
| P4 College Parlays legs (the Nov 13 nudge = B) | 0 of 8 | (current) | not kept; the nudge stays |
| P5 NBA prop picks (0.3 model + 0.7 market) | 5 of 6 | 5 of 6 | trade-off: both miss on assists |

On the NFL Props section the model reads overs 3-5 points low at the books' lines (says 44-45% where 48-50% went over); nearly all of A's gain is reliability (Murphy). The holdout is NFL games from Thu Dec 10, 2026 (weeks 14-18), read from `data/props/prop_log.csv` (both numbers are already logged on every row): yardage and volume at first pricing and at the last pricing before kickoff, A better than the model on all 4 by at least 1 SE. If it passes, Ryan gets a plan and mockup before the Props section changes. 2026 live through Dec 4 (reported; the review used it): NFL A minus model −0.0082 ± 0.0031 (2,944 lines), college −0.0036 ± 0.0024 (2,532). Nothing on the boards changed. Results: `claude/e8-books-price-props-results-2026-12-05.md`.

## Calibration history for NFL passing touchdowns, completions, attempts and interceptions (Dec 5, 2026): touchdowns kept and applied (provisional); completions waiting; attempts closed; interceptions not kept

The follow-on to the Dec 3 passing-yards test: the board calibrates these four on the previous season only.
Two, three or six seasons compared with the board's one, each stat its own piece. Rule written first
(`claude/plan-nfl-passing-stats-history-test-2026-12-05.md`); `experiments/passing_stats_history_test.py`;
results `claude/nfl-passing-stats-history-results-2026-12-05.md`.

- **Touchdowns, six seasons: kept under the rule, provisional, not applied.** RMSE 1.136 to 1.135 (1.0 SE)
  and 1.139 to 1.138 (1.5 SE) on 2014-18; 1.119 to 1.115 (3.4 SE) and 1.129 to 1.124 (3.5 SE) on 2019-25.
  The props check could not be judged: 125 props at the 2026 live lines (bar 200), −0.0006 ± 0.0037.
- **Completions, six seasons: a trade-off.** Better on all four, but 7.480 to 7.478 on the game-day holdout
  is 0.2 SE. 2026 lines (thin): −0.0064 ± 0.0047.
- **Attempts, six seasons: a trade-off, 2 of 4.** Better on tuning (4.6 and 2.7 SE), worse on the holdout
  (11.032 to 11.069, 2.8 SE; 10.657 to 10.678, 1.5 SE). 2026 lines (thin): −0.0063 ± 0.0023.
- **Interceptions: not kept.** No version beat the board on tuning; the holdout was not read.

No 2023-25 lines exist for these stats. The game-day holdout had been seen on Dec 3. First-pricing lines
matched 75.8% (the same props for both fits). A tie-break on rounded RMSE picked the wrong touchdown version
in the first run and was fixed before the report; the verdict did not change. Nothing on the boards changed.

**Ryan's calls (Dec 5, 2026):** touchdowns applied provisionally (`OWN_HISTORY.update({"pass_td": 6})`, row
`nfl-pass-td-history`, `"kept": "rule"`); checked on the full table that the board path's 2026 passing
touchdowns equal the tested six-season fit exactly and no other stat moves. On the week 13 board it moves a
quarterback's projection by 0.10 touchdowns on average (−0.16 to +0.21). Completions recorded as waiting
(`nfl-completions-history`, its flip sets `{"completions": 6}`). Attempts closed; interceptions not to be
re-tested unless Ryan asks.

## One book's low rungs priced off the other book's main line (Dec 9, 2026): not a strategy

The item left open on Nov 19 (`experiments/cross_book_props_test.py` Part R, whose one-bet-per-player rule
let long shots crowd out the low rungs). Rule written first (`claude/plan-cross-book-low-rungs-test-2026-12-03.md`;
committed in PR #515 before the holdout was read); `experiments/cross_book_low_rungs_test.py`; results
`claude/cross-book-low-rungs-results-2026-12-08.md`. A DK or FD alternate over rung (passing, rushing,
receiving yards) below the other book's main line, priced −100 to −499, bet at +3% against the other book's
main line carried through the curve frozen Nov 19; one bet per player and stat.

- 2025 (tuning): 67 bets, 46-21, +4.2% ± 8.3%; price move to the close +1.8% ± 0.8%. Passed.
- **2026 weeks 8-13 (holdout): 71 bets, 46-25, −3.0% ± 7.8%**; price move +2.2% ± 0.8% on only 18 bets with a
  closing rung price. Not a strategy.
- Same rungs not flagged: −7.8% (2025), −4.5% (2026). The 2025 DraftKings 20-2 did not repeat (2026: 23-14,
  −5.0%). Nothing on the boards changed.

## Pass attempts trained with spikes included (Dec 17, 2026; pre-set test P3, from fix G7): not kept, decided on tuning

Rule written first (`claude/plan-nfl-pass-att-spikes-p3-2026-12-17.md`); `experiments/p3_pass_att_spikes.py`;
results `claude/p3-pass-att-spikes-results-2026-12-17.md`. Version S adds each passer's spikes (1,078 in 2012-26,
nflverse play-by-play) back to `pass_att` in the player-game table; the game model is shared. Both graded on
official attempts (box score + spikes, as G7 settles them).

- **Tuning 2019-23: better on 2 of 9 measures; the holdout was not read.** Pass-attempt MAE worse by
  0.021 ± 0.007 at game-day and at bet-time (3 SE); bias further from zero (−1.83 to −1.95 game-day).
  Better: Brier at the 2023 DK/FD pass-attempt main lines (−0.00079 ± 0.00040) and completions lines.
  Props check worse: passing-yards Brier and MAE, completions MAE (all under 1 SE).
- Why: the board already projects 1.8 attempts too many at game-day (1.5 at bet-time) on official
  attempts for starters who played; spikes add about 0.12 more. Lines from prop-ladder `data/history`
  (about 60 min before kickoff; 978 / 1,016 / 984 priced in 2023, every quote matched a game). Two full
  runs identical. Nothing on the boards changed. Training keeps leaving spikes out (PROPS.md, G7).

## The market shrug lead on its holdout (N5, Dec 23, 2026)

Rule written and committed before the run: Project doc `claude/plan-n5-market-shrug-holdout-2026-12-23.md`;
results `claude/n5-market-shrug-holdout-results-2026-12-23.md`; script `experiments/market_shrug_holdout_n5.py`.
**Not kept: a trade-off, 4 of 5. Nothing on the boards changed.** The bet: the side newly-out starters favor,
at the closing spread, when the line moved away from that news between the opener and the close.

- Tuning 2014-18 (seen in Nov): zero or away (A) 104-78-2, +3.10 (1.05) points beyond the close; away only (B)
  72-46-1, +4.25 (1.37), return +18.7% (8.7). B had the higher z and was chosen. "Line didn't move" alone was
  32-32-1, so the lead was never about still lines.
- Holdout 2019-25, B, 193 bets: 104-86-3, +1.07 (0.91) points (pass, 1.2 SE); return at the close +5.2% (6.9)
  (**miss, 0.8 SE**); return at the better of DK/FD, 2020-25, 151 bets, +8.5% (7.6) (pass, 1.1 SE).
- Reported, not judged: games where the line moved **toward** the news did as well on the holdout (337 games,
  179-151-7, +1.16 (0.64) points), after -0.28 (0.97) on tuning. The shrug itself separated nothing there.
- The bet is made at the close, so closing line value is about minus the vig by construction and could never
  support a stake. No props check: no projection or price moves. Two runs identical.

## NFL: recent red zone usage in the touchdown shares (Dec 28, 2026): nothing kept

Ryan asked whether a player's last three games of red zone usage should replace the longer history in
the touchdown shares, after a touchdown ranking for Giants at Lions. Rule written before the run:
Project doc `claude/plan-red-zone-last3-test-2026-12-28.md`. Script
`experiments/red_zone_last3_test.py`, scores in `experiments/out/red_zone_last3_test.json`. Candidate
minus current, paired standard error in brackets; negative is better. Nothing on the boards changed.

The current rates (`rz_tgt_rate`, `rz_car_rate`, `gl_car_rate`) are already decayed: half-life 6 games,
last season times 0.6. Tested, as a receiving piece and a rushing piece each: flat sums over the last 3
games played (A), the average of the current rate and A (B), and a half-life of 3 games (C).

**Not kept, 0 of 4 tuning measures for every version of both pieces.** Tuning 2014-18:

| | A, last 3 | B, half and half | C, half-life 3 |
|---|---|---|---|
| Receiving piece: anytime-TD Brier, game-day (25,297) | +0.00128 (0.00014) | +0.00059 (0.00008) | +0.00036 (0.00005) |
| anytime-TD Brier, bet-time (25,552) | +0.00097 (0.00011) | +0.00043 (0.00006) | +0.00026 (0.00004) |
| receiving-TD RMSE, game-day / bet-time | +0.0025 / +0.0021 | +0.0012 / +0.0010 | +0.0008 / +0.0006 |
| Rushing piece: anytime-TD Brier, game-day | +0.00030 (0.00011) | +0.00008 (0.00006) | +0.00004 (0.00003) |
| anytime-TD Brier, bet-time | +0.00010 (0.00008) | +0.00002 (0.00004) | +0.00001 (0.00002) |
| rushing-TD RMSE, game-day / bet-time | +0.0045 / +0.0023 | +0.0015 / +0.0008 | +0.0008 / +0.0005 |

No version was better on any tuning measure, so the holdout (2019-25) and the 2023-25 anytime-TD prices
were not read. The shorter the memory, the worse the result, and the loss is in separation (Murphy
resolution 0.01183 now; 0.01073 with A on receiving), not calibration. Reported only: on 2026 the
receiving piece was worse in every version (A +0.0017 game-day) and the rushing piece worse or flat.
Run twice with identical output. Not tested: a longer memory than the current one.

## Push rate by spread: key-number multipliers by spread band, or a push factor (Dec 28, 2026): not kept, both boards

Lead: the boards' own push tables (`key_numbers.pushes`) give a push at a spread of 10 about 3.6% of the
time against 8.7% actual (NFL 2016-2025, 69 games) and 7.0% (college 2019-2026, 143 games), each about
1.5 standard errors. Rule written before the run: Project doc
`claude/plan-push-rate-by-spread-test-2026-12-28.md`. Script `experiments/push_by_spread_test.py`
(`--cfb`), scores in `experiments/out/push_by_spread_test_<league>.json`. Nothing on the boards changed.

Versions, the width and the anchor unchanged: **A** margin multipliers fitted separately in three
spread-size bands, shrunk toward the all-games ones; **B** a factor on the favourite-wins-by-exactly-the-
spread bucket at each whole-number spread (actual over expected pushes, pseudo-count 3). Tuning is the
seasons that gave the lead (NFL 2016-2025, college 2019-2026), scored leave-one-season-out; the holdout
(NFL 2006-2015, college 2015-2018) was never looked at for this. Candidate minus current, paired
standard error in brackets; negative is better.

| Tuning measure | NFL A | NFL B | College A | College B |
|---|---|---|---|---|
| Three-way log loss at the closing spread, whole-number spreads (1,332 / 2,684 games) | +0.00064 (0.00061) | −0.00051 (0.00106) | +0.00008 (0.00037) | +0.00087 (0.00080) |
| Push Brier, the same games | +0.000043 (0.000040) | +0.000205 (0.000097) | −0.000004 (0.000030) | +0.000064 (0.000058) |
| Alternate-line log loss, ±0.5 to ±6.5 (2,761 / 5,778 games) | +0.000014 (0.000087) | +0.000021 (0.000033) | −0.000029 (0.000051) | +0.000013 (0.000017) |
| Teaser-leg log loss, 6 points | +0.000052 (0.000164) | +0.000045 (0.000052) | +0.000073 (0.000075) | −0.000006 (0.000027) |
| Better on | 0 of 4 | 1 of 4 | 2 of 4 | 1 of 4 |

**Not kept: no version was better on all four tuning measures on either board, so neither holdout was
read** (the script does not score it). B does pull the push chance at 10 toward what happened (NFL 3.6%
to 5.6%, college 3.6% to 5.4%), but its factors at the other spreads are mostly noise and cost as much
as that gains: NFL push Brier is 2.1 standard errors worse. The fitted factor at 10 is about 1.6 on both
boards (1.64 NFL, 1.61 college); that is still the lead's own seasons and proves nothing. A's multiplier
on 10 in the widest band is 0.82 (NFL), so banding moves the push at 10 the wrong way there.
Reported only, NFL 2026 (239 games, 68 at a whole-number spread): every difference under 1 SE. The
price guard and the team-totals check were not reached. Run twice, identical output.

Found on the way: the NFL data's closing spread sits on a whole number in 135-145 games a season through
2024, then 71 in 2025 and 68 in 2026. DraftKings' own stored closes show the same fall (48% whole-number
in 2024, 26% in 2025; Pinnacle 51% to 42%), so the curve's fit is seeing fewer pushes because the books
post fewer whole-number spreads. No college bowl has a closing spread in the cache, so none was in the
test. The holdout seasons stay unseen for this question.

## NFL: a position term in the receiving touchdown projection (Dec 28, 2026): version A kept, provisional, not applied

Lead: the W6 diagnosis (Project doc `claude/w6-td-chances-vs-books-results-2026-12-28.md`) found running
backs' receiving touchdowns projected about 40% high and wide receivers' about 11% low in 2019-22,
2023-25 and 2026. `players.raw_projection` splits a team's passing touchdowns by projected targets x
`rz_tgt_rate` with no position term, and the last step is one fit on every position. Rule written and
approved before the run: Project doc `claude/plan-position-rec-td-share-test-2026-12-28.md`. Script
`experiments/pos_rec_td_share_test.py` (committed before its first run), scores in
`experiments/out/pos_rec_td_share_test.json`; run twice, identical. Candidate minus current, paired
standard error in brackets, clustered by game; negative is better. Nothing on the boards changed.

Versions (only `rec_td_proj` changes; every other stat was checked unchanged to the last digit): A, a
position weight on targets x `rz_tgt_rate` before the team split (2014-18: RB 0.673, WR 1.094, TE
1.045); B, the receiving-TD last step fitted on RB, WR and TE separately; C, both. It cannot split into
pieces (one team pool).

| Tuning 2014-18 | A | B | C |
|---|---|---|---|
| Anytime-TD Brier, game-day (25,297; now 0.14014) | −0.00015 (0.00006) | −0.00010 (0.00010) | −0.00009 (0.00010) |
| Anytime-TD Brier, bet-time (25,552; now 0.13891) | −0.00011 (0.00005) | **+0.00007 (0.00010)** | **+0.00008 (0.00010)** |
| Receiving-TD RMSE, game-day (18,981; now 0.4435) | −0.0006 (0.0001) | −0.0010 (0.0002) | −0.0009 (0.0002) |
| Receiving-TD RMSE, bet-time (18,996; now 0.4431) | −0.0006 (0.0001) | −0.0010 (0.0002) | −0.0010 (0.0002) |

Only A was better on all four, so A went to the holdout. B and C fix the level fully (projected / actual
receiving TDs: RB 1.41 to 0.93, WR 0.91 to 1.00) but lose separation at bet time (Murphy resolution
0.01136 to 0.01125 with B), the Dec 1 quarterback pattern again.

| A, holdout 2019-25 and the 2023-25 prices (both **seen**: they produced the idea) | Result |
|---|---|
| Anytime-TD Brier, game-day (35,557; now 0.14175) | −0.00024 (0.00005) |
| Anytime-TD Brier, bet-time (35,287; now 0.14244) | −0.00017 (0.00005) |
| Receiving-TD RMSE, game-day (27,565; now 0.4405) | −0.0009 (0.0001) |
| Receiving-TD RMSE, bet-time (27,494; now 0.4411) | −0.0008 (0.0001) |
| Brier at DK/FD anytime-TD prices, close, game-day (19,481) | −0.00014 (0.00006); board 0.11572 to 0.11559, books 0.11269 |
| Same, pricing snapshot, bet-time (17,413) | −0.00012 (0.00007); board 0.12049 to 0.12037, books 0.11808 |

**A: kept by the rule, 10 of 10, every holdout and price gain at least 1 SE (smallest 1.8). Provisional
and not applied.** The holdout and the prices produced the idea, so the pass is weak evidence; the first
games it has not seen are 2026 Week 17 on, and 2027 is the confirmation. Murphy (anytime Brier,
reliability / resolution, current to A): tuning game-day 0.00009 / 0.01183 to 0.00006 / 0.01202; holdout
bet-time 0.00009 / 0.01449 to 0.00006 / 0.01479; close 0.00009 / 0.01747 to 0.00014 / 0.01764. The gain
is separation.

Size and limits: A closes about 4% of the books' lead at the close (0.0030). It moves the level part of
the way only (holdout projected / actual: RB 1.44 to 1.15, WR 0.89 to 0.93, TE 0.98 to 1.00), because
the all-positions last step undoes part of it. By role at the 2023-25 close (scored / now / A / books):
RB2 17.7 / 21.0 / 20.0 / 18.6; RB3 5.2 / 9.4 / 8.9 / 7.0; WR1 33.6 / 28.2 / 29.1 / 31.6; WR2 25.0 / 20.5 /
21.2 / 22.2. Two roles move the wrong way: RB1 43.9 / 41.8 / 40.1 / 43.4 and WR4+ 5.7 / 6.9 / 7.3 / 6.3.
Reported, not judged: 2026 anytime Brier −0.00023 (0.00015) game-day and −0.00024 (0.00015) bet-time;
2026 prices Weeks 1-8 −0.00012 (0.00017) close, −0.00016 (0.00017) snapshot; top-15 Likeliest TD Scorers
2019-25 1,026 to 1,035 of 2,280, 2026 135 to 139 of 240. On upcoming games the largest moves are lead
backs down 3 to 4 points. Prices matched to a projection: 91%, 90%, 85% (close) and 92%, 91%, 86%
(snapshot) for 2023-25, under 95% each season; the unmatched are lower-chance players (books' chance
about 11% against 16% for the matched).

Recorded waiting on Ryan's choice, Dec 28, 2026: `REC_TD_POS_WEIGHT = False` in `nflmodel/config.py`
[whats_live: nfl-rec-td-position-weight], with a shadow column logging it on. With the switch on,
`players.walk_forward` reproduces version A to the last digit (checked on 2024-26, bet-time). It is read at
the fall 2027 recheck on games from the merge through 2027 week 8; the row holds the rule.

## NFL forecast-wind under as a single alternate total: a price check (Dec 28, 2026): Ryan's call, nothing kept

From the Dec 4 weather-teaser write-up's untested lead. Plan before any alternate price in a wind game was read:
Project doc `claude/plan-wind-alt-under-price-check-2026-12-28.md`; results
`claude/wind-alt-under-price-check-results-2026-12-28.md`. Script `experiments/wind_alt_under_price_check.py`, output
`experiments/out/wind_alt_under_price_check.json`. A price check, not a model test: every season with a 1-day wind
forecast has been seen for this rule, so no record here is evidence.

The under 6 points above each book's own closing total, DraftKings and FanDuel, from the stored per-game closes
(`dclose`, 2024-25), in the 27 games whose 1-day forecast showed 15+ mph:

| | Games | DraftKings | FanDuel | Better of the two |
|---|---|---|---|---|
| Wind games | 27 | −241 (70.7%) | −265 (72.6%) | −248 (71.3%) |
| Other outdoor games | 339 | −239 (70.5%) | −260 (72.2%) | −241 (70.7%) |

Median price and its break-even. Wind games cost 0.55 ± 0.24 points more. A teaser leg needs 73.9%, so the
alternate under is 2.6 points cheaper, not the 5.5 the Dec 4 note implied: that note's "main line" (the ladder rung
nearest even money) sits about 1 point below the books' real closing total, so its −216 was the price 5 above
(−215 here). Gate set beforehand: closed at 73.9% or more, Ryan's call from 71.0% to 73.9%, a forward tag below
71.0%; the result is 71.26%.

Seen-season record, for the file only: alternate under 24-3, +24.4% ± 8.6%; the main-line under on the same games
16-11, +13.0% ± 18.4%; the same alternate under in the other 339 games 221-117-1, −7.6% ± 3.7%. All 366 games
matched a close with a rung at exactly 6 above. Limits: closing prices, not the day-before prices a bettor would
take; 2026 has no stored alternate totals; no Kalshi history. The forward rule (a tag with no stake, read once at
40 graded bets) is written in the plan and not started.

## NFL week-ahead ("lookahead") lines (Dec 28, 2026): not kept

Spreads failed the tuning gate; totals cleared it and were too small to judge on the holdout (35 bets, under the plan's
40), and better by 1 SE on 1 of 3 measures there. Nothing on the boards changed. Plan before any week-ahead line was
scored: Project doc `claude/plan-nfl-lookahead-lines-test-2026-12-28.md`; results
`claude/nfl-lookahead-lines-test-results-2026-12-28.md`. Script `experiments/nfl_lookahead_test.py`, output
`experiments/out/nfl_lookahead_test_{tuning,holdout}.json`. Each stage ran twice with identical output. No Odds API credits.

The bet: on the Wednesday 16:00 UTC snapshot of the week before, the model's side when its number is 2+ points from the
spread or 3+ from the total, at the better of DraftKings and FanDuel. The model is the raw walk-forward with no starters,
injuries or weather and ratings one week staler than the opener test's (each game's `order` moved back a week, trained the
same way). Regular season weeks 2-18. Measures: closing line value against Pinnacle's close in points and in percent, and
percent against the same game's opener bet (0 when there is none). Standard errors clustered by week.

| | Bets | CLV, points | CLV, % | Against waiting, % | Record, return |
|---|---|---|---|---|---|
| Spreads, tuning 2023-24 | 179 | +0.88 ± 0.17 | −0.05 ± 1.00 | +0.17 ± 1.00 | 84-94-1, −10.0% ± 8.3% |
| Totals, tuning 2023-24 | 79 | +1.35 ± 0.31 | +3.76 ± 1.46 | +2.52 ± 1.46 | 44-34-1, +7.6% ± 10.1% |
| Totals, holdout 2025 | 35 | +1.11 ± 0.26 | +1.45 ± 1.59 | +0.27 ± 1.58 | 20-15, +8.1% ± 19.2% |

The spread holdout was not read. The line does move toward the week-ahead bet (about half a point by Monday's open, about
a point by the close), but on spreads that is worth no more than the vig. 2019-25 had already been seen for the opener
rule, and the week-ahead side matched the opener side in 131 of 134 games that had both. Week 18 has no week-ahead line
(16 games a season, the only drops). Found on the way: the stored Wednesday and Friday snapshots (2023-25) hold next
week's DraftKings and FanDuel lines for every game of weeks 2-17.

## NFL: running backs' rushing touchdown share from the boosted carries (Dec 29, 2026): down piece kept (provisional, not applied), up piece a trade-off

Lead: the W6 diagnosis (Project doc `claude/w6-td-chances-vs-books-results-2026-12-28.md`): backs whose
carry share had dropped were too high on anytime TD. The board shows RB carries from the boosted step
(`players_ml`), but `players.raw_projection` builds the touchdown share from the plain chain's carries.
Rule written and approved before the run, with the two pieces named before any scoring: Project doc
`claude/plan-rush-td-from-boosted-carries-test-2026-12-28.md`. Script
`experiments/rush_td_boosted_carries_test.py` (committed before its first run), scores in
`experiments/out/rush_td_boosted_carries_test.json`; run twice, identical. Candidate minus current,
paired standard error in brackets, clustered by game; negative is better. Nothing on the boards changed.

ratio = boosted carries / plain-chain carries for a running back (0.5 to 2; under 0.5 plain carries
unchanged). Versions: A, his `rush_td_proj` x ratio and the team rescaled to its old rushing-TD total;
B, x ratio only. Pieces: down (only ratio < 1) and up (only ratio > 1). Four candidates. Every stat but
rushing touchdowns was checked unchanged. Tuning is 2016-18 (the boosted step run from 2016 for the
test); its settings were chosen on seasons before 2019, which flatters the candidates there.

| Tuning 2016-18 | Down A | Down B | Up A | Up B |
|---|---|---|---|---|
| Anytime-TD Brier, game-day (16,646; now 0.13543) | −0.00050 (0.00007) | −0.00046 (0.00009) | −0.00018 (0.00006) | −0.00009 (0.00010) |
| Anytime-TD Brier, bet-time (17,068; now 0.13377) | −0.00029 (0.00007) | −0.00025 (0.00009) | −0.00022 (0.00007) | −0.00017 (0.00011) |
| Rushing-TD RMSE, game-day (4,071; now 0.5272) | −0.0023 (0.0005) | **+0.0005 (0.0008)** | −0.0014 (0.0004) | −0.0018 (0.0008) |
| Rushing-TD RMSE, bet-time (3,907; now 0.5363) | −0.0011 (0.0006) | **+0.0009 (0.0008)** | −0.0019 (0.0005) | −0.0024 (0.0010) |

Down: only A passed. Up: both passed; A chosen (lower game-day Brier).

| Holdout 2019-25 and the 2023-25 prices (both **seen**) | Down A | Up A |
|---|---|---|
| Anytime-TD Brier, game-day (39,363; now 0.13975) | −0.00037 (0.00005) | −0.00007 (0.00003) |
| Anytime-TD Brier, bet-time (39,216; now 0.14004) | −0.00026 (0.00004) | −0.00001 (0.00004), under 1 SE |
| Rushing-TD RMSE, game-day (10,172; now 0.5554) | −0.0014 (0.0003) | −0.0004 (0.0002) |
| Rushing-TD RMSE, bet-time (9,587; now 0.5669) | −0.0012 (0.0003) | −0.0001 (0.0003), under 1 SE |
| Brier at DK/FD anytime-TD prices, close, game-day (21,211; books 0.11353) | −0.00034 (0.00005); 0.11669 to 0.11636 | −0.00004 (0.00004) |
| Same, pricing snapshot, bet-time (19,004; books 0.11841) | −0.00025 (0.00006); 0.12086 to 0.12061 | **+0.00001 (0.00005), worse** |

**Down piece, version A: kept by the rule, 10 of 10, every holdout and price gain at least 4 SE.
Provisional and not applied.** **Up piece, version A: 9 of 10, a trade-off** (flat at the pricing
snapshot, two holdout gains under 1 SE); it also made starting quarterbacks' anytime Brier worse
(+0.00029, 0.00009). Four candidates on a seen holdout: about a one-in-five chance one passes by luck;
the down piece's margins are well past that. Murphy (anytime Brier, reliability / resolution, current to
down A): holdout game-day 0.00004 / 0.01450 to 0.00006 / 0.01490; close 0.00009 / 0.01677 to 0.00011 /
0.01716. The gain is separation.

Down A, reported: it closes about 10% of the books' lead at the close. Backs whose boosted carries are
10%+ under the plain chain's (2,449 at the 2023-25 close): scored 10.9%, now 16.0%, with it 14.2%, books
12.5%. By role (scored / now / with it / books): RB1 43.9 / 41.8 / 42.5 / 43.4; RB2 17.7 / 21.0 / 20.2 /
18.6; RB3 5.2 / 9.4 / 8.5 / 7.0. Starting quarterbacks −0.00018 (0.00019). 2026, not judged: anytime
Brier −0.00037 (0.00013) game-day, −0.00026 (0.00011) bet-time; prices Weeks 1-8 −0.00024 (0.00012)
close, −0.00018 (0.00013) snapshot. Likeliest TD Scorers top 15: 2019-25 1,026 to 1,038 of 2,280; 2026
135 to 139 of 240. Upcoming games: the largest moves are backup backs down 5 to 7 points. At game-day
the boosted carries sit under the plain chain's for 59% of backs (median ratio 0.93); at bet time it is
even (median 1.00). Prices matched 85% to 92% a season, under 95%; the unmatched are lower-chance players.

Ryan's choices, Dec 29, 2026: the down piece is recorded waiting, `RUSH_TD_BOOSTED_DOWN = False` in
`nflmodel/config.py` [whats_live: nfl-rush-td-boosted-carries-down], with a shadow column logging it on;
the up piece is closed (Project doc "Not for January"). With the switch on, the step in
`players_ml.rush_td_from_boosted` reproduces the tested down piece, version A, to the last digit on
2019-26, game-day and bet-time. It is read at the fall 2027 recheck; the row holds the rule.

## NFL: a steadier version of the New projections (Dec 29, 2026): the average of 8 fits kept (provisional, not applied); earlier-seasons-only averages and the bundle not kept

Pre-set test, a bundle with each part listed on its own (CONVENTIONS.md, "A bundled test lists each part on
its own"). Plan `claude/plan-steadier-new-projections-test-2026-12-29.md`, saved before any scoring (Ryan:
"go"); results `claude/steadier-new-projections-test-results-2026-12-29.md`. Scripts
`experiments/steadier_new_projections_test.py`, `steadier_measures.py`, `steadier_p2.py` and
`steadier_accounting.py` (the first three committed before any score was computed); scores in
`experiments/out/steadier/`. Lead: tracker W16, the boosted step is one chain of 400 trees with no averaging,
so any change to its training rows gives a different fit, and a new week of games changes those rows.
Nothing on the boards, the model or the scheduled tasks changed.

Candidate minus current; negative is better. Tuning 2015-18, holdout 2019-25, prices 2023-25.

**Part 1, a steadier fit.** Both forms beat the board on all 8 tuning measures; the average of 8 fits (each on a
fixed 80% of the training rows) was chosen by the plan's tie-break, the lower 2018 rushing-yards spread (0.75
against 1.06 for the stiffer single fit, board 1.96). The stiffer fit's holdout was not read.

| Measure, average of 8 fits | Tuning | Holdout / prices | Gain in SE |
|---|---|---|---|
| RB carries RMSE | −0.047 ± 0.010 | −0.029 ± 0.006 | 5.1 |
| RB rushing yards RMSE | −0.219 ± 0.051 | −0.201 ± 0.036 | 5.6 |
| WR receptions RMSE | −0.0067 ± 0.0025 | −0.0055 ± 0.0014 | 4.0 |
| WR receiving yards RMSE | −0.178 ± 0.043 | −0.087 ± 0.022 | 4.1 |
| RB receptions RMSE | −0.0073 ± 0.0025 | −0.0033 ± 0.0014 | 2.4 |
| RB receiving yards RMSE | −0.120 ± 0.027 | −0.072 ± 0.014 | 5.0 |
| Row-drop spread, rushing yards (2018 / 2025) | 1.96 → 0.75 | 1.69 → 0.64 | 33.8 |
| Row-drop spread, receiving yards (2018 / 2025) | 1.60 → 0.62 | 1.05 → 0.41 | 57.5 |
| Brier, main lines, close (38,923; books 0.2413) | | 0.24893 → 0.24822, −0.00071 ± 0.00026 | 2.7 |
| Brier, main lines, pricing snapshot (22,561; books 0.2407) | | 0.24557 → 0.24496, −0.00061 ± 0.00033 | 1.9 |
| Brier, floor rungs, close (21,250; books 0.1669) | | 0.17715 → 0.17598, −0.00116 ± 0.00025 | 4.6 |
| Brier, floor rungs, pricing snapshot (15,041; books 0.1660) | | 0.17555 → 0.17453, −0.00102 ± 0.00030 | 3.4 |

Kept by the rule, 20 of 20, every holdout, price and spread gain at 1.9 SE or more. Provisional: every season
here has been used before; recheck on 2027 weeks 1-8. 2026 to date, reported: all six RMSE measures lower
(rushing yards −0.06 ± 0.08). The boosted step takes about 6 to 7 times longer with 8 fits.

**Part 2, earlier-seasons-only averages** (`steadier_p2.py`: the position and league averages in `players.py`
from seasons before the row's own, and a fixed tie-break for "last game's starting quarterback"). The identity
check passed: with a week taken out, all 43,284 (2018) and 147,243 (2025) earlier-season rows keep identical
boosted inputs, against none today. On tuning it was better on 5 of 8: the week spread goes to zero (rushing
yards 1.92 → 0, receiving yards 1.49 → 0), but QB passing yards RMSE +0.19 ± 0.19, RB rushing yards
+0.03 ± 0.06 and receptions +0.0002 ± 0.0015 were worse. Not better on every tuning measure, so its holdout and
prices were not read. Not kept.

**Bundle** (the average of 8 with Part 2): 9 of 10 on tuning; QB passing yards +0.19 ± 0.19 again (the boosted
step does not touch it). Holdout and prices not read. Not kept.

Reported, not judged: with the average of 8 alone, the week spread falls from 1.92 to 0.72 (2018) and 1.63 to
0.64 (2025) for rushing yards, so a new week still moves a back's New projection, by about a third as much.
Prop joins: 94-95% of two-sided main lines were scored (93.8% to 95.2% by season and snapshot); about 1% had
no name match and the rest were players the pricing step does not price (inactive, or no model for that
position and stat).

## NFL: a longer memory for the red zone rates in the touchdown shares (Dec 29, 2026): receiving piece kept (provisional, not applied); rushing piece not kept

Pre-set test (Dec 28 follow-ups tracker, W14). Plan `claude/plan-red-zone-longer-memory-test-2026-12-29.md`, saved
before any scoring; results `claude/red-zone-longer-memory-test-results-2026-12-29.md`. Script
`experiments/red_zone_longer_test.py`, scores in `experiments/out/red_zone_longer_test.json`. Lead: the Dec 28
test above found a shorter memory worse at every step. Same pieces, measures and code, with half-lives of 9 games
(D) and 12 games (E) in place of 6; priors, last season x 0.6 and the two-season limit unchanged. Nothing on the
boards, the model or the scheduled tasks changed.

Candidate minus current, paired standard error in brackets; negative is better.

| Tuning 2014-18 | D receiving | E receiving | D rushing | E rushing |
|---|---|---|---|---|
| Anytime-TD Brier, game-day (25,297) | −0.000165 (0.000023) | −0.000253 (0.000036) | −0.000003 (0.000015) | 0.000000 (0.000023) |
| Anytime-TD Brier, bet-time (25,552) | −0.000123 (0.000017) | −0.000191 (0.000027) | +0.000001 (0.000010) | +0.000004 (0.000016) |
| The piece's TD RMSE, game-day | −0.00039 (0.00006) | −0.00061 (0.00009) | −0.00022 (0.00010) | −0.00030 (0.00015) |
| The piece's TD RMSE, bet-time | −0.00030 (0.00004) | −0.00046 (0.00007) | −0.00016 (0.00007) | −0.00022 (0.00011) |

**Receiving piece: kept by the rule, 10 of 10, with E** (chosen by the plan's tie-break):

| E receiving, holdout 2019-25 and prices 2023-25 | Now | E | Difference | Gain in SE |
|---|---|---|---|---|
| Anytime-TD Brier, game-day (35,557) | 0.14175 | 0.14152 | −0.000238 (0.000036) | 6.6 |
| Anytime-TD Brier, bet-time (35,287) | 0.14244 | 0.14221 | −0.000230 (0.000033) | 7.0 |
| Receiving-TD RMSE, game-day (27,565) | 0.44049 | 0.43986 | −0.00063 (0.00009) | 7.3 |
| Receiving-TD RMSE, bet-time (27,495) | 0.44114 | 0.44055 | −0.00060 (0.00008) | 7.5 |
| Brier on priced players, close (21,357; books 0.11297) | 0.11590 | 0.11580 | −0.000095 (0.000040) | 2.4 |
| Brier on priced players, pricing snapshot (21,238; books 0.10892) | 0.11016 | 0.11008 | −0.000089 (0.000039) | 2.3 |

The gain is in separation (Murphy resolution 0.01491 to 0.01509 game-day), not calibration. It closes about 3% of
the books' lead at the close and 7% at the pricing snapshot. The tuning seasons produced the lead, so the holdout
is the evidence; no memory length had been scored on it before, but many other tests have read it.

**Rushing piece: not kept.** Neither version beat the current model on bet-time anytime-TD Brier (flat), so its
holdout and prices were not read. Its own RMSE was better by about 2 SE in both versions.

Reported only: on 2026 through Week 16 E receiving was better on all four (anytime-TD Brier, bet-time −0.00032 ±
0.00011). Weekly top-15 list with E: 1,028 of 2,280 scored in 2019-25 (1,026 now), 138 of 240 in 2026 (136 now).
Prices matched 85% to 92% a season, under 95%: the unmatched are mostly team defenses and spelling differences,
priced a little lower than the rest. Not scored together: this and the waiting position weight
(`nfl-rec-td-position-weight`), which act on the same share. Run twice, identical output.

## Blind replay of the Picks record tracks, 2020-25 (Dec 30, 2026): evidence only, nothing changed

**Backtest: not live picks.** `experiments/blind_replay_{lib,build,pick,leaktests,grade,props,extra}.py`. The Picks record rules as they
stood on Dec 29, 2026 (`nflmodel/recommended.py` makes the picks), at DraftKings' and FanDuel's real Monday 12:00 UTC prices, from data cut
each week to games already finished. The picks were locked by SHA-256 before a separate program read a score or a close. Scrambling or
deleting all later data changed no pick; a deliberate one-week leak did. Plan, locked picks and full results are in the private archive repo
(`claude/plan-picks-record-blind-replay-2026-12-29.md`, `claude/picks-record-blind-replay-results-2026-12-30.md`).

| Track | Picks | Record | Return | Closing line value vs Pinnacle | Reading, fixed before the run |
|---|---|---|---|---|---|
| NFL Wong teasers, at an assumed -120 | 126 | 72-54 | +4.8% ± 8.1% | +4.0% ± 0.8% | Supports (at -130: +0.3% ± 0.8%) |
| NFL price, model agrees | 87 | 47-39-1 | +6.3% ± 13.7% | +3.2% ± 1.1% | Too small to tell (under 100) |
| NFL spreads at the opener | 460 | 244-210-6 | +2.4% ± 4.7% | −2.1% ± 0.5% | Doesn't support |
| College spreads at the opener | 1,289 | 686-593-10 | +2.2% ± 2.6% | −2.4% ± 0.2% | Doesn't support |
| College totals at the opener | 1,014 | 567-442-5 | +7.2% ± 3.0% | −1.4% ± 0.4% | Doesn't support |
| All five, a bet counted once | 2,967 | 1,612-1,333-22 | +4.2% ± 1.8% | −1.6% ± 0.2% | no label |

Without PFF every reading is the same. These seasons shaped the model and the rules, so a good result is weaker evidence than the live record.
The stopped prop-unders track, less strictly blind, 2023-25: 2,932 picks, +1.6% ± 2.0%, all of it from 2025. Run the scripts in the order
build, pick, leaktests, (lock), grade; they write to `REPLAY_DIR` (default `/tmp/replay`), never to this repo.
