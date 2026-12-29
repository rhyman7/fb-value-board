# Player projections

The Players tab projects passing, rushing and receiving for every quarterback,
running back, receiver and tight end with a role in the coming games. Code:
`nflmodel/players.py` (model) and `nflmodel/players_data.py` (box scores).

## How a projection is built

Opportunity times efficiency, using only what was known before each game.

1. **Team volume.** Pass attempts and carries per game, from the team's recent
   volume, what the opponent has allowed, the game model's projected margin and
   total (teams that trail throw more), wind and home field. A regression fitted
   on the previous eight seasons. Since Nov 4, 2026 (the keep rule) both regressions
   also take the offense's pass rate over expected and the PROE its opponent has
   allowed, and the carries regression reads the opponent's carries allowed against
   what its opponents usually run ("vs usual") in place of the raw count
   (`players.ATT_FEATS`, `CAR_FEATS`, `tendency`; FEATURES.md "Re-judging past tests
   under the keep rule").
2. **Player share.** The player's share of team targets, carries and pass
   attempts in games he was active, recent games weighted more (6-game
   half-life, last season at 60%). Active status comes from weekly rosters and
   injury reports, so a game missed injured is not a zero. When teammates are
   out, the shares of those available are scaled up to fill the gap.
3. **Starting quarterback.** Last game's starter if he is active, unless another
   active quarterback is clearly the regular (80% or more of the team's recent
   passes), as when a starter returns from injury. With neither, the active
   quarterback with the largest share. He takes all the passes; the others get
   none. Right on 92.7% of team-games since 2019.
4. **Efficiency.** Catch rate, yards per target and per carry, completion rate,
   yards per attempt, touchdown and interception rates, each shrunk toward the
   position average. Rushing and passing are multiplied by what this defense
   has allowed compared with the league.
5. **Touchdowns.** Team touchdowns from the game model's implied points, split
   into passing and rushing by the team's tendency, then shared out by red-zone
   targets and carries. Anytime-TD chance assumes a Poisson count.
   Waiting, switched off (Dec 28, 2026, [whats_live: nfl-rec-td-position-weight]): a position weight on
   the receiving share (RB 0.673, WR 1.094, TE 1.045), so a back's target counts for less than a
   receiver's. Passed its test on seasons that had suggested it; logged in shadow until fall 2027
   (FEATURES.md, "a position term in the receiving touchdown projection").
   Also waiting, switched off (Dec 29, 2026, [whats_live: nfl-rush-td-boosted-carries-down]): where the
   boosted step marks a running back's carries down, his rushing touchdowns follow, and the team's
   rushing touchdowns are re-split (FEATURES.md, "rushing touchdown share from the boosted carries").
6. **Calibration.** A last regression per stat, fitted on earlier seasons, that
   blends the chain above with the player's recent per-game average (per start,
   for quarterbacks) and takes in wind and, for receivers, the defense's missing
   backs and pass rushers. Passing is fitted only on games the projected starter
   actually started (official starter from the schedule data), so a
   quarterback's line is what he throws **if he starts**. A passing prop is void
   if he does not play.

## Backtest

Walk-forward over every player-game since 2013, each season fitted only on
earlier ones. Average miss per player-game since 2019 (lower is better).
Quarterbacks are scored as the projected starter in games he started, with an
earlier start so the per-start baselines exist.

| Stat | Model | Season average | Recent average | Bias |
|---|---|---|---|---|
| Passing yards | 59.2 | 64.9 | 61.8 | +1.4 |
| Pass attempts | 6.74 | 7.33 | 6.98 | +0.2 |
| Completions | 4.77 | 5.21 | 4.97 | +0.2 |
| Passing TDs | 0.90 | 0.99 | 0.95 | −0.03 |
| Rushing yards | 15.9 | 16.5 | 16.1 | −0.1 |
| Carries | 2.72 | 2.84 | 2.78 | −0.1 |
| Receptions | 1.28 | 1.35 | 1.30 | −0.1 |
| Receiving yards | 16.4 | 17.3 | 16.7 | −0.3 |
| Anytime TD, receiving / rushing (Brier) | 0.194 / 0.208 | 0.223 / 0.237 | 0.207 / 0.221 | |

The model beats both baselines on every stat in both 2013-2018 and 2019 on.
Rerun with `python experiments/players_test.py`.

### WOPR standing in WR/TE receiving yards (Nov 18, 2026, provisional)

A wide receiver's or tight end's receiving-yards projection (10+ yards) is nudged by how far his
WOPR (1.5 x target share + 0.7 x air-yards share) sits from the usual for his projection:
`x (1 + 0.0523 x z)`, z held to +/-2.5 (`nflmodel/woprstanding.py`, `data/wopr_standing.json`;
FEATURES.md "NFL: receivers whose WOPR is high for their projection"). A 14-of-15 trade-off Ryan
chose to apply: better on every bet-time measure and on 2026 weeks 1-10, flat at the closing lines.
About 1.5-2 yards on the average receiver. Rechecked in January.

### PFF passing grade and opponent coverage in passing yards (Nov 13, 2026, provisional)

The passing-yards calibration also takes the quarterback's PFF passing grade and the opponent's PFF
coverage grade, each times the raw projection (`nflmodel/pff_passing.py`; FEATURES.md "The college PFF
pairs on the NFL projections"): holdout passing-yards RMSE 88.26 → 87.94 game-day, 86.07 → 85.91
bet-time, better at the 2023-25 lines. Zero without the private PFF data. Rechecked in January.

### The passing fix, October 2026

Passing yards had run about 7 yards low. The yardage math was fine; the cause
was the starter. About one projected starter in ten did not start (benched, or
a backup who had kept the job when the regular came back) and threw next to
nothing, and the calibration learned from those games, shrinking every
starter's projection. Starters who did start came out about 13 yards low.
Two changes, both better on 2013-2018 and on 2019 on:

| Since 2019 | Before | After |
|---|---|---|
| Passing yards bias, projected starter who started | −12.9 | +1.4 |
| Passing yards miss, every actual starter | 69.6 | 68.2 |
| Starter picked right, team-games since 2019 | 91.1% | 92.7% |

An earlier version of the test script lined up its season-average baseline
with the wrong rows after the first stat, which made that baseline look worse
than it is (for example 18.4 receiving yards instead of 17.3). Fixed; the
board's own table was not affected.

## What earns its place

Each piece removed in turn (`python experiments/players_ablation.py`):

- **Teammates out, usage passed on**: the biggest gain, for receiving,
  rushing and passing.
- **Game script** (projected margin and total): clear gain for passing yards.
- **Wind**: gain for passing yards, mostly since 2019.
- **What the defense allows**: helps passing and rushing; no help for
  receivers, so receivers use their own rates.
- **Defensive injuries**: small; kept only for receiving, where they helped on
  the tuning seasons.

The defense matters less than usage and game situation, the same pattern as
the game model.

### More inputs tested, October 2026

`python experiments/players_more_test.py` (average miss; tuning 2014-2018, holdout 2019 on):

| Change | Tuning | Holdout | Kept? |
|---|---|---|---|
| Team pass attempts with pace and neutral pass rate | 6.445 → 6.431 | 6.176 → 6.179 | No: no gain |
| Team carries, same | 5.607 → 5.599 | 5.588 → 5.577 | No: too small to matter |
| Boosted last step for quarterbacks (yards, attempts, completions, TDs) | worse on all four | worse on all four | No |
| Questionable multiplier (below), rushing yards, RBs and others | 15.07 → 14.05 | 12.61 → 11.88 | Yes, New projections |
| Same, receiving yards | 20.37 → 19.20 | 18.09 → 17.28 | Yes |
| Same, carries / targets / receptions | 4.58 → 4.32 / 2.40 → 2.27 / 1.77 → 1.68 | 3.12 → 3.03 / 1.92 → 1.87 / 1.51 → 1.47 | Yes |

Players listed Questionable who play get less than their usual usage, more so the less
they practiced: about 0.9 of the projection after a full practice, 0.8 after limited, 0.7
after a week of no practice (receiving yards, all seasons before 2026). The new
projections, which already see practice status, still ran high on these players. So the
New projections are scaled by a multiplier per position and practice status, fitted each
season on earlier seasons only and shrunk toward 1 by n / (n + 200)
(`players_ml.questionable`). Shrinkage of 50 scored better on the tuning seasons, 200
since 2019; 200 was taken because 50 overcorrected in recent seasons (projections then ran
low by about 2.5 yards). Scored on Questionable players who played, which is what a prop
settles on; a player who sits voids the bet.
Since Nov 9, 2026 the multiplier is fitted only on Questionable players who got on the field (an
offensive snap or a stat): before 2019 the rosters don't mark game-day inactives, and players who
sat had been pulling it down ("Questionable players: the chance he sits", below).

### Route participation and snap share (Oct 31, 2026)

`python experiments/routes_test.py` asks whether route participation (how often a player is on
the field when his team drops back) would improve the target projections: the role measure PFF
sells weekly. nflverse publishes who was on the field for every play (NGS 2016-2022, FTN 2023
on) but only after the season (2026 is not out), so the board cannot use it live. Walk-forward
by season (fitted on the seasons before, tested 2019-2025), on wide receivers, tight ends and
backs who played, the error (mean squared) of the target share:

| Added to the model's projected target share | WR | TE | RB | All | Every season 2019-2025 |
|---|---|---|---|---|---|
| Snap share, as of the game and last game (free, weekly) | −2.2% | −2.6% | −1.9% | −2.25% | −1.8% to −2.6% |
| Snap share + route share + targets per route (PFF, weekly) | −3.0% | −3.8% | −2.6% | −3.1% | −2.9% to −3.4% |
| What routes add over snaps | −0.8% | −1.2% | −0.7% | **−0.85%** | −0.6% to −1.2% |

Targets per game: average miss 1.965 → 1.931 with both. **Three quarters of the gain is free**:
snap share, which nflverse publishes every week (from Pro Football Reference) and which the
board's main projections did not use then (only the New projections, `players_ml.py`, did; on the
2025 real lines they cut receiving yards' Brier gap to the books from 0.0070 to 0.0051 in the final run below,
`experiments/out/props_real_lines_ml_2025.json`). Routes would add under a point more. So the
next step is the free one: bring snap share into the main projections (or adopt the New
projections) and test on the 2023-2025 real lines; paid route data is worth considering only
after that.

### The New projections become the projections (Oct 31, 2026)

The New projections (`players_ml.py`, snap share and the other role inputs) now replace the
current ones for every stat and position they cover (`players_ml.ADOPT`: RB carries and rushing
yards; WR and RB receptions and receiving yards), on every page. The Players page's record grades
them: on backtest runs the boosted step runs walk-forward over the holdout seasons too.
Passing stays on the current projections: a boosted last step for quarterbacks was worse on all
four passing stats on both the tuning and holdout seasons (table above), and tight ends were not
better either, so they keep the current model.

Tested first on the real DraftKings and FanDuel lines, 2023-2025
(`python experiments/props_real_lines_ml.py --season <year>`; 2023 and 2024 have the yardage
markets only). Our Brier score minus the books' (lower is better; ± one standard error,
clustered by game), at the pricing snapshot and at the close:

| Stat (positions) | Season | Pricing: current → New | Close: current → New |
|---|---|---|---|
| Rushing yards (RB) | 2023 | +0.0105 → +0.0014 | +0.0117 → +0.0070 |
| | 2024 | +0.0048 → +0.0101 (worse) | +0.0098 → +0.0134 (worse) |
| | 2025 | +0.0008 → −0.0008 | +0.0091 → +0.0071 |
| | **All three** | **+0.0048 → +0.0033** | **+0.0102 → +0.0092** |
| Receiving yards (WR, RB) | 2023 | +0.0052 → +0.0051 | +0.0094 → +0.0077 |
| | 2024 | +0.0089 → +0.0092 | +0.0124 → +0.0098 |
| | 2025 | +0.0070 → +0.0051 | +0.0079 → +0.0067 |
| | **All three** | **+0.0071 → +0.0065** | **+0.0099 → +0.0081** |
| Carries (RB) | 2025 | +0.0063 → +0.0018 | +0.0187 → +0.0056 |
| Receptions (WR, RB) | 2025 | +0.0102 → +0.0043 | +0.0106 → +0.0089 |

New is better on every stat over the three seasons and in 2023 and 2025 on all of them. 2024
went the other way for RB rushing yards (about one standard error), so the gain there is
smaller and less certain than for receiving. The books are still the better forecast on every
line (the gap is above zero almost everywhere), so this narrows the gap; it does not close it,
and no prop bets are flagged.

### The new_team input lined up with the wrong rows (fixed Dec 15, 2026; fix H17)

`roles.features` built the "new team" flag (his team differs from the last team he played for) with a
played/active mask taken from its input and reindexed onto the sorted frame `players.asof` returns, so on
the unsorted New-projections input 11.8% of 2019-25 rows had the wrong flag. Fixed Dec 15. The parity check
(T3: board vs fixed, PFF inputs, walk-forward from 2014) found no real change in accuracy: 8 of 32 measures
better by more than 1 SE (game-day receiving yards 2019-25 RMSE −0.032 ± 0.014), 4 worse (bet-time RB
carries Brier at DK/FD lines 2023-25 +0.0030 ± 0.0011, the largest). Week 15 at the change, bet-time: mean
|change| 0.28 carries, 1.5 rushing yds, 0.11 receptions, 1.0 receiving yds; largest about 8 yds. January
rechecks bet-time RB carries props. Results: Project doc claude/h17-t3-new-team-parity-results-2026-12-15.md.

## Long plays (tested October 2026, not adopted)

Ryan's question: would projections be more accurate if a player's efficiency ignored his
unusually long plays? Tested by capping each run and catch at 15, 20 or 30 yards when
measuring yards per carry and per target (yards beyond the cap came back at the position's
average rate), with and without capping the recent average the calibration uses. The
outcomes were never capped. `python experiments/players_capped_test.py`.

No variant helped. Average miss per player-game, 2019 on (same player-games for each):

| | No cap | Cap 15 | Cap 20 | Cap 30 |
|---|---|---|---|---|
| Rushing yards, RB | 21.99 | 22.06 | 22.04 | 22.02 |
| Rushing yards, QB | 14.79 | 14.78 | 14.79 | 14.79 |
| Receiving yards, WR | 23.23 | 23.22 | 23.22 | 23.23 |
| Receiving yards, TE | 17.89 | 17.93 | 17.92 | 17.90 |
| Receiving yards, RB | 14.16 | 14.19 | 14.18 | 14.17 |

The tuning seasons (2013-2018) showed the same: differences in the second decimal, mixed in
direction, and capping the recent average was worse everywhere. The model already damps one
long play: yards per carry is shrunk toward the position average by 60 carries and yards per
target by 40 targets, so a single 70-yard run moves a back's rate little. The switch is
`players.EFF_CAP` (off).

## Limits

- No cornerback-by-receiver matchups: that needs coverage charting (PFF or Next
  Gen Stats), which is not public. The defense enters by position group and
  through its injured backs. PFF's man/zone split (by defense and by receiver) was
  tested on Nov 5, 2026 and not kept (below, "Man and zone coverage").
- Game-day inactives are named about 90 minutes before kickoff. Earlier in the
  week only injured reserve and Out or Doubtful count.
- A quarterback's line assumes he starts. The starter pick is wrong about one
  game in fourteen, mostly benchings announced during the week; check the news.
- Prop probabilities and the comparison with sportsbook lines: [PROPS.md](PROPS.md).

### Defense against each position (Nov 1, 2026)

The matchup dashboards split pass defense by position (yards allowed to wide receivers, tight
ends and backs). `experiments/def_vs_position.py` built that split as a rating per defense,
position and stat: the log of what it allowed over what the projections expected those players
to get (so it is already adjusted for the offenses it faced), averaged over its earlier games
(6-game half-life, last season at half weight) and shrunk toward 0 by 4 games. The projection
is multiplied by exp(b x rating), b fitted on earlier seasons (`nflmodel/dvp.py`).

| Position, stat | Chain projections, holdout 2019 on (b fitted 2013-2018) | New projections, 2022 on (b fitted 2019-2021) |
|---|---|---|
| WR receiving yards | 19.91 → −0.09 ± 0.01 | 18.69 → −0.02 ± 0.004 |
| TE receiving yards | 12.44 → −0.05 ± 0.004 | (chain shown) |
| RB receiving yards | 8.97 → −0.12 ± 0.006 | 8.55 → −0.13 ± 0.009 |
| WR / TE / RB receptions | −0.0023 / −0.0027 / −0.0072 | −0.0010 / (chain) / −0.0030 |
| RB rushing yards | 16.41 → −0.11 ± 0.01 | 15.96 → −0.07 ± 0.01 |
| RB carries | −0.0061 ± 0.0011 | −0.0084 ± 0.0021 |
| QB passing yards | 68.93 → −0.21 ± 0.14 (not kept) | |

Every pair but passing yards clears two standard errors on both sets of projections
(`experiments/dvp_ml_test.py`), so it is applied to the projections the board shows: the chain
for tight ends, the New projections for the stats in `players_ml.ADOPT`. Gains are small, as
the defense's were before: usage and game script still do most of the work.

**It is not an edge against the books.** On 2025 DraftKings and FanDuel main lines the rating
tied the books' own chance (pooled Brier −0.00003 ± 0.00018), and the props it moved 2+ points
off the books went 155-162, −7.4% ± 4.8%, closing line value −4.7% ± 0.4%. The books price
the matchup. Receiving yards alone scored better than the books on 2025 (−0.00061 ± 0.00021),
one of several stats tried: a lead for the live prop log, not a result.

### What a defense allows in volume, against what its opponents usually do (Nov 1, 2026)

The team-volume regression uses the raw pass attempts and carries a defense's opponents have had
against it. That count also carries the schedule (the offenses it happened to face) and those
games' script. `python experiments/volume_allowed_test.py` (results in
`experiments/out/volume_allowed_test.json`) tried two cleaner versions, from the defense's earlier
games only: opponents' attempts against it minus those offenses' own recent averages ("vs
usual"), and minus what the volume model predicted for those games, which also knows their
projected margin and total ("vs expected"). Each replaced or joined the raw count. Average miss
on team-games (tuning 2014-2018 / holdout 2019 on; current 6.445 / 6.176 pass attempts, 5.607 /
5.586 carries):

| Variant | Pass attempts, tuning | holdout | Carries, tuning | holdout |
|---|---|---|---|---|
| vs usual, replacing the raw count | −0.020 ± 0.012 | +0.001 ± 0.005 | −0.010 ± 0.005 | −0.007 ± 0.004 |
| vs usual, added | −0.037 ± 0.018 | +0.009 ± 0.005 | −0.008 ± 0.005 | +0.001 ± 0.002 |
| vs expected, replacing | −0.006 ± 0.008 | +0.005 ± 0.005 | +0.019 ± 0.005 | +0.002 ± 0.005 |
| vs expected, added | −0.022 ± 0.007 | +0.012 ± 0.006 | +0.006 ± 0.004 | +0.005 ± 0.002 |

**Not kept.** For pass attempts every version helped the tuning seasons and none held on the
holdout. For carries "vs usual" in place of the raw count passes the rule by a hair, but the gain is
under a hundredth of a carry per team-game (5.586 → 5.580), too small to change any projection.
Defenses' tendencies to face more or fewer passes are mostly the offenses they meet and the score:
the raw count, the team's own averages and the projected margin already carry what there is.

*Nov 4, 2026: applied for carries under the keep rule*, together with PROE, after the head-to-head in
FEATURES.md "Re-judging past tests under the keep rule", "Applied".

### Coaching changes and playing surface on the player projections (Nov 2, 2026): not applied

Both were rejected for the game models (FEATURES.md); this checks the props side.
`python experiments/props_context_test.py` then `python experiments/props_context_books.py`
(results in `experiments/out/props_context_test.json`, `props_context_books.json`). Flags per
player-game: new head coach since last season (all season, and weeks 1-4), mid-season coaching
change, game on turf, on turf outdoors. Each acts on a projection as a shift (x exp(b x flag)) or a
pull toward the group average, fitted per stat and position on earlier seasons; scored on the New
projections for the stats the board shows them for (2022 on), the chain projections otherwise
(2019 on). Rule, set before running: 2+ standard errors better on the scored seasons, no worse on
the fitted ones; then checked against the books' 2025 lines.

**Projections:** 24 of 100 stat-by-flag versions pass, all shrinking projections a little (players
on new-coach teams and in turf games came in slightly under their projections). All are tiny:
the largest are backs' receiving yards −0.03 yards on an 8.6-yard miss (new coach; turf), tight
ends' receiving yards −0.025 on 12.4 (turf outdoors), backs' rushing yards −0.012 on 16.0 (new
coach), quarterbacks' passing yards −0.18 ± 0.08 on 68.9 (turf). With 100 versions tried, a few
of the borderline ones are chance.

**Against the books (2025 main lines):** none helps. Brier against the book, for the ones with
lines to fit on: QB passing yards / turf −0.0001 ± 0.0014; RB receiving / new coach −0.0007 ±
0.0009; RB rushing / new coach 0.0000 ± 0.0008; RB receiving / turf +0.0008 ± 0.0005 worse; TE and
WR versions +0.0008 to +0.0013 worse. The books already price coaching changes and surface.

Not applied: gains of a few hundredths of a yard aren't worth the extra inputs, and they don't
move any prop against the market.

### Top receiver against the rest: a shadow-corner proxy (Nov 2, 2026)

No coverage charting is public, so cornerback-by-receiver matchups can't be modelled directly.
The proxy: label each team's wide receiver with the highest projected receiving yards its WR1 and
the rest WR2+, and build the defense-against-position rating (nflmodel/dvp.py) separately for
each. An elite corner who follows the WR1 should make a defense's WR1 rating lower than its WR2+
rating, consistently. `python experiments/wr1_matchup_test.py` (results in
`experiments/out/wr1_matchup_test.json`), chain projections, tuning 2013-2018, holdout 2019 on.

**Is it a stable trait?** Across 417 defense-seasons with 8+ games, odd weeks against even weeks:
how much a defense held WR1s below projection correlates −0.02 between the halves (none), the WR2+
version 0.20, and the WR1-minus-WR2+ gap 0.08. A defense's effect on the other team's top
receiver is not repeatable; its effect on the secondary receivers is. Denver: WR1s at 99% of
projection in 2023, 90% in 2024, 47% in 2025, 65% in 2026 so far (WR2+ 68%): a strong pass
defense overall, not a steady WR1-specific effect.

**Does it improve projections?** Receiving yards, average miss 19.82 on the holdout:

| Change | Tuning | Holdout |
|---|---|---|
| The board's single WR rating, applied at its own strength for WR1 and for WR2+ (b 0.10 / 0.48 instead of 0.27) plus each role's own rating | −0.054 ± 0.006 | −0.059 ± 0.005 |
| of which the role's own rating (over the split strength alone) | −0.015 ± 0.002 | −0.020 ± 0.002 |
| ... for WR1s | +0.002 | +0.001 |

It passes the projection rule (receptions too: −0.0013 ± 0.0003), but the gain is in the WR2+
rows: matchups move secondary receivers about four to five times as much as WR1s, whose
projection barely depends on the defense. The WR1 rows get slightly worse (+0.05 yards), so
nothing here supports cutting a top receiver for a shadow corner. Size: 0.06 yards on a 19.8-yard
miss (0.3%). Not applied: the board shows the New projections for WR receiving (players_ml.ADOPT),
so it would need re-checking on those and against the books' 2025 lines first, where the
position rating itself tied the books.

**Recheck where it would be used (Nov 2, 2026): not applied.** `python experiments/wr1_split_recheck.py`
(results in `experiments/out/wr1_split_recheck.json`). Rule, set before running: on the board
only if it lowers the miss on the New projections (the ones shown for wide receivers; fitted
2019-2021, scored 2022 on) by more than 2 standard errors, and is no worse than the current WR
rating against the books' 2025 lines.

| Check | Receiving yards | Receptions |
|---|---|---|
| New projections, 2022 on (miss 18.67 yards / 1.263) | **+0.069 ± 0.009 worse** (WR1 +0.068, WR2+ +0.069) | **+0.0037 ± 0.0007 worse** |
| Against the books, 2025 Brier, split minus current WR rating | −0.0004 ± 0.0004 (no difference) | not scored (no 2023-24 lines to fit on) |

The split fails the first check. On the New projections it makes both WR1s and WR2+ worse: those
projections already carry each receiver's role and usage (target and route share, roles.features),
so the role split repeats what they know and the extra coefficients fit noise (the role ratings
come out negative). The gain was real only on the older chain projections, which lack those role
inputs. The board keeps its single WR rating.

### Man and zone coverage (PFF), Nov 5, 2026: not kept

Ryan asked whether the model can tell which cornerback a receiver will face. PFF doesn't sell
receiver-by-corner charting, but its Receiving vs Scheme and Defense Coverage Scheme tables split
every receiver's routes and every defender's coverage snaps into man and zone, by game week, 2014 on
(rhyman7/pff-data, `nfl/`, private). `python experiments/coverage_scheme_test.py` (results in
`experiments/out/coverage_scheme_test.json`; rule in its docstring, committed before the run).

**Which half is a trait?** A defense's man rate is steady: odd weeks against even weeks 0.82 (416
team-seasons), one season to the next 0.56. A receiver's man-minus-zone yards per route is not:
odd against even weeks 0.03-0.05, one season to the next 0.19 for wide receivers (691) and 0.11 for
tight ends, against about 0.5 for his overall yards per route. College is the same or weaker
(defense 0.80; receivers 0.04 and 0.07).

**Inputs, known before the game** (PFF weeks through the week before): D, the defense's man rate this
season plus 750 snaps of last season's, centred on the week's average; G, the receiver's log ratio of
man to zone rate per route (yards or receptions), each shrunk 150 routes toward his overall rate,
earlier seasons at 0.6 a season, capped at ±0.5. Candidates on top of the board's defense-vs-position
rating: **A** adds a × D, **B** adds a × D + c × D × G, coefficients by position group (WR, TE, RB).

| Measure | Receiving yards: base → A / B | Receptions: base → A / B |
|---|---|---|
| Chain RMSE, 2014-2018 (fitted here) | 23.020 → 23.018 / 23.014 better | 1.6674 → 1.6670 / 1.6669 better |
| Chain RMSE, 2019 on | 22.050 → 22.052 / 22.051 **worse** | 1.6225 → 1.6223 / 1.6223 better |
| Board's projections (New for WR/RB, chain TE), fit 2019-21, RMSE 2022 on | 21.407 → 21.408 / 21.408 **worse** | 1.5755 → 1.5756 / 1.5758 **worse** |
| 2025 DK/FD main lines, Brier (book 0.25020) | 0.24945 → 0.24962 / 0.24964 **worse** | not scored (lines for 2025 only, nothing to fit on) |

**Verdict: not kept, neither candidate.** Each is better on 3 of the 7 numbers and worse on 4, and the
four are the ones that matter: the holdout for yards, the projections the board actually shows, and the
books. No difference reaches 1.5 standard errors (the largest are the fitted seasons: A on 2014-2018
receptions −0.0012 ± 0.0008, B on 2014-2018 yards −0.28 ± 0.20, in squared error). It's the in-sample fit that looks good; out of sample it adds noise. Waiting two weeks for
PFF's data (lag 2) gives the same picture. One thing to watch, not a result: on the board's projections
the receiver edge (B) helps wide receivers alone (26.918 → 26.916) and hurts tight ends and backs, the
same direction as its season-to-season 0.19; one subgroup of three, chosen after the fact.

Why it adds nothing: the New projections already carry each receiver's role and his
defense-vs-position matchup, and a defense's coverage mix is part of what its WR/TE/RB rating already
measures. The receiver's own man/zone split needs a season or more of routes before it means anything.
Recheck only if PFF's receiver splits ever get a two-season sample in the board's own projections; the
pull is kept current by hand (pff-data, `--league nfl`).

### PFF route share in the New projections (Nov 5, 2026): one measure flat, a trade-off for Ryan

`PFF_DATA_DIR=../pff-data python experiments/nfl_pff_routes_test.py` (results in
`experiments/out/nfl_pff_routes_test.json`; PFF rows stay in the private rhyman7/pff-data). The real
weekly PFF numbers (NFL `receiving_summary`, 2014-2026, pulled Nov 5) in the boosted New projections
for WR and RB receptions and receiving yards: route share (decayed and last game), its trend, and
targets per route run, from earlier games only. 99.9% of PFF rows match the board's players by
nflverse's `pff_id`. Rule, set before running: kept only if better on all 12 measures below.

| Projection RMSE (walk-forward) | Tuning 2015-2018 | Holdout 2019-2025 |
|---|---|---|
| WR receptions | −0.0065 ± 0.0027 | −0.0020 ± 0.0016 |
| WR receiving yards | −0.053 ± 0.049 | −0.057 ± 0.027 |
| RB receptions | −0.0020 ± 0.0030 | −0.0001 ± 0.0019 |
| RB receiving yards | −0.072 ± 0.034 | **+0.0007 ± 0.019** |

| Brier at the real DK/FD lines (WR + RB), pooled | Pricing (pregame) | Close |
|---|---|---|
| Receiving yards, 2023-2025 | −0.00052 ± 0.00058 | −0.00064 ± 0.00046 |
| Receptions, 2025 | −0.00160 ± 0.00092 | −0.00143 ± 0.00090 |

Better on 11 of 12, and in every season at both snapshots against the books (the gap to the books
narrows by about a tenth). The one miss is RB receiving yards on the holdout, worse by 0.0007 yards
(0.04 standard errors, effectively flat). Under the keep rule that is a trade-off, so it is not
applied; Ryan decides. If applied, the NFL `receiving_summary` needs adding to the PFF pull's
schedule, and PFF posts NFL weeks a few days late (week 9 was still empty on Thursday, Nov 5), so
the latest game's routes may be missing at Thursday-night and early pricing.

**Ryan (Nov 5, 3:43 PM): apply as-is. Applied Nov 5, 2026** (`nflmodel/pff_routes.py`, added to
`players_ml.add_features`; `players_ml.ROUTE_F`). The board's code reproduces the test's walk-forward
numbers exactly (`experiments/apply_check_nfl_pff_routes.py --rmse`, results in
`experiments/out/apply_check_nfl_pff_routes.json`). One addition: rookies whose nflverse record has
no PFF id yet are matched by name (four 2026 rookies were otherwise counted at 0 routes every game,
up to 17 yards low). Two guards for games PFF hasn't charted yet were tried and dropped, each
making the backs' holdout worse (the board keeps the test's rule: a player who played with no
PFF row that week ran 0 routes). On the first upcoming week the change moves WR receiving yards by
a median 1.5 yards (95th percentile 4.6, largest 7.6), RB receiving yards 0.9 (largest 5.1),
receptions about 0.1. The data comes from pff-data's daily NFL pull (10:35 UTC, before Update
board); without it the board falls back to the projections from before.

### Quarterback rushing per start (Nov 9, 2026): six of eight, a trade-off for Ryan

`python experiments/qb_rush_per_start_test.py` (results in `experiments/out/qb_rush_per_start_test.json`;
rule committed before the run). Found from one row: Carson Wentz, the projected starter in week 10, at
0.6 carries against a book line of 2.5.

**The fault.** A player's share of the carries is averaged over the games he was active for. A backup
quarterback is active every week without playing, so his share is mostly zeros. When he takes over,
the starter rule gives him every pass and his passing form is already his per-start average, but his
rushing still uses the diluted share and the diluted per-game average. Projected starters in games
they started, 2014 on, by how much of their recent active time were starts:

| Recent active games that were starts | Starts | Carries: projected / actual | Rushing yards: projected / actual | Rushing-yards RMSE |
|---|---|---|---|---|
| Under 30% | 320 | 0.69 / 3.04 | 3.9 / 15.8 | 20.5 |
| 30-60% | 459 | 1.36 / 2.45 | 7.6 / 13.2 | 15.6 |
| 60-85% | 625 | 2.28 / 2.95 | 13.1 / 16.5 | 16.2 |
| 85% and up (established) | 5,046 | 2.79 / 2.81 | 16.3 / 16.5 | 16.0 |

**The change tested ("per start"),** for the projected starter's carries and rushing yards only: his
share of the carries in the games he started (prior: the average starter's share in earlier seasons),
his per-start average as his form, and the same small last-step regression fitted on projected
starters who started. It mirrors what passing already does. No other row or stat is refitted.

| Measure (per start against current) | Rush attempts | Rushing yards |
|---|---|---|
| RMSE, tuning 2014-2018 (2,530 starts) | 1.848 → 1.784 (**−0.064**) | 14.638 → 14.450 (**−0.188**) |
| RMSE, holdout 2019 on (3,920) | 2.264 → 2.116 (**−0.148**) | 17.220 → 16.708 (**−0.512**) |
| Brier at the lines, pricing snapshot | +0.0070 ± 0.0051 (223, 2025) | **−0.0006 ± 0.0024** (1,276, 2023-25) |
| Brier at the lines, close | +0.0067 ± 0.0067 (273, 2025) | **−0.0048 ± 0.0026** (1,907) |

**Six of eight: not kept by the rule.** The two misses are the 2025 rush-attempt lines, the only
season with them. With the change, under-30% starters project for 2.83 carries and 15.6 yards (actual
3.04 and 15.8) and their rushing-yards RMSE falls from 20.5 to 16.1. The cost is on established
starters, who move from 2.79 to 2.95 carries (actual 2.81) and 16.3 to 17.5 yards (actual 16.5): a
slight over-projection that pushes the average over chance at the 2025 attempt lines to 46.7% when
44.7% went over (current 44.1%). 2026 alone (255 starts): carries 2.048 → 1.945, yards 15.941 →
15.592.

Week 10 under the change: Wentz 0.6 → 2.5 carries and 2.8 → 9.8 yards; Drew Lock 0.4 → 1.7 and 3.0 →
12.9; Gardner Minshew 0.3 → 1.4 and 1.5 → 7.4; established starters within about half a carry
(the largest, Jayden Daniels 5.5 → 4.6).

Seen on the way, not changed: passing yards run high for new starters (under 30%: projected 221.0,
actual 204.3; 30-60%: 226.0 against 208.4; established 243.4 against 245.3).

**Nothing changes on the board.** For Ryan: apply as tested, or test a narrower version first (the
per-start numbers only for quarterbacks without an established run of starts).

**Applied (Nov 9, 2026, Ryan's choice: option 1, as tested).** `players.py`: `build` keeps a
quarterback's carries, rushing yards and share of the team's carries over his starts
(`carries_st`, `rush_yds_st`, `car_share_st`, decayed like everything else) and his per-start
share `car_share_qbst` (prior: the average starter's share); `raw_projection` puts the projected
starter's per-start chain in `carries_qp` / `rush_yds_qp`, leaving `carries_p` and his teammates'
touchdown shares as they were; `calib_X(..., per_start=True)` reads the per-start chain and form,
and `walk_forward` fits the starters' own last step for the two stats on projected starters who
started (`QB_RUSH`). Nothing else is refitted: rebuilt and compared, every other projection on every
row is identical; 7,668 starter rows moved. The production code gives carries RMSE 1.741 / 2.115
and rushing yards 14.218 / 16.700 (tuning / holdout) against the test's 1.784 / 2.116 and 14.450 /
16.708: a shade better, because the production prior is the one share average rather than
earlier seasons only. The production prop widths were refitted (`props_calibration.py
--production`); the quarterback rushing fits are the change there, the rest moved only because
2026 has more games than at the last refit.

### Passing yards for new starters (Nov 9, 2026): two of four, not kept

`python experiments/qb_new_starter_passing_test.py` (results in `experiments/out/qb_new_starter_passing_test.json`;
rule committed before the run). The change: one more column in the passing calibration, the raw
projection × how new the starter is (1 − the share of his recent active games that were starts).
Kept only if passing-yards RMSE (tuning, holdout) and Brier at the 2023-2025 passing-yards lines
(pricing, close) are all better.

| Measure (new term against current) | Passing yards |
|---|---|
| RMSE, tuning 2014-2018 (2,530 starts) | 74.54 → 74.50 (MSE −6.2 ± 17.2) |
| RMSE, holdout 2019 on (3,920) | 75.65 → 75.38 (MSE −41.0 ± 18.2) |
| Brier at the lines, pricing snapshot (2,597) | +0.00061 ± 0.00082 |
| Brier at the lines, close (3,055) | +0.00089 ± 0.00099 |

**Two of four: not kept.** The term does what it was meant to: new starters (under 30% starts) go
from 221.0 projected to 203.0 against 204.3 actual, the 30-60% group from 226.0 to 216.2 against
208.4, and established starters are untouched (243.4 → 245.9 against 245.3). Both RMSE measures
improve, the holdout by 2.3 standard errors. But at the books' lines it is slightly worse at both
snapshots (within one standard error). The books already price a new starter low; the
correction overshoots their number on the props they post, and the lines are mostly on
established starters, where the term adds a little noise. Pass attempts and completions
(reported only): mixed, within noise.

**Nothing changes on the board.** A trade-off for Ryan: the projections shown on the Players tab
and reports would be more accurate for new starters, and the passing-yards prop pricing would
be a hair worse.

### Questionable players: the chance he sits (Nov 9, 2026): shading mixed, clean multiplier kept

`python experiments/nfl_questionable_test.py` (pre-set rule: Project doc
`plan-nfl-questionable-test-2026-11-09.md`). The board treats a Questionable player as playing,
with the Questionable multiplier (above). Questionable RB/WR/TE played (an offensive snap or a
stat) about 64% of the time in earlier seasons: WR 76% / 69% / 53% after a full / limited / no
Friday practice, TE 75% / 66% / 52%, RB 64% / 61% / 49%. Doubtful players played 1%.

Two data notes. **The usual backtest knows who sat**: from 2019 the weekly rosters mark game-day
inactives, and the board's backtest uses them, so it never sees a Questionable player who sits.
This test projects every game live-like instead: expected to play = rostered (active or
inactive) and not Out or Doubtful. **Before 2019 the rosters don't mark inactives**: 19-24% of
"active" skill-player rows then have no snap (7-11% since), so about a third of Questionable
players who sat count as playing with zero stats. The Questionable multiplier was fitted on
those rows too.

Live-like, every player-game on a team with a Questionable RB/WR/TE (RMSE, z of the paired
squared-error change, clustered by game; negative = better):

| | Tuning 2014-18 | Holdout 2019-26 |
|---|---|---|
| V1, one chance to play, share to teammates: rec yds / rush yds / receptions / carries | +0.6 / −1.6 / +0.5 / −1.8 | +1.9 / +0.6 / +2.1 / +0.9 |
| V2, by position and practice: same | −0.1 / −1.5 / −0.4 / −1.7 | +0.9 / +0.9 / +1.1 / +1.2 |
| V3, multiplier refit without the sitters, Questionable players who played | −1.8 / −1.2 / −1.5 / −0.8 | −0.4 / −0.9 / −1.7 / −2.2 |

**V1 and V2: mixed under the rule (better tuning, worse holdout on all four); not applied.**
Why it differs from college: the board already discounts Questionable players. Their expected
value ran high (2022-25 receiving yards 20.8 projected, 17.2 actual, sitters counted as zero),
but by less than the chance he sits, because the multiplier (0.84 on average) and the
projection itself already take some of it out. Shading by the full chance double-counts, and
their teammates were already unbiased (14.6 projected, 14.8 actual), so giving them the share
overshoots.

**V3: kept under the rule, both periods, all four.** Given he plays, the board runs low on
Questionable players (2026 to date: receiving yards 24.2 projected, 29.8 actual). The clean
refit raises them 2-18% (most after a limited or no practice): 26.5. **Applied Nov 9, 2026
(Ryan's call)**: `players_ml.questionable(..., snaps=R["snaps"])` in the pipeline. Trade-off,
known when applied: the one number the board shows is now right given he plays (what props
settle on), but a Questionable player's expected value counting the games he sits, already
high, runs a little higher. The next test (the clean multiplier plus a partial shade by the
chance he sits) is for that number.

Props check (pricing-snapshot main lines, DraftKings and FanDuel, 2023-26, players who played;
model side vs line):
- Questionable players: B0 51.0%, V3 52.5% (263, within noise).
- Unlisted teammates: B0 50.3%, V1 50.5%, V2 50.5% (3,893).

First run without PFF data. Re-run Nov 9 with it on, as live (Availability grade Action,
`run=nfl-questionable`; route inputs and the PFF quarterback prior): the same verdicts. V3
holdout z −0.5 / −1.1 / −1.7 / −2.4; V1 and V2 still worse on the holdout on all four. The
props check moved the other way, still within noise: Questionable players B0 54.0%, V3 52.9%
(263); teammates B0 51.3%, V1 50.9%, V2 50.9%. Defense-vs-position not applied in either run,
the same for B0 and every variant.

### Questionable players: a shade on top of the clean multiplier (Nov 9, 2026): all three kept, S3 best

`python experiments/nfl_questionable_test.py --shade` (pre-set rule: Project doc
`plan-nfl-questionable-shade-test-2026-11-09.md`; run in the Availability grade Action,
`run=nfl-questionable-shade`, PFF inputs on). Baseline B1: the board since Nov 9 (clean
multiplier), projected live-like. c = the chance to play by position and Friday practice
(walk-forward, as above). z of the paired squared-error change, clustered by game, every
player-game on a team with a Questionable RB/WR/TE; rec yds / rush yds / receptions / carries:

| | Tuning 2015-18 | Holdout 2019-26 | Questionable players alone, holdout |
|---|---|---|---|
| S1, × c, share to teammates | −0.5 / −1.4 / −1.1 / −2.0 | −2.5 / −1.6 / −3.0 / −1.6 | −3.8 / −2.1 / −3.7 / −2.3 |
| S2, × c, no share | −1.1 / −1.6 / −1.5 / −2.5 | −3.8 / −2.1 / −3.7 / −2.3 | same |
| S3, × (1 − λ(1 − c)), no share | −2.1 / −2.0 / −3.0 / −2.9 | −6.1 / −3.4 / −6.8 / −4.1 | same |

All three kept under the rule; **S3 wins** (lowest holdout RMSE on receiving yards: 16.40 →
16.27; Questionable players alone 25.28 → 24.00). λ is fitted walk-forward per stat (least
squares, clipped 0-1): about 0.95-0.98 from 2014 alone, 0.67-0.79 by 2019, 0.68-0.71 for
2026. So the shade takes out about 70% of the chance he sits, not all of it. Giving the share
to teammates (S1) did worse than leaving them alone (S2). Props: S2 and S3 change no prop; S1's
teammates went 51.1% → 50.2% at real lines (3,893), within noise.

With the multiplier fixed, the shade works, unlike V1/V2 in the first test. The first test's
shade was stacked on a multiplier that already took sitting into account.

**S3 applied Nov 9, 2026 (Ryan's call), display only** (`nflmodel/qshade.py`): the Players tab
and matchups show the shaded numbers for RB/WR/TE listed Questionable on this week's report, with
an Availability box on the card; `proj`, and every prop, parlay and best bet, stay at the
if-he-plays number. Targets and touchdowns are not shaded (not tested). Constants (2026: chance
by position and practice, fitted 2012-2025; λ 0.68-0.71) in `data/questionable_shade.json`,
refit at the January recheck.

## Receiving and passing that add up within a team (Nov 11, 2026): not kept by the rule; the receiving half is a trade-off for Ryan

`experiments/team_totals_test.py` (rule written first: the script's docstring and the Project doc
`claude/plan-team-totals-test-2026-11-11.md`; the first test under the Nov 11, 2026 keep rule). On the
board's projections, receivers' projected yards average 103% of their quarterback's projected passing
yards with a spread of 12 points (6,862 team-games, 2014 on); the actual numbers are equal.

- **A, receivers scaled to the quarterback's number:** receiving-yards RMSE 28.882 to 28.828 on
  2014-18 but 27.193 to 27.203 on 2019 on. Worse on the holdout: not kept.
- **B, both scaled to a fitted point between them** (the receivers' sum counts about 0.29 for yards
  and 0.20 for receptions, fitted on earlier seasons):

| | 2014-18 | 2019 on (SE) | Closing lines 2023-25, Brier vs now (SE) |
|---|---|---|---|
| Receiving yards RMSE | 28.882 → 28.803 | 27.193 → 27.137 (0.024) | −0.00057 (0.00044) |
| Receptions RMSE | 2.0602 → 2.0541 | 1.9698 → 1.9650 (0.0018) | −0.00073 (0.00088) |
| Passing yards RMSE | 88.42 → 88.74 | 88.25 → 88.33 (0.13) | −0.00081 (0.00116) |
| Completions RMSE | 7.369 → 7.419 | 7.438 → 7.447 (0.007) | no lines on file |

  Pooled Brier at the lines −0.00063 (SE 0.00036; the books 0.2486, the board 0.2551). The
  quarterback's RMSE is worse on both periods, so B is mixed and not kept.
- **The trade-off:** the receiving half of B on its own (receivers scaled to the fitted point, the
  quarterback left alone) is exactly B's receiving rows with the passing rows unchanged: better on
  every measure it touches, the holdout by 2.4 and 2.7 standard errors. It was not one of the
  candidates written down, and the team's numbers would then be closer (about 70% of the gap closed)
  but still not equal. Ryan's call.

### The receiving half, re-tested on bet-time projections (Nov 11, 2026): worse on every measure, dropped

Ryan approved applying the receiving half as provisional; before it was merged the production code
showed it cutting receivers about 4% on upcoming games against about 1% on played ones, because
before game-day inactives are known the board counts about one more receiver per team. So it was
re-tested as the board is mid-week (`experiments/team_totals_test.py --bettime`, rule written first:
Project doc `claude/plan-receiving-fit-bettime-test-2026-11-11.md`): projections from
`players.build(pregame=True)`, sums over the players expected to play, shares fitted walk-forward on
those sums (0.09 to 0.15 for yards since 2019).

| Bet-time projections | Now | With the fit | Change (SE) |
|---|---|---|---|
| Receiving yards RMSE, 2014-18 | 28.896 | 28.951 | +0.055 (0.044) |
| Receiving yards RMSE, 2019 on | 27.235 | 27.423 | +0.187 (0.031) |
| Receptions RMSE, 2014-18 | 2.0676 | 2.0758 | +0.0082 (0.0032) |
| Receptions RMSE, 2019 on | 1.9774 | 1.9984 | +0.0211 (0.0023) |
| Brier at the 2023-25 pricing-snapshot lines | 0.25443 | 0.25755 | +0.00313 (0.00084) |

13.4 receivers expected per team, average factor 0.92. The team total does land near the
quarterback's number, but the surplus belongs to the players who turn out inactive, not to the ones
who play, so cutting everyone makes the players who do play worse. Not applied; the branch
`feat/team-totals-receiving` is dropped. The first test's gain was an artifact of scoring with
game-day inactives known. A fix would have to predict who sits, which is the availability problem,
not a team-total one.

## Defensive backs the name match loses (Nov 12, 2026): mixed, not kept; a trade-off for Ryan

`experiments/db_name_match_test.py`, rule written first (Project doc
`claude/plan-db-name-match-test-2026-11-12.md`). The injury groups match a team's core players to
the injury report and roster by full name; a player the files spell differently counts as out
every week. Fixed for the offensive line on Nov 11 (FEATURES.md). Of the other groups only
defensive backs reach a number on the board (`opp_miss_db` in the receiving-yards and receptions
calibration). Linebackers are merged into the player table and used by nothing, the defensive line
and running backs feed nothing, and pass catchers feed the shadow test, which stays fixed.

How often the defensive-back input is wrong: 5% to 9% of team-games in 2013-18, 9% to 11% in
2019-20, 17% to 23% in 2021-25, 24% in 2026. The 2026 average share counted missing falls from
0.121 to 0.054 with the loose match.

Candidate: `ALIAS_GROUPS = ("ol", "db")`. Board projections, WR/TE/RB who played with 1+ projected
reception; change = candidate minus now (standard error).

| Measure | Now | Candidate | Change |
|---|---|---|---|
| Receiving yards RMSE, game-day, 2014-18 | 28.916 | 28.864 | −0.051 (0.024) |
| Receiving yards RMSE, game-day, 2019 on | 27.211 | 27.206 | −0.004 (0.016) |
| Receptions RMSE, game-day, 2014-18 | 2.0635 | 2.0649 | +0.0013 (0.0016) |
| Receptions RMSE, game-day, 2019 on | 1.9700 | 1.9695 | −0.0004 (0.0010) |
| Receiving yards RMSE, bet-time, 2014-18 | 28.955 | 28.927 | −0.028 (0.025) |
| Receiving yards RMSE, bet-time, 2019 on | 27.233 | 27.241 | +0.008 (0.016) |
| Receptions RMSE, bet-time, 2014-18 | 2.0650 | 2.0644 | −0.0006 (0.0015) |
| Receptions RMSE, bet-time, 2019 on | 1.9773 | 1.9761 | −0.0012 (0.0010) |
| Brier, closing lines 2023-25, game-day (23,376) | 0.25591 | 0.25556 | −0.00035 (0.00022) |
| Brier, pricing snapshot 2023-25, bet-time (13,447) | 0.25444 | 0.25485 | +0.00041 (0.00030) |

Not kept: worse on game-day receptions in 2014-18, on bet-time receiving yards from 2019 on and on
the bet-time Brier; the one holdout gain over a standard error is bet-time receptions. 2026 alone
(reported, not in the rule): receptions worse on both tables (+0.0050 ± 0.0032 game-day, +0.0061 ±
0.0035 bet-time), receiving yards −0.046 ± 0.058 game-day and +0.015 ± 0.046 bet-time. Passing
yards and completions unchanged.

Applying it would move this week's 232 receiving-yards projections by 1.15 yards on average (7.3 at
most; 135 by half a yard or more), because the calibration and the boosted step refit on the
corrected input. The books' Brier on the same lines is 0.2484 to 0.2489, so neither version is close.
Run with the PFF data (the production model). Left as is unless Ryan chooses to correct the input.

## Passing yards: six seasons of calibration history on the board (Dec 3, 2026; switched off Dec 4, 2026, waiting)

**Switched off Dec 4, 2026 (decision 0.2, fix D4):** `OWN_HISTORY = {}`, so passing yards is back on the board's one-season fit like every other stat. It goes back on only if its pre-set recheck on NFL games after Dec 3, 2026 passes the keep rule. The text below describes it as applied.

The board builds one season at a time (`players.walk_forward(ptable, first_test=season)`), which had every
stat's last calibration step fitted on the previous season only. Passing yards now always uses up to six
seasons, never before 2013 (`players.OWN_HISTORY`, `players.history_from`), the fit every passing test has
scored. Tested against the board's one season (`experiments/passing_history_test.py`, FEATURES.md "How many
seasons the passing-yards calibration uses"): level on yards over 2019-25, better at the 2023-25 DraftKings /
FanDuel main lines both ways (0.25508 to 0.25284 at the close, 0.25345 to 0.25088 at the pricing snapshot,
about 2 SE each; books 0.2502), level on the 2025 floor rungs. A 5-of-7 trade-off applied on Ryan's call.
A quarterback's projection moves by about 4 yards on average (up to about 12). Attempts, completions,
touchdowns and interceptions keep the board's one-season fit: not tested. Removing the `OWN_HISTORY` entry
puts the board back.

## Passing touchdowns: six seasons of calibration history on the board (Dec 5, 2026, provisional)

Kept under the rule (`experiments/passing_stats_history_test.py`, FEATURES.md "Calibration history for NFL
passing touchdowns"): RMSE better on 2014-18 (1.0 and 1.5 SE) and 2019-25 (3.4 and 3.5 SE), game-day and
bet-time. The 2026 live lines were too few to judge (125 props). `players.OWN_HISTORY.update({"pass_td": 6})`
gives passing touchdowns up to six seasons, never before 2013, whatever season is being built; every other
stat keeps the board's fit. Completions (a trade-off) is recorded as waiting on its own line; attempts and
interceptions stay on one season. Rechecked after the 2026 season on games kicked off after Dec 5, 2026
(`data/whats_live.json`, `nfl-pass-td-history`).

### Questionable tags by team (Dec 28, 2026): the habit carries over, but it barely helps; stops here

A read-only persistence check, not a model test (`python experiments/questionable_by_team_check.py`; pre-set rule: Project
doc `claude/plan-questionable-by-team-check-2026-12-28.md`; results `claude/questionable-by-team-check-results-2026-12-28.md`).
Nothing on the boards changed. Questionable QB, RB, WR, TE and FB on the final report, 2016 on (after the Probable tag
ended); played = an offensive snap or any stat. The baseline chance is the earlier seasons' rate by position and last
practice; the candidate adds a team's (or head coach's) shrunk earlier residual.

- **Carry-over is real:** a team's rate above or below the baseline correlates +0.26 ± 0.08 with its earlier seasons
  (235 team-seasons, 2018-25), and +0.25 ± 0.08 by head coach. Team-season rates spread 0.169 where chance alone gives 0.145.
- **It barely improves the chance to play.** Every version beat the baseline on tuning (2018-21, 1,605 listings); the one
  chosen there (team, last two seasons, K 25: −0.0039 ± 0.0024 Brier) was flat on the holdout (2022-25, 1,677 listings:
  −0.0001 ± 0.0015). So by the rule the idea stops. Other versions did better on the holdout (team, all seasons, K 100:
  −0.0019 ± 0.0010), but picking one now would be choosing after the results. The best is under 1% of the baseline Brier
  (0.222). 2026 to date, reported only: worse, +0.0012 ± 0.0029.
- About 12 listings a team a season. Lowest over 2017-25: PHI, HOU, PIT, BUF, CIN; highest: TB, CAR, NYJ, SF, DET.

### Sack props from pressure (Dec 28, 2026): a no-price check; pressure adds a little to past sacks; no prices yet

A check with no prices, so nothing can be kept from it (`experiments/sack_pressure_check.py`; pre-set rule: Project doc
`claude/plan-sack-props-pressure-check-2026-12-28.md`; results `claude/sack-props-pressure-check-results-2026-12-28.md`).
Nothing on the boards changed. Defenders with 4+ earlier games and 15+ pass-rush snaps a game; outcome 1+ official sack
(base rate 22-23%). Three walk-forward logistic models: S past sacks, P pressure with no past sacks, B both. PFF pass-rush
rows are read from the private pff-data checkout; only scores are saved.

| Candidate minus S | Tuning 2019-22 (10,790 rows): Brier, log loss | Holdout 2023-25 (8,250 rows): Brier, log loss |
|---|---|---|
| P, pressure only | −0.00001 ± 0.00037, −0.0010 ± 0.0010 | −0.00050 ± 0.00049, −0.0014 ± 0.0013 |
| B, both (chosen on tuning) | −0.00050 ± 0.00024, −0.0019 ± 0.0007 | −0.00084 ± 0.00034, −0.0024 ± 0.0009 |

B clears the rule (both holdout measures by 1 SE, about 2.5), so the idea may go on to a price test. Read it soberly:
pressure in place of past sacks is no better than past sacks; pressure added to them improves Brier by about 0.5%
(S is 0.1669). 2026 to date, reported only: −0.0004 ± 0.0006. Season to season (760 player pairs to 2022): sack rate
to next year's sack rate 0.40, pressure rate to next year's pressure rate 0.69, pressure rate to next year's sack rate
0.52. No sack prop prices are stored, so whether the books' lines are off is untested; a price pull needs Ryan's OK.

### Sack props against real prices (Dec 29, 2026): not kept, the pricing snapshot is too thin

Pre-set price test (`experiments/sack_props_price_test.py`; Project doc `claude/plan-sack-props-price-test-2026-12-29.md`,
amended before scoring; results `claude/sack-props-price-test-results-2026-12-29.md`). Nothing on the boards changed.
Past DraftKings and FanDuel `player_sacks` prices were pulled once on Ryan's OK (Prop price backfill, 7,340 credits):
2024 and 2025 have them, 2023 has none. So tuning became 2024 and the holdout 2025. Model B from the no-price check,
unchanged; bet any posted side at +5% expected value or more (chosen on tuning) at the pricing snapshot.

| | Bets | Return | Price move toward the bet |
|---|---|---|---|
| Tuning 2024 | 226 | +1.0% ± 5.8% | +0.57 ± 0.18 points |
| Holdout 2025 | 23 | +2.0% ± 28.9% | +1.36 ± 1.11 points |

Not kept: the holdout has 23 bets against the 100 the rule needs. Sack props are rarely up at the pricing snapshot
(119 games in 2024, 65 in 2025, many of them playoff games, which the model doesn't cover) and nearly always up at the
close (277 and 281 games).

Reported only, decides nothing: the same rule at closing prices returned +7.2% ± 3.6% on 878 bets (2024) and
+8.0% ± 4.7% on 667 (2025), mostly DraftKings unders 0.25. Every posted over lost 13-15% (2024) and 21-24% (2025);
every DraftKings under 0.25 at the close was about break-even (−1.7% ± 1.8%, +2.6% ± 2.1%; computed after the results).
The books' overs imply about 37% and hit 28-32%. Model B's Brier beat the books' raw over price at the close in 2025
(−0.0099 ± 0.0023) and was level in 2024; a raw one-sided price carries the vig, so that flatters the model.

### Sack props, a clean read on 2026 closing prices (Dec 29, 2026): not kept

One rule fixed before any 2026 sack price was pulled (`experiments/sack_props_2026_read.py`; Project doc
`claude/plan-sack-props-2026-clean-read-2026-12-29.md`; results `claude/sack-props-2026-clean-read-results-2026-12-29.md`):
model B, any posted side at +5% expected value or more at the close, better price of DraftKings and FanDuel, 2026 weeks
1-16. The 2026 prices were pulled once on Ryan's OK (2,859 credits). Nothing on the boards changed.

- **Judged:** 478 bets, 193-278-7, **−5.5% ± 6.5%**. Not kept. The +7.2% (2024) and +8.0% (2025) seen at closing prices
  in the earlier, reported-only view did not repeat.
- By side: unders 0.25 at DraftKings 179 bets, −0.8% ± 5.6%; overs 299 bets, −8.3% ± 9.4%. Picked with the past-sacks
  model instead: 462 bets, −10.1% ± 5.1%.
- The books in 2026: every posted over at the close −19.9% ± 3.5% (FanDuel −23.9%, DraftKings −9.8%); every DraftKings
  under 0.25, −3.3% ± 2.5%. DraftKings posted far fewer sack props at the close than in 2024-25 (1,918 sides against
  3,776 and 3,136) and FanDuel more.
