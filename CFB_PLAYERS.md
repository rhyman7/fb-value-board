# College player projections

The college Players tab projects passing, rushing and receiving for every quarterback,
running back, receiver and tight end with a role in the coming FBS games. Code:
`cfbmodel/players.py` (model) and `cfbmodel/players_data.py` (box scores). It follows the
NFL board's method ([PLAYERS.md](PLAYERS.md)) with what public college data allows.

## How a projection is built

Opportunity times efficiency, using only what was known before each game.

1. **Team volume.** Pass attempts and carries per game, from the team's recent volume,
   what the opponent has allowed, the game model's projected margin and total, home
   field and wind. A regression fitted on the previous eight seasons.
2. **Player share.** The player's share of team carries, pass attempts and catches in
   games he played, recent games weighted more (5-game half-life, last season at 60%).
   Targets are not used: the college play-by-play is missing the receiver on many
   incompletions in 2021-2024 (targets ran barely above catches), so catch share is the
   consistent measure.
3. **Who plays.** There is no official injury report or game-day inactive list. In past
   games (the backtests), a player is expected to play if he recorded a stat in his team's
   last game (in its first game, if he played for it last season); a regular who did not
   is treated as out and his share goes to the players expected to play. For upcoming
   games, the injury designations decide instead (`cfbmodel/designations.py`: the conference's
   official availability report, `docs/cfb/availability.json`, for a power-conference team in a
   conference-game week, from Nov 9, 2026; the daily Covers.com designations,
   `docs/cfb/designations.json`, for everyone else; a player the official report lists Questionable
   or Game Time Decision keeps 66% / 64% of his projected catches, receiving yards, carries and
   rushing yards, the rest going to his teammates, since Nov 9, 2026, while his props still price
   him as if he plays): Out or Doubtful means out of the team's
   next game (every game, if out for the season) and his share goes to teammates; a
   regular who sat out but played in one of the team's last three games, and isn't listed
   out, is expected back. A starting quarterback listed out is replaced in the game model
   by the team's next quarterback by dropbacks this season. Injured linemen and defenders
   are listed on the board but change no numbers. None of this can be backtested: there is
   no history of the designations.
4. **Starting quarterback.** Last game's starter, unless another expected quarterback is
   clearly the regular (80% or more of recent passes). Right on 93.4% of team-games
   since 2021.
5. **Efficiency.** Completion rate, yards per attempt, touchdown and interception rates,
   yards per carry and per catch, shrunk toward the position average. Passing and
   rushing are multiplied by what this defense has allowed compared with the league.
6. **Touchdowns.** Team touchdowns from the game model's implied points, split into
   passing and rushing by the team's tendency, shared out by each player's usage and
   touchdown rate. Anytime-TD chance assumes a Poisson count.
7. **Calibration.** A last regression per stat on earlier seasons that blends the chain
   with the player's recent per-game average (per start, for quarterbacks). Passing is
   fitted on projected starters who started, so a quarterback's line is what he throws
   if he starts. Receptions and receiving yards also get the player's PFF route share
   (routes per team pass play) and snap share, as of the game, from earlier games
   (`cfbmodel/pff_roles.py`, Nov 4, 2026; PFF data is private and never shown on the page).
   Receiving yards also get his PFF yards per route run, and receptions, receiving yards and
   passing yards the opponent's PFF coverage grade; passing yards the quarterback's PFF passing
   grade (`cfbmodel/pff_skill.py`, Nov 13, 2026, provisional until the January recheck).
   Without current PFF data (no token, or PFF more than a week behind) they are left out.
   **What the fit reads (Dec 5, 2026, fix C9):** in past games the table counts a player as
   playing if he was expected or turned up in the box score; an upcoming game only has the
   expected set. On the live board, carries, rushing and receiving (and their TDs) are
   calibrated on the earlier seasons' expected set (`players.FIT_EXPECTED`, `bet_time`), so the
   fit reads what it is fed; fitted on the box-score set, live rushing ran 1.5 yards high on
   the frozen weeks 8-13 of 2026. Passing keeps the box-score fit: the live board names the
   starting quarterback. The tests and the backtest panel are unchanged (`fit_expected` off).

8. **Matchup.** Defense against each position (`nflmodel/dvp.py`, the NFL board's rating):
   the log of what this defense has allowed to the position over what the projections
   expected those players to get, from players who appeared, 6-game half-life, last season
   at half weight, shrunk by 4 games; applied as projection x exp(b x rating), b fitted on
   the earlier projected seasons each run. Applied to WR receiving yards and receptions, RB
   rushing yards and carries, and QB passing yards (`players.DVP_PAIRS`); the other pairs
   failed the test (FEATURES.md, "College defense against each position", Nov 3, 2026). The
   card shows it as "KSU vs RBs: 6% fewer than expected". Gains are small, as on the NFL
   board, and it does not move the chances against the books.

Stats are official college box scores, which count sacks as quarterback runs (that is
how college rushing props settle).

## Backtest

Walk-forward over every FBS-vs-FBS player-game since 2017, each season fitted only on
earlier ones, scored on players who played. Average miss per player-game (lower is
better).

| Stat | Model | Season average | Recent average | Model, 2017-2019 | Season average, 2017-2019 |
|---|---|---|---|---|---|
| | **since 2021** | | | | |
| Passing yards | 64.2 | 68.4 | 66.4 | 68.5 | 73.4 |
| Pass attempts | 6.75 | 7.21 | 6.99 | 7.05 | 7.55 |
| Completions | 4.64 | 4.93 | 4.80 | 4.76 | 5.11 |
| Passing TDs | 0.95 | 1.07 | 1.03 | 0.98 | 1.11 |
| Rushing yards | 24.0 | 25.7 | 24.9 | 25.3 | 27.4 |
| Carries | 3.28 | 3.40 | 3.33 | 3.41 | 3.55 |
| Receptions | 1.23 | 1.30 | 1.26 | 1.23 | 1.30 |
| Receiving yards | 18.5 | 19.6 | 18.8 | 18.9 | 20.2 |
| Anytime TD (Brier) | 0.239 | 0.295 | 0.275 | 0.241 | 0.296 |

The model beats both baselines on every stat, in the tuning seasons and since.
In this walk-forward rushing yards ran about 1.3 yards low (bias), the largest bias in the table.
**Live in 2026 it is the other way:** on the board's archived projections for weeks 1-13 against box
scores (players who recorded a stat), rushing yards ran 0.45 ± 0.24 yards **high** a player-game
(10,972 player-games), and 1.29 ± 0.50 high for running backs (4,551); quarterbacks were level
(0.69 ± 0.72 low). Passing yards ran 8.4 ± 2.2 high on the same games (checked Dec 4, 2026, fix A8 of
the Dec 3 review; the level fix is fix E6). Fix E6 (Dec 5, 2026) found weeks 1-7 of the 2026 archive were backfilled,
not frozen live, and live rushing sits about 2 yards above the rebuilt chain; its late-season level factor was not kept
(CFB_FEATURES.md, "A late-season level factor").

## What earns its place

Each piece removed in turn, on 2017-2019:

- **Game script** (projected margin and total): the biggest gain for touchdowns (Brier
  0.241 against 0.257 without it) and passing touchdowns (0.98 against 1.05).
- **What the defense allows**: helps passing yards (68.5 against 68.9) and rushing yards
  (25.3 against 25.6).
- **Defense against each position** (Nov 3, 2026): holdout RMSE WR receiving yards 33.394 →
  33.350, RB rushing yards 38.022 → 37.975, QB passing yards 88.81 → 88.48, each 3+ SE.
- **PFF route and snap share** (Nov 4, 2026): walk-forward receiving-yards RMSE 31.435 →
  31.418 on 2017-19 (3.7 SE) and 30.179 → 30.057 on 2021+ (10.1 SE); better at the 2025
  lines and on the floor rungs too.
- **Quarterbacks on teams projected to lose by more than 7** (Nov 19, 2026, provisional, Ryan's call on a
  7-of-8 trade-off; `experiments/chatgpt_player_changes_test.py`, FEATURES.md "The ChatGPT review's
  follow-ups"): passing yards come down 2.871 yards for each point of projected losing margin beyond 7
  (`players.underdog_qb`, constants in `data/cfb/qb_underdog.json`). Starters' RMSE 88.30 → 86.47 on
  2021-25 (8.3 SE); on the affected games the projections had run 30.6 yards high (4.3 after). The 2024
  lines were better and the 2025 lines level. Applies from the 2026 season, after every fit; pass
  attempts, completions and touchdowns are untouched. Rechecked in January on 2026 alone.
- **Who plays**: built into which players are projected, so it cannot be removed on its
  own; as a game-model feature the same box-score signal added nothing (CFB_FEATURES.md).

- **Backup-QB starter pick** (tested Nov 6, 2026, `experiments/cfb_backup_qb_pick_test.py`: not
  kept). The NFL board's fix (when last game's starter is out, start the backup with the most
  recent passes) and two other versions, on games where last game's starter had no stat:
  none beat the current "largest share" pick (best tuning version, recent passes: right 50.1% →
  50.1% on 2017-19, 45.7% → 45.1% on 2021+, starter passing-yards RMSE slightly worse). In college
  the pool before kickoff holds only quarterbacks with a stat in the previous game, so the
  unknown-rookie problem the NFL fix solved hardly comes up; the actual starter is in that pool
  only about half the time, and the current pick already finds him almost every time he is.
  Live, the daily starting-QB list covers most of these games.

## Limits

- No injury report: a player who misses a game without missing the one before is
  projected anyway, and a returning starter is not projected until he plays.
- Transfers and freshmen have no line until their first game for the team.
- Positions come from ESPN game rosters; players with no listing are placed by usage.
- Prop lines (corrected Dec 4, 2026): DraftKings and FanDuel college props come from The Odds API
  (a paid source, the same plan as the NFL props). Live prices have been logged since Nov 7, 2026
  (`data/props/cfb_prop_log.csv`, weeks 10 on, by the **College props** Action, `cfb-props.yml`), with
  2023-2025 history from the backfill (`data/props/history_cfb/`). The college Props section and the
  Parlays page price against them; PROPS.md ("The college Props section") and FEATURES.md ("College
  props against real lines") have the detail.
