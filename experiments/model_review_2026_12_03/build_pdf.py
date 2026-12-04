import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, KeepTogether)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch

OUT = WORK+"/../Model Review Dec 3 2026.pdf"
ss = getSampleStyleSheet()
B = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=10.5, leading=14, spaceAfter=4)
SM = ParagraphStyle("sm", parent=B, fontSize=9, leading=11.5)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=17, spaceAfter=8, textColor=colors.HexColor("#1b2a3a"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#1b2a3a"))
H3 = ParagraphStyle("h3", parent=B, fontName="Helvetica-Bold", fontSize=10.5, spaceBefore=4, spaceAfter=2)
BUL = ParagraphStyle("bul", parent=B, leftIndent=14, bulletIndent=4, spaceAfter=2)
TC = ParagraphStyle("tc", parent=B, fontSize=9, leading=11, spaceAfter=0)
TCB = ParagraphStyle("tcb", parent=TC, fontName="Helvetica-Bold")

GRADE_COL = {"A": "#2e7d32", "B": "#558b2f", "C": "#9e9d24", "D": "#e65100", "F": "#c62828", "I": "#546e7a"}

s = []
def p(t, st=B): s.append(Paragraph(t, st))
def h1(t): s.append(Paragraph(t, H1))
def h2(t): s.append(Paragraph(t, H2))
def h3(t): s.append(Paragraph(t, H3))
def bl(items):
    for t in items: s.append(Paragraph(t, BUL, bulletText="•"))

def table(rows, widths, header=True, grade_col=None, font=TC):
    data = []
    for i, r in enumerate(rows):
        data.append([Paragraph(str(c), TCB if (header and i == 0) else font) for c in r])
    if grade_col is not None:
        for i, r in enumerate(rows[1:], start=1):
            if str(r[grade_col]).strip()[:1] in GRADE_COL:
                data[i][grade_col] = Paragraph(f'<font color="white"><b>{r[grade_col]}</b></font>', TC)
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0bec5")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3eaf0")))
    if grade_col is not None:
        for i, r in enumerate(rows[1:], start=1):
            g = str(r[grade_col]).strip()[:1]
            if g in GRADE_COL:
                st.append(("BACKGROUND", (grade_col, i), (grade_col, i), colors.HexColor(GRADE_COL[g])))
    t.setStyle(TableStyle(st))
    s.append(t)
    s.append(Spacer(1, 6))

def part(num, title, grade, conf, good, bad, change, docs):
    h2(f"{num}. {title}")
    p(f"<b>Grade: {grade}</b> &nbsp;&nbsp; Confidence: {conf}")
    h3("What it does well"); bl(good)
    h3("What it does badly"); bl(bad)
    h3("The one change that would help most"); p(change)
    h3("Docs vs what is live"); p(docs)

# ---------------- Cover ----------------
h1("Prediction System Review: Honest Grades")
p("Football (NFL, CFB) and basketball (NBA, college), plus Prop Ladder. Reviewed Dec 3, 2026. Read-only: nothing in the repos, boards or scheduled tasks was changed, and no Odds API credits were used.")
h3("How this was done")
bl([
    "Four separate reviewers, started fresh with only the repos, the stored data and the grading rules, graded the 16 parts. None had this Project's chat history. Each recomputed every number from code and data. Project docs were used only as a map of what was tested.",
    "I then checked their headline findings myself, reran key scripts, and note below where I see things differently.",
    "Grades measure the system against the market (closing line, books' no-vig price, Pinnacle where available), not win rate. Everything is out of sample: the 2026 live season, or seasons a piece was not tuned on.",
    "<b>Grade scale.</b> A: beats the market by 2+ standard errors (SE). B: beats it by 1+ SE. C: no measurable difference. D: worse by 1+ SE, or a known bug distorts it. F: worse by 2+ SE, or broken. Incomplete: too few results to tell.",
    "“±” numbers are one standard error. ROI is per 1-unit bet: multiply by 10 for $10 units. Brier and log loss: lower is better, so “model minus books = +0.009” means the model is worse.",
])
h3("The short version")
p("Nothing in the system beats the market at the moment you would bet it, in either sport. The one real signal is that early-week football lines tend to move toward the model. The record-keeping is accurate. The weakest spots are the Prop Ladder's “true probability”, the player-prop prices, both basketball game models, and a testing process that applies more changes than it proves. A bug means the college stacked margin has never reached the board.")
s.append(PageBreak())

# ---------------- Scorecard ----------------
h1("Scorecard")
rows = [["#", "Part", "Grade", "Conf.", "One-line reason"],
 ["1", "NFL game model", "C", "Med", "Level with the market at bet time (spread Brier +0.0027 ± 0.0020). Early lines move toward it (+0.79 ± 0.32 pts)."],
 ["2", "CFB game model", "C", "Med", "Level with the line; totals weight slightly worse (2.5 SE). Stacked margin never reaches the board (D)."],
 ["3", "NFL player projections and props", "F", "High", "3.0 SE worse than DK/FD on 3,448 lines. Receiving and rushing run low."],
 ["4", "CFB player projections and props", "D", "Med", "2.2 SE worse than the books on unseen games. Projections run high. The capped nudge is level (C)."],
 ["5", "Rung and floor pricing", "C", "High", "RUNG_CAL is accurate above 50% but adds nothing over a flat margin. Floor rungs return -3.1%."],
 ["6", "Parlays page / same-game links", "C / Inc.", "Med", "Leg chances run 0.5-1.1 pts high. The same-game links have no live record."],
 ["7", "Recommended list (6 tracks)", "Incomplete", "High", "3-67 graded picks per track. Two tracks record no CLV, so they can never meet their own rule."],
 ["8", "Betting strategies", "Mixed", "Med", "Teasers Inc.; agreed unders C; Pinnacle reference C (NFL) / D (CFB); boosts Inc.; wind unders B (n=17)."],
 ["9", "NBA game model", "F", "Med", "Model worse than the line by 2.4 SE; totals biased +5.7 pts. The board shows the line, so in effect C."],
 ["10", "NBA projections and prop picks", "D", "Med", "Projections equal the line (C). Picks 220-220; the model part is 3.4 SE worse. Matchup grade has no detectable effect."],
 ["11", "NBA matchup page", "A- / none", "Med", "Data accurate to box scores. No predictive value shown."],
 ["12", "College basketball", "D", "Med", "Game model 0.51 ± 0.16 pts worse than the line, ATS -13%. Player projections beat season average (B-)."],
 ["13", "Prop Ladder", "F", "High", "-6.4% ± 1.9% on 23,147 plays. “True probability” runs about 2 pts high. Sweet spot lost every backtest season."],
 ["14", "Data feeds and scheduled tasks", "C / D", "Med-high", "Football C: game feeds solid, prop feeds unwatched. Basketball D: 15% of NBA games never reached the board."],
 ["15", "Testing process", "D", "Med-high", "54% of the 41 applied changes did not pass the keep rule. Rechecks are contaminated. Docs graded C-."],
 ["16", "Records and grading", "B", "High", "Settlement exact (0 mismatches). Minor: no-snap zeros, stat corrections, CLV coverage gaps."],
]
table(rows, [0.35*inch, 1.6*inch, 0.95*inch, 0.75*inch, 3.85*inch], grade_col=2)
s.append(PageBreak())

# ---------------- Verdict ----------------
h1("Overall verdict")
h2("1. Does it beat the closing line or make money today?")
table([["Sport / product", "Answer", "Why"],
 ["NFL game lines", "No (at bet time); can't tell yet (early lines)", "At the current line the board is no better than the market, and the weight the model earned in 2026 is -0.40 ± 0.49. Lines did move toward the model early in the week (+0.79 ± 0.32 pts on 2+ point gaps), but that hasn't shown up as CLV net of vig. Ledger CLV +0.96% ± 1.22% (n=186)."],
 ["NFL props", "No", "The model's chances are 3 SE worse than DK/FD. Flags are off, so no money is at risk."],
 ["CFB game lines", "Can't tell yet", "Ledger CLV is slightly positive: +0.54% ± 0.45% on raw no-vig, or +1.01% ± 0.48% on the recorded method. Neither is 2 SE, and ROI is within noise. Lines move toward the model early (+1.04 ± 0.20 pts)."],
 ["CFB props", "No", "2.2 SE worse than the books on unseen games."],
 ["NBA", "No", "Game model and prop-pick model are both worse than the market by 2+ SE."],
 ["College basketball", "No", "Game model ATS 160-191 (-13% ± 5.1%). The line drifts toward the model by +0.31 ± 0.075 pts, which is far smaller than the vig."],
 ["Prop Ladder", "No", "Loses money: -6.4% ± 1.9% (9-book log), -9.9% ± 1.7% (earlier log). I reran this myself."],
], [1.4*inch, 1.4*inch, 4.7*inch])

h2("2. Strongest and weakest parts")
p("<b>Strongest</b>")
bl(["<b>Early-week football information.</b> In both NFL and CFB, lines move toward the model when it disagrees by 2+ points (CFB 4-5 SE). That is real information, just not yet enough to beat the vig.",
    "<b>Records and settlement.</b> Every graded game row re-settled with 0 mismatches against independent scores. 27,329 NFL prop rows re-graded with 0 mismatches. 88/88 NBA and 358/358 college basketball finals match.",
    "<b>Data accuracy on the stats pages.</b> NBA shot zones match box scores to within about 1%. NFL starting QB was right in 192 of 196 team-games. Rung pricing is accurate above 50%."])
p("<b>Weakest</b>")
bl(["<b>Prop Ladder.</b> It labels plays “true probability” and “+EV”, but those plays lose about 6% across 23,000 of them, and the project's own 3.5-million-rung backtest says the same.",
    "<b>Player-prop model prices (NFL, CFB, NBA).</b> The books' own line is a better forecast than the model in every league.",
    "<b>Basketball game models.</b> NBA and college are both measurably worse than the line this season."])

h2("3. What you should stop doing")
bl(["<b>Stop treating Prop Ladder “+EV” plays or the sweet spot as an edge</b> until a pre-set test passes. The sweet spot is -4.0% ± 0.7% in the backtest (losing in every season) and -2.3% ± 4.2% live.",
    "<b>Stop applying trade-offs to the live boards between rechecks.</b> 22 of the 41 changes applied since late October did not pass the keep rule. Put them in a “waiting” state with a shadow column instead.",
    "<b>Stop betting current-line model sides</b> (NFL and both basketball models). The model's value is early in the week, not at the current price.",
    "<b>Slow the volume of new tests and scans</b> (153 dated tests in five weeks, 140+ factor-scan files, 262 experiment scripts). That pace finds noise faster than the data can rule it out."])

h2("4. Top five fixes, in order")
table([["#", "Fix", "Effort"],
 ["1", "Prop Ladder: rename “true probability” / “+EV”, or shrink each band by its measured gap. Show the backtest on the page and correct the false “untested” label.", "Small (a day)"],
 ["2", "College stacked margin: fix <i>with_market</i> or switch STACK_MARGIN off. Make the whats_live check fail when a listed flag doesn't change the board. Add the missing rows (NFL six-season passing history, college basketball blend).", "Small-medium"],
 ["3", "Shadow logging: for each provisional flag, log the board's number with the flag off. Rewrite the January rechecks so they score only data no fit or decision has seen.", "Medium (a few days)"],
 ["4", "Prop pipeline reliability: closing prop snapshots for every game (60% of NFL games have none), refreshed prices, prop coverage on the status page and Watchdog, void no-snap props. For basketball, let the pre-tip loop freeze the archive and read props.", "Medium"],
 ["5", "Fix projection levels (NFL skill players run low, CFB high, NBA totals +5.7 high). Until each beats the books, show the books' no-vig chance or a capped blend, not the model's own chance.", "Medium-large"],
], [0.3*inch, 5.9*inch, 1.3*inch])
s.append(PageBreak())

# ---------------- Parts ----------------
h1("Part-by-part findings")
p("Football games and betting (parts 1-2, 5-8) come from reviewer A, football players, feeds and records (3-4, 14, 16) from reviewer B, basketball and Prop Ladder (9-13 plus the basketball halves of 14 and 16) from reviewer C, and the process audit (15) from reviewer D. Numbers come from the 2026 live season unless stated.", SM)

part(1, "NFL game model (sides, totals, moneylines)", "C", "medium",
 ["Board vs market on 98 live games: total Brier -0.0002 ± 0.0004 (level), spread +0.0027 ± 0.0020, win +0.0014 ± 0.0013. Essentially the market.",
  "Early lines move toward the model: +0.79 ± 0.32 pts on 2+ point gaps (n=52; 48% toward, 21% away).",
  "Wind tier: CLV +5.4% ± 3.1% (n=17).",
  "Week 18 market-only logic is correct in code."],
 ["The raw model alone is clearly worse than the market (spread Brier +0.0228 ± 0.0088).",
  "On the bets it flags, the model's chances are worse than the close (Brier +0.0102 ± 0.0051, n=203). The edges it flags are mostly overconfidence.",
  "Friday weight 0.156: since Nov 19 it beats the 0.29 weight by 0.117 ± 0.065 pts but loses to the market alone by 0.137 ± 0.076. Its season fits for 2018-25 include four zeros.",
  "Board haircut: of a claimed 5.1% EV, 0.2% was realized."],
 "Set the model's weight to 0 for current-line NFL sides and moneylines (as Week 18 already does) and keep the model for early lines. This needs a pre-set test.",
 "README weights are correct (15.6% Friday, 29% fallback, 20.5% early). The board page's “how it works” text leads with 29%.")

part(2, "CFB game model (sides, totals, moneylines)", "C on results; stacked margin D", "medium",
 ["Board vs market on 377 live games: margin MAE -0.026 ± 0.054, spread Brier -0.0006 ± 0.0015, win Brier -0.0014 ± 0.0011. Level, slightly better.",
  "Lines move toward the model: +1.04 ± 0.20 pts on 2+ gaps (n=218), +1.53 ± 0.28 at 3+.",
  "Model-tier ledger: CLV +0.95% ± 0.81% (n=106), ROI +10.9% ± 9.3%.",
  "The Pinnacle anchor is mechanically correct."],
 ["<b>The stacked margin (STACK_MARGIN, live since Nov 19) never reaches the board.</b> <i>with_market</i> overwrites it for every game with a line, not only Pinnacle-anchored ones. All 1,642 live current-line rows since Nov 20 match the plain 0.303 blend. No bet, Recommended pick or Parlays leg has ever used it. I confirmed this in the code.",
  "The 5% totals weight is worse than the line: total Brier +0.0005 ± 0.0002 (2.5 SE).",
  "Price tier: CLV -0.09% ± 0.55% (n=137), ROI -8.9% ± 7.5%.",
  "Best Bets spreads were taken at retail prices that closed near Pinnacle's 50%: CLV -2.92% ± 0.11% (n=202)."],
 "Fix <i>with_market</i> to respect the stacked number, or switch STACK_MARGIN off. Either way, correct whats_live.json, the page text and the January recheck. Consider a 0 totals weight at the current line (needs a pre-set test).",
 "whats_live.json, CFB_FEATURES.md and docs/cfb/data.json (“stacked”: true) all say the stack is live. It is not.")

part(3, "NFL player projections and props", "F as a price vs the market (D as a display)", "high",
 ["“Typical” is close to 50/50: receiving 50.6%, rushing 49.1%.",
  "Every-game floors clear 84-92% of the time.",
  "Settlement of 27,329 prop rows re-graded with 0 mismatches.",
  "Flags are rightly off (FLAGS_ON = False), so no money rides on these prices."],
 ["On 3,448 live DK/FD main lines (weeks 8-12), Brier is +0.0089 ± 0.0030 worse than the books (3.0 SE), and log loss is 3.4 SE worse. I reran this and got the same numbers.",
  "Projections run low: receiving yards land 3.70 ± 1.16 above the projection. The model's average P(over) is 0.433, the books' 0.486, and the actual over rate 0.476.",
  "The book line is a better point forecast for rushing yards, carries, completions, attempts and passing yards.",
  "Rungs the model rated 80%+ hit 86.6% against the books' 89.8%; betting them returned -4.9% ± 1.9%.",
  "Prices are frozen at the Wednesday open: 11-17% of main lines had crossed to the other side of the book line by game day."],
 "Show the books' no-vig chance (or a capped blend) as the prop price, and fix the projection level. The repo's own trace found the cause: calibration fitted on who-played shares is applied to the wider expected-set shares.",
 "PROPS.md says pricing happens on the 12:47 UTC run (actual times range from 00:36 to 22:51 UTC). It also describes refresh rows that have not run yet (the fix merged Dec 4 01:16 UTC).")

part(4, "CFB player projections and props", "D for the model; the capped nudge C", "medium",
 ["The Parlays nudge (w = 0.2, capped at 3 pts) is level with the books on unseen games: -0.00039 ± 0.00046 (n=1,898).",
  "Floors clear 81-86% of the time.",
  "The Questionable play rate (~0.63) is close to the 66% assumed."],
 ["The model alone is +0.0059 ± 0.0027 worse than the books after Nov 13 (2.2 SE). Rushing yards are the worst, at +0.0120 ± 0.0057.",
  "Projections run high: passing yards -7.78 ± 2.31 and receiving -2.59 ± 0.39. Typical is reached only 45.8% of the time for receiving and rushing.",
  "Questionable/GTD players who play take smaller roles: actual volume was 0.45 ± 0.09 of the shaded projection (low confidence; small sample).",
  "College prop CLV can't be measured: the stored “close” is a median 290 minutes before kickoff."],
 "Fix the college projection level first. Until the model alone beats the books, it should have no say beyond the capped nudge.",
 "CFB_PLAYERS.md says there is “no free source of college props” (stale: 43,042 DK/FD rows logged since Nov 7) and that rushing runs low (it runs high in 2026).")

part(5, "Rung and floor pricing (RUNG_CAL, floors strategy)", "C", "high",
 ["RUNG_CAL is accurate above 50% on 18,553 out-of-sample 2026 NFL rungs (for example 0.662 predicted vs 0.663 hit in the 65-80% band).",
  "Floors are shown for display only, which is correct."],
 ["Below 50% it runs 1-2 pts low (20-35% band: 0.237 vs 0.255, about 2.6 SE).",
  "It is no better than a flat 10% margin (Brier -0.00005 ± 0.00006). The Parlays page's model nudge on rungs adds nothing.",
  "Betting under-floor rungs: 298 rungs, hit 82.1% vs 84.7% implied, ROI -3.05% ± 2.18%.",
  "CFB_RUNG_CAL can't be tested: there is no graded college props results file."],
 "Refit RUNG_CAL on 2025+2026 (or use a flat margin) and drop the rung nudge.",
 "Matches the code.")

part(6, "Parlays page and same-game links", "C; same-game links Incomplete", "medium",
 ["Same-game method is sound: a Gaussian copula with fitted pair correlations, and nested TD pairs handled. Pricing is conservative.",
  "2026 side/total pairs all fall within 1.5 SE of the fitted table."],
 ["Logged leg chances run 0.5-1.1 pts above the books' vig-in chance (NFL prop legs: said .543, won .522).",
  "NFL legs +3.95% ± 3.24% (props -2.2%); college legs -1.75% ± 2.11% (n=2,512). The rows overlap, so the true SEs are larger.",
  "The Parlays record contains no same-game parlays, so the links have no live record at all."],
 "Log the top same-game suggestions so the links get a record.",
 "Matches the code.")

h2("7. Recommended list (each track)")
p("<b>Grade: Incomplete for all six tracks</b> &nbsp;&nbsp; Confidence: high")
table([["Track", "Graded", "W-L", "ROI", "$ at $10", "CLV"],
 ["CFB spread (open)", "67", "38-29", "+8.0% ± 11.6%", "+$53.90", "-0.64% ± 0.95%"],
 ["CFB total (open)", "46", "24-22", "-0.3% ± 14.2%", "-$1.30", "-1.01% ± 1.30%"],
 ["NFL spread (open)", "20", "10-10", "-5.5% ± 21.7%", "-$10.90", "-2.54% ± 3.53%"],
 ["NFL price agree", "16", "11-5", "+39.9% ± 25.4%", "+$63.90", "+3.81% ± 2.68%"],
 ["NFL Wong teaser", "3", "2-1", "+22% ± 61%", "+$6.70", "none recorded"],
 ["NFL prop under (held)", "36", "23-13", "+14.9% ± 14.8%", "+$53.60", "none recorded"],
], [1.5*inch, 0.6*inch, 0.6*inch, 1.3*inch, 0.9*inch, 1.4*inch])
bl(["<b>Well:</b> settlement is exact, and the rolling total is honest.",
    "<b>Badly:</b> ROI needs about 1,400 picks to show a 5% edge at 2 SE; CLV needs about 60-100. On CLV, both college tracks already show they are not beating the close by 2%. The prop-under and teaser tracks record no CLV, so they can never meet their own review rule. One teaser spans two weeks (picked before the Dec 3 fix).",
    "<b>One change:</b> record CLV for prop and teaser picks, and judge every track on CLV first.",
    "<b>Docs:</b> match the rules, including the Dec 3 changes."])

part(8, "Betting strategies", "Mixed (see below)", "medium",
 ["<b>NFL wind unders: B (low confidence).</b> CLV +5.4% ± 3.1%, ROI +68% ± 15% (n=17). Pinnacle moved toward these bets.",
  "<b>Model-agreed unders: C.</b> The selection is worth about +3.5 pts of CLV over all unders (-0.07% vs -3.55%) but doesn't beat the close. Holding the track was right.",
  "The boost math on the page is correct (payout, break-even, capped quarter-Kelly)."],
 ["<b>Wong teasers: Incomplete.</b> 7 qualifying legs graded live (6-1); about 230 are needed. The 79.3% history could not be recomputed (no historical lines on disk).",
  "<b>Pinnacle as the reference: C (NFL), D (CFB).</b> College price bets: CLV -0.09% ± 0.55%, ROI -8.9% ± 7.5%, and Pinnacle moved against them by -1.74% ± 0.55%. “Beats Pinnacle” mostly means Pinnacle's number was stale.",
  "<b>Profit boosts: Incomplete.</b> No boosted bet is logged anywhere, so their value can't be measured.",
  "ledger_discovery.csv (NFL and CFB) is documented as an append-only log, but it doesn't exist and no workflow commits it."],
 "Log every boosted bet (book, boost %, price, result). Boosts are probably your clearest real edge, and right now nothing records it.",
 "Discovery-ledger docs describe files that don't exist.")

part(9, "NBA game model (spreads, totals, win chance)", "F for the model's numbers; C in effect (the board shows the line)", "medium",
 ["The live spread weight is 0 (LIVE_SIDE_WEIGHT = 0.0, confirmed), so bad model spreads don't reach bets.",
  "Win chance read from the spread beats the raw model (Brier 0.2318 vs 0.2486). The Dec 3 change is in the right direction (Incomplete: 0 games graded since)."],
 ["Spreads: miss 10.11 vs the line's 9.45 (worse by 0.66 ± 0.28). The model's side went 41-47. When 5+ pts off the line: 2-6.",
  "Totals: miss 17.05 vs 14.55 (worse by 2.50 ± 0.58). The model sits 5.7 pts above the line on average.",
  "Win chance vs no-vig: Brier +0.0211 ± 0.0085.",
  "The 2021-26 backtest agrees: 10.67 vs the close's 10.49."],
 "Pull or flag the model's own total until its bias is fixed. It is still shown beside the line.",
 "README and CONVENTIONS match. The pipeline docstring (lines 8-9) is stale.")

part(10, "NBA player projections and prop picks", "Projections C; picks D; matchup grade Incomplete", "medium",
 ["Projections are as accurate as the prop line (points miss 5.02 vs 4.98).",
  "Picks have run on both slates since the fix (72 on Dec 2, 26 on Dec 3).",
  "At DK/FD/Kalshi: 106-97, +2.3% ± 6.9% (n=203)."],
 ["440 graded picks went 220-220 (-1.2% ± 4.8%). The blend said 53.9%; picks won 50.0%.",
  "The model part is 3.4 SE worse than the market (it said 63.6% on picks that won 50%).",
  "Results don't line up with the claimed edge size. There is no closing price, so no CLV.",
  "Matchup grade moves projections by about 0.09 pts on average. Live correlation with results is about 0 ± 0.07.",
  "Dec 2: two 7 PM games were missed because of build timing."],
 "Log closing prices for picks so CLV can be measured. Until then, about 1,000-4,000 picks are needed to judge the record.",
 "README lines 363-364 still describe the old card labels and contradict the Dec 3 section.")

part(11, "NBA matchup page", "Accuracy A-; predictive value none shown", "medium",
 ["Shot-zone totals for all 44 players checked match hoopR box scores (FGM and 3PM exact; FGA +0.5%).",
  "Grades are labelled “Not proven”, which is right."],
 ["Grades show no live relationship with results (820 cards).",
  "The shot-zone fit had zero effect in its own test."],
 "Label the Best/Toughest list as descriptive only.",
 "Matches.")

part(12, "College basketball", "Game model D; player projections B-", "medium",
 ["Player projections beat the season average: points -0.103 ± 0.013, rebounds -0.083 ± 0.006.",
  "The line moves toward the model by +0.31 ± 0.075 pts (4.1 SE). This is the only real positive in basketball, and worth a pre-set test of betting the model at open."],
 ["Game model: miss 0.51 ± 0.16 worse than the line. Model's side 160-191 (-13% ± 5.1%). This season's earned weight is -0.30 ± 0.10.",
  "Betting the model at the first line still went 169-185 (-8.9%).",
  "The three-formula blend (picked from 7) is not on the provisional list."],
 "Don't show the college model's side as a lean until a pre-set open-line test passes.",
 "The README holdout table is stale (for example the weight is 0.10 in the README vs 0.121 ± 0.031 in the current backtest).")

part(13, "Prop Ladder", "F", "high (calibration), medium (ROI)",
 ["Settlements are correct: 96% matched by name and date, and no did-not-play is graded.",
  "Kalshi plays alone are about break-even (+0.9% ± 2.9%)."],
 ["23,147 graded plays: ROI <b>-6.4% ± 1.9%</b> (the page shows ± 1.2% because it treats plays as independent). Won 51.3%, “true probability” said 53.4%. DraftKings -10.3%, FanDuel -9.1%.",
  "“True probability” is less accurate than the book's own vigged price on the plays it flags, and it is overstated in 9 of 10 bands. I reran this: every log (9-book, earlier, Pinnacle, wide) loses 8-12%, and the stated chance exceeds the win rate by 3-5 pts in every sport.",
  "The project's own backtest (3.47M NBA rungs): all +EV plays -7.0% ± 0.4%; sweet spot -4.0% ± 0.7%, losing in every season.",
  "The page's “CLV” compares its own number with itself. plays.html says “Untested so far”, which is false."],
 "Rename “true probability” and “+EV”, or shrink each band by its measured gap. Show the backtest result on the page.",
 "Labels on index.html and plays.html overstate what has been shown.")

part(14, "Data feeds and scheduled tasks", "Football C; basketball D", "medium-high",
 ["Football board builds never went longer than about 25 h without a run. Market-line snapshots have a median gap of 1.5-3.3 h.",
  "NFL starting QB right in 192 of 196 team-games (two genuine misses, 1%).",
  "Basketball: the input guard and tests are good practice. Dec 3 was a clean slate."],
 ["<b>NFL prop closes:</b> 43 of 72 games (60%) have no closing prop snapshot (week 10: none).",
  "<b>Silent failures:</b> the Dec 3 props run got an empty response and logged nothing. The Recommended props step crashed on every run until Dec 3. The status page and Watchdog watch none of the prop pipeline.",
  "nfl/UPDATE_LOG.md: PFR standings fetch failed in 37 of 65 runs; referees blank in 55.",
  "<b>Basketball:</b> 18 of 120 NBA games never reached the board (late builds). Prop lines were missing on Nov 30 and Dec 1. Past-night grades used snapshots 6+ hours old for 16 of 102 NBA and 141 of 447 college games."],
 "Football: add prop coverage to the status page and Watchdog, and move the closing trigger off GitHub cron. Basketball: have the reliable pre-tip loop read props and freeze the archive.",
 "PROPS.md timing is wrong (see part 3).")

part(15, "Testing process", "D (docs graded separately: C-)", "medium-high",
 ["The written keep rule is good, and nulls are reported honestly: 81 of 153 tests are recorded as failures.",
  "Clean passes exist: college QB rushing shift (3.2 SE), NFL PFF passing pair, NBA threes by attempts, NFL QB same-game links."],
 ["See the process audit page below."],
 "Make “applied” mean “measured live”: shadow-log every provisional flag, fail the check when a flag doesn't change the board, and stop applying trade-offs between rechecks.",
 "See the known-issues page.")

part(16, "Records and grading", "B", "high",
 ["Every graded football game row re-settled with 0 mismatches against the dashboards' independent scores (NFL 209, college 619, Best Bets, Recommended).",
  "27,329 NFL prop rows re-graded: 0 mismatches. Kneel-downs and early exits are handled correctly.",
  "NBA 88/88 and college basketball 358/358 finals match. The prop-picks record reproduces exactly."],
 ["21 NFL player-games with no offensive snap (64 rows) were graded as zeros where the books would void. This slightly flatters the model's under lean.",
  "CLV uses a key-number curve rather than raw no-vig. On 52 NFL moneylines it differs by 0.76 pts on average (up to 3.17).",
  "Prop Ladder stat corrections after the 4-hour read are never re-checked (about 19 flipped results).",
  "Results-page SEs treat correlated plays as independent."],
 "Void props for players with no offensive snap, and store raw Pinnacle no-vig next to the curve-adjusted close.",
 "Matches, apart from the Prop Ladder SE display.")
s.append(PageBreak())

# ---------------- Process audit ----------------
h1("Process audit")
h2("Tests since October 2026")
table([["", "Rows", "Passed", "Failed", "Trade-off / mixed", "Lead / forward-only"],
 ["Football", "139", "28", "72", "35", "4"],
 ["Basketball", "14", "1", "9", "4", "0"],
 ["Both", "153", "29", "81", "39", "4"]], [1.3*inch, 0.8*inch, 0.9*inch, 0.9*inch, 1.5*inch, 1.5*inch])
table([["How the 41 applied model changes went live", "Count", "Share"],
 ["Passed the rule in force", "19", "46%"],
 ["Trade-off applied on your call", "18", "44%"],
 ["Passed only after a choice made once results were in", "3", "7%"],
 ["Flat test, applied anyway (NFL OL name match)", "1", "2%"],
 ["<b>Applied without passing</b>", "<b>22</b>", "<b>54%</b>"],
 ["Since the Nov 11 rule only: not passed", "14 of 21", "67%"]], [4.5*inch, 1.2*inch, 1.0*inch])
p("Counts depend on how tests are grouped; another reviewer might land at 145-165 rows. The applied counts are firmer, because each was checked in the code.", SM)

h2("Are the stacked provisional changes better than the model without them?")
p("<b>It can't be measured from what is stored, and it hasn't been measured.</b> Only the final number is logged, with no with/without columns. Two pieces could be replayed:")
bl(["<b>NFL Friday weight:</b> since Nov 19 it beats the old weight (-0.116 ± 0.064 pts), but the market alone beats both (+0.138 ± 0.076). Its honest value can't be told apart from 0.",
    "<b>College stacked margin:</b> it isn't on the board at all (bug).",
    "<b>What it would take:</b> shadow columns per flag going forward, or a rebuild of the 2026 player tables with all flags off using 2025-fitted parameters. Even then, expect most effects to sit within 1 SE by January. That means “unproven”, not “keep”."])

h2("Risk of fitting to noise: high")
bl(["<b>Bypass rate.</b> In simulation, a change with no real effect comes out “better on all but one measure” 2-12% of the time, two to five times as often as it passes the full rule. Applying those trade-offs lets back in most of the noise the rule was built to stop.",
    "<b>Versions picked after seeing results:</b> market residual (1 of 4), college passing-TD map (1 of 5 stats), college basketball blend (1 of 7), NFL carries (1 of 7), role-change split by stat afterwards, and WOPR standing (built the day WOPR failed).",
    "<b>One holdout reused by well over a hundred tests</b>, as CONVENTIONS itself says.",
    "<b>Contaminated rechecks.</b> Role-change and the NFL prop parameters are fitted through 2026 but rechecked on 2026. The college passing-TD map was decided on 2026 weeks 10-13 and is rechecked on the full 2026 season. The six-season passing history was looked at before its plan was written.",
    "<b>Tiny effects:</b> most gains are 0.0002-0.003 Brier or 0.1-0.3 yards."])
p("<b>Reviewer D recommends switching these off before January:</b> the college stacked margin, the NFL OL name match, the NFL six-season passing history, the role-change prop spread, the college passing-TD map, NFL win chance C, and listing the college basketball blend. <b>My view:</b> I agree on the first three (inert, flat, or unlisted with data seen beforehand). For the other four, rewrite their January rechecks so they score only unseen data, and decide then rather than now.")

h2("Complexity: past what one person can maintain")
bl(["27,249 lines of model code; 37,962 lines of experiment code (more than the model); 812 module-level settings; about 33 provisional changes live.",
    "70 GitHub workflows (63 cron lines). 20 are probes or logs that no test uses yet.",
    "The stacked-margin bug sat for two weeks through the whats_live check, smoke tests and two later tests that described it as live.",
    "Complexity with no measured benefit: STACK_MARGIN, ALIAS_GROUPS, the NBA win_prob triple while the side weight is 0, the totals model behind a 5% cap, and about 14 Nov 4-10 changes with no listed off switch."])
s.append(PageBreak())

# ---------------- Known issues ----------------
h1("Known issues: confirmed or refuted")
table([["Claim", "Verdict", "Detail"],
 ["College stacked margin doesn't reach Pinnacle-anchored games", "Confirmed, and broader", "It reaches no game at all: with_market re-blends every game that has a line. I checked the code myself."],
 ["README says the NFL side weight is 30%", "Refuted", "README correctly says 15.6% / 29% fallback / 20.5% / 0. The board page's text is what leads with 29%."],
 ["NFL props priced at the Wednesday open lag the board", "Confirmed", "11-17% of main lines crossed sides by game day. Week 13 prices are still the Dec 2 open. The refresh fix (PR #514) merged after the last run and is untested. The Dec 3 run logged nothing."],
 ["No prop is currently a bet", "Confirmed", "NFL FLAGS_ON = False (0 of 61,655 rows flagged). College not market-tested. NFL prop-unders track held."],
 ["No piece has passed both the keep rule and its recheck", "True", "No recheck has run yet. The first is Jan 11, 2027. Some rechecks can't be clean as written."],
 ["NBA prop picks fix holds", "Holding so far, not proven", "Dec 2: 72 picks (2 of 11 games missed due to build timing). Dec 3: 26 picks, 3 of 3 games."],
], [2.2*inch, 1.3*inch, 4.0*inch])
h2("New issues the review found")
bl(["NFL six-season passing history (OWN_HISTORY, applied Dec 3) is missing from whats_live.json. The check passes because another row already names the file. Confirmed.",
    "College basketball blend is not on the basketball provisional list. Confirmed.",
    "ledger_discovery.csv (NFL and CFB) is documented but never written to the repo. Confirmed.",
    "64 NFL prop rows for no-snap players are graded as zeros, not voids.",
    "Prop Ladder pages say “untested” and “true probability”; the Results page understates its SE.",
    "No boosted bet is logged anywhere; the Parlays record has no same-game parlays.",
    "Headings contradict their bodies in the bb README (win chance), FEATURES (role-change, OL).",
    "Stale docs: CFB_PLAYERS.md limits, the CBB README holdout table, the NBA pipeline docstring, PROPS.md timing."])

h2("Where I see things differently from the reviewers")
bl(["<b>College ledger CLV.</b> Reviewer A got +0.54% ± 0.45% (raw closing no-vig, DK/FD/Kalshi rows) and reviewer B +1.01% ± 0.48% (the ledger's key-number-curve method, all rows). Both are honest; the gap is the method. Neither reaches 2 SE, so I call it “slightly positive, unproven”.",
    "<b>Applied without passing (54%).</b> The number is right, but those were your informed calls, each presented as a trade-off. The fault is structural, not hidden rule-breaking: there is no shadow measurement to tell whether a trade-off helped.",
    "<b>NFL props F.</b> I agree with the grade for the price. The practical damage is limited because flags are off, but the Props section and Parlays page still show the model's chance, which is worse than the books'.",
    "<b>Switch-off list.</b> See the process audit: I agree on three items and would let the January rechecks decide the other four once they are rewritten."])
s.append(PageBreak())

# ---------------- Business lens ----------------
h1("Business lens")
h2("What a paying customer would get value from today")
bl(["The stats dashboards and matchup pages. The data is accurate (box-score checks, QB starters right 98-99% of the time).",
    "Typical numbers and every-game floors, described as what they are: descriptive, roughly calibrated.",
    "Line-shopping across DK/FD/Kalshi and the boost calculator (correct math).",
    "An honest, exactly settled public record, which is rare in this space. Lead with it, but only once there are numbers worth showing."])
h2("What would hurt credibility if shown as it is")
bl(["Prop Ladder's “true probability” and “+EV” labels on plays that lose about 6%.",
    "Model-based picks presented as edges (Recommended tracks, model sides, NBA prop picks) with records that are flat or negative against the close.",
    "The NBA model total shown beside the line with a 5.7-point bias.",
    "Pages saying a feature is live when it isn't (the stacked margin) or “untested” when it has been tested and failed.",
    "Your stated bar is accurate recommended picks. On today's evidence, no track meets it yet. The product is a strong stats-and-tools site with a predictor still in testing, and it should be described that way."])

# ---------------- Appendix ----------------
h1("Appendix: how each number was computed")
p("All scripts are saved and rerunnable in experiments/model_review_2026_12_03/ in rhyman7/fb-value-board. They read the repos read-only. My own reruns are noted in the parts above.", SM)
table([["Reviewer", "Scripts", "Main data and windows"],
 ["A (football games)", "games_eval, games_close, ledger_eval, weight_2026, stack_check, opener_moves, rung_cal_check, floors_check, parlays_eval, corr_check, recommended_eval, agreed_unders, teaser_check", "fb-value-board frozen archive (NFL wk 6-12, 98 games; CFB wk 8-13, 377 games), forecast_log, ledgers Oct 30-Dec 3, parlays, recommended, teasers, props/prop_log (wk 8-12). Historical backtests not recomputable (no historical lines on disk)."],
 ["B (football players)", "nfl_props_live, nfl_proj_archive, nfl_wk13_lag, nfl_questionable, td_tracker_check, cfb_players, feeds_check, records_check", "prop_log + prop_results (3,448 NFL two-sided main lines), cfb_prop_log (2,532), frozen archives, git history (fb from Nov 27, nfl from Nov 8, cfb from Nov 10), nfl/cfb data/weeks scores, snaps cache."],
 ["C (basketball)", "p09_p12_game_models, p10_prop_picks, p11_matchup_page, p11b_grades_live, p12b_cbb_players, p13_prop_ladder, p13b_pinnacle_clv, p14_coverage, p14_feed_history, p16_records", "bb-value-board archives and lines (88 NBA, 358 CBB games, Nov 17-Dec 1), prop-picks log (440 graded), prop-ladder logs (23,147 plays), hoopR public box scores through Dec 1, blobless clone history (310 commits)."],
 ["D (process)", "whats_live_values, test_sections, test_inventory, nfl_friday_weight_replay, cfb_blend_vs_market_2026, null_pass_rates, complexity.sh, doc_refs", "FEATURES / CFB_FEATURES / PLAYERS / PROPS / bb README dated sections (Oct 27-Dec 3), experiments folders, whats_live.json (both), forecast logs, Monte Carlo (400k draws/setting, seed 0)."],
], [1.2*inch, 2.9*inch, 3.4*inch])
p("Limits: the 2026-27 basketball season is about six weeks old; NFL props cover weeks 8-12; many grades are Incomplete or low-confidence for that reason. No PFF values appear in this report.", SM)

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
    c.drawString(0.6*inch, 0.45*inch, "Prediction System Review - Dec 3, 2026 - read-only review")
    c.drawRightString(7.9*inch, 0.45*inch, f"Page {d.page}"); c.restoreState()

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.6*inch, rightMargin=0.6*inch, topMargin=0.6*inch, bottomMargin=0.7*inch,
                        title="Prediction System Review - Dec 3, 2026", author="Claude")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print(OUT)
