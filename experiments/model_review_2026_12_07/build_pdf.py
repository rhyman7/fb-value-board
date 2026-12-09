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

OUT = WORK+"/../Model Review Dec 7 2026.pdf"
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

W = 7.3*inch
# ---------------- Cover ----------------
h1("Prediction System Review: Re-run (Dec 7, 2026)")
p("Football (NFL, CFB) and basketball (NBA, college), plus Prop Ladder. Fix F1 on the Model Fix Tracker: the Dec 3 review re-run after fixes 0.1-E10, with every grade compared. Read-only: nothing in the repos, boards or scheduled tasks was changed, and no Odds API credits were used.")
h3("How this was done")
bl([
    "Same prompt as Dec 3 (claude/prompt-full-model-review-2026-12-03.md). Four fresh reviewers with no Project chat history graded the 16 parts from the repos and stored data: A football games and betting, B football players, feeds and records, C basketball and Prop Ladder, D the process audit.",
    "They started from the saved Dec 3 scripts (fb-value-board/experiments/model_review_2026_12_03/, fix A10) and corrected or extended them where the data had moved. Three saved scripts had bugs; see the appendix.",
    "I reran the headline numbers myself (NFL game Brier, NFL prop Brier, the Prop Ladder grading rule, the CFB dashboard refresh gap). They reproduce exactly. Where I see a finding differently, it says so.",
    "Grade scale, unchanged: A beats the market by 2+ standard errors (SE); B by 1+ SE; C no measurable difference; D worse by 1+ SE or a known bug distorts it; F worse by 2+ SE or broken; Incomplete = too few results. ± is one SE. Brier: lower is better, so “model minus books = +0.010” means the model is worse.",
    "Most fixes landed Dec 3-5, so only four days of new results exist: NFL week 13 Sunday (about 11-13 games), no graded college games at all, and about four NBA nights. Many “since the fix” slices are tiny. Grades move mainly where a fix changed what is shown or recorded, not where it needs a season of results.",
])
h3("The short version")
p("The fixes worked where they were meant to: labels are honest, the stacked margin is off, NFL prop closes went from 41% to 92% of games, basketball games now reach the board, records reproduce, and no trade-off found after Dec 3 has gone live. What hasn't changed is the bottom line: nothing beats the market at the moment you'd bet it, in either sport. Every model test in Phase E was not kept, and that was the right result. Two grades fell (NFL game model, college basketball) because the reviewers applied the D/F lines strictly to numbers that were about as bad on Dec 3, not because anything got worse. New problems: a Prop Ladder grading bug that graded a player who sat out on another player's stats, the college pipeline missing results and dashboard refreshes over championship weekend, and NFL shadow-column drift still unfixed five weeks before the January rechecks.")
s.append(PageBreak())

# ---------------- Scorecard ----------------
h1("Scorecard: Dec 3 vs Dec 7")
rows = [["#", "Part", "Dec 3", "Dec 7", "Conf.", "Why (Dec 7)"],
 ["1", "NFL game model", "C", "D", "Med", "Board vs market at the current line: spread Brier +0.0032 ± 0.0018 (107 games). Friday weight loses to weight 0 by 0.153 ± 0.058 pts (2.6 SE). Totals C."],
 ["2", "CFB game model", "C (stack D)", "C", "Med", "Stack off and verified (board = plain blend on 2,363/2,363 rows). Spreads level; ML Brier slightly better; totals 2.5 SE worse."],
 ["3", "NFL player projections/props", "F (as price)", "D (prices F)", "High", "Model chance vs books' no-vig +0.0103 ± 0.0028 (3,996 lines, 3.6 SE); week 13 +0.0212 ± 0.0079. Projections C."],
 ["4", "CFB player projections/props", "D", "D", "Med", "+0.0036 ± 0.0024; week 13 +0.0116 ± 0.0043. Live projections run high. C9 not measurable yet."],
 ["5", "Rungs and floors", "C", "C (floors D)", "Med", "RUNG_CAL = flat 10% margin; floors as bets -4.8% ± 2.8%. CFB_RUNG_CAL now gradable."],
 ["6", "Parlays / same-game links", "C / Inc.", "C / Inc.", "Med-Low", "Claimed 2-3 leg value +7.8-16.7% not in results. Same-game pairs record exists (52 NFL pairs, 0 college graded)."],
 ["7", "Recommended list", "Inc.", "Inc.", "Low", "No track at 100 graded. CLV-first rule live; prop-unders track still has no close (0/36)."],
 ["8", "Strategies", "Mixed", "Mixed", "Low-Med", "Pinnacle ref NFL C to B (price tier +2.95% ± 1.83%). Boosts now logged (figures private)."],
 ["9", "NBA game model", "F (C in effect)", "F (market in effect)", "Med", "Model margin MAE +0.53 ± 0.24 vs line; total still +5.8 high but hidden; board shows the line."],
 ["10", "NBA projections/prop picks", "D", "D (proj. C)", "Med", "Picks 319-331, -3.5% ± 4.6%. First CLV: -1.27 ± 0.45 pts vs the books' close (69 picks)."],
 ["11", "NBA matchup page", "A- acc. / none pred.", "B", "Med", "Shot zones match box scores exactly; grades predict nothing (slope 0.24 ± 0.20); now labelled descriptive."],
 ["12", "College basketball", "D (players B-)", "F (players B)", "Med", "Board shows the model's own number: Brier +0.0116 ± 0.0036, ATS 269-331. Line drifts toward model +0.21 ± 0.06."],
 ["13", "Prop Ladder", "F", "F", "High", "-5.8% ± 2.3% on 42,508 plays; CLV vs Pinnacle -1.08 ± 0.13. Labels now honest. New grading bug."],
 ["14", "Data feeds / tasks", "C fb / D bb", "C fb / B bb", "Med", "NFL closes 41% to 92%; NBA games with picks 55% to 15/15. CFB dashboard missed Dec 4-5; CFB week 14 ungraded."],
 ["15", "Testing process", "D (docs C-)", "C-", "Med-High", "No post-Dec 3 trade-off went live. But only 6 of 32 live pieces passed the current rule; uneven January bars."],
 ["16", "Records and grading", "B", "B fb / C bb", "High", "0 mismatches on 32,488 NFL prop rows and all ledgers. Prop Ladder graded a sat-out player on another player's stats."],
]
table(rows, [0.35*inch, 1.4*inch, 0.85*inch, 0.85*inch, 0.72*inch, 3.13*inch], grade_col=3)
p("Grade colour follows the Dec 7 letter. Parts 1 and 12 fell because the reviewers applied the 1-SE / 2-SE lines strictly. On Dec 3 the NFL board was already +0.0027 ± 0.0020 (1.35 SE, a D by the scale) and college basketball's miss was +0.51 ± 0.16 (3.2 SE, an F by the scale). The numbers didn't get worse; the Dec 3 letters were generous.", SM)
s.append(PageBreak())

# ---------------- Which fixes moved which grades ----------------
h1("Which fixes moved which grades")
table([["Part", "Move", "Fixes that moved it", "Fixes that didn't (yet)"],
 ["2 CFB game", "C (stack D) to C", "0.1 + A3 switched the stack off; A4 proves each flag changes output", "E3 (totals weight 0) not kept, so the 2.5 SE totals drag stays"],
 ["8 Strategies", "Pinnacle ref NFL C to B; boosts now measurable", "B2 raw no-vig close; B4 boost log", "Teasers still about 1.3 legs a week: years to grade"],
 ["11 Matchup page", "A-/none to B", "A7 labelled Best/Toughest descriptive", "Grades still predict nothing; no play-type section"],
 ["14 Feeds", "bb D to B; fb close coverage 41% to 92%", "C1 closing clock; C4 pre-tip freeze; C5 tip-time builds; C2 retry; C3 coverage; C7 alerts", "College pipeline: no Watchdog revival for the CFB dashboard or college results; C5 missed Dec 6 afternoon tips"],
 ["15 Process", "D to C-", "0.3 + D3 waiting state; D1 shadow columns; D2 clean windows; D4 switch-offs; A4/A5 whats_live; 0.6 pause", "Legacy trade-offs still live; post-Dec 3 trade-offs have no waiting rows; shadow drift"],
 ["16 Records", "B to B fb / C bb", "B1 no-snap void (0 mismatches); B2; B7 re-settlement; A9 ledger_discovery written", "Prop Ladder last-name grading rule (new bug)"],
 ["3, 4 Props", "no change", "B6/C1 made prop CLV measurable; A8 docs", "E8 NFL Props headline passed tuning but its holdout starts Dec 10; E5, E6, E9 not kept or waiting"],
 ["9 NBA game", "no change", "A6 hid the total; C8 turned market ratings on (MAE 0.66 to 0.53, still worse than the line)", "E7 not kept; model total still in feed JSON and matchup PDF fallback"],
 ["13 Prop Ladder", "no change", "A1/A2 honest labels, clustered SEs, CLV vs Pinnacle; 0.5 paused betting", "E1 shrink not kept; results.html still says “true probability” and “+EV”"],
 ["1, 12 Game models", "C to D; D to F (scale applied strictly)", "None", "E2 (NFL weight 0) and E10 (CBB at the open) not kept"],
 ["5, 6, 7, 10", "no change", "B3, B5, B8 add records", "E4 not kept; too few graded picks"],
], [1.0*inch, 1.3*inch, 2.5*inch, 2.5*inch])
p("Phase E (E1-E10) was ten pre-set tests. One passed tuning and waits for its holdout (E8 NFL Props headline). One waits in shadow (E5 posted-player offset). Every other model fix was not kept. That is the keep rule doing its job: none of the D or F grades could move on Phase E alone.", SM)
s.append(PageBreak())

# ---------------- Parts ----------------
h1("Part by part")
part(1, "NFL game model", "D (totals C)", "Medium: 107 graded current-line games; the direction matches every earlier read.",
 ["Totals are effectively the market: Brier -0.0001 ± 0.0004.",
  "Ledger CLV at DK/FD/Kalshi +1.17% ± 0.79% (223 bets, 75 games), ROI +5.6% ± 5.9%. Almost all of it is the price tier (a book beating Pinnacle): +2.95% ± 1.83% (30). That is line shopping, not the model."],
 ["Spread Brier +0.0032 ± 0.0018 and log loss +0.0065 ± 0.0036 vs the market it starts from (107). Games without a Pinnacle anchor are worst: +0.0063 ± 0.0020 (27). Week 13 and later: +0.0071 ± 0.0032 (12).",
  "The model's earned 2026 weight is -0.69 ± 0.46. Since Nov 19 the 15.6% Friday weight misses by 0.153 ± 0.058 pts more than weight 0 (2.6 SE). Its recheck compares it with the 29% game-day weight, not with 0, so it will pass a test the market beats.",
  "The README's “lines move +0.6 pts toward the model” rests on backfilled rows: 114 of 159 first views. On rows the live board logged it is +0.09 ± 0.22 (72). Opener-tier CLV -3.1% ± 2.6% (42)."],
 "Recheck the Friday weight against weight 0, not against 29%. E2 (weight 0) failed on 2014-18 tuning, so this needs a decision, not a model change: whether 2026's evidence can outweigh history.",
 "README and page weights match the live values (15.6% / 20.5% / 29% fallback). The README doesn't say 15.6% is pooled (per-season fits average 0.235). The +0.6 pts claim needs the backfill caveat.")
part(2, "CFB game model", "C", "Medium: 371-377 graded games; no college game since Dec 3 is graded yet.",
 ["Stacked margin is off and verified: the college margin equals line + weight × (model - line) on 11/11 current cards and 2,363/2,363 rows since Nov 20. It never reached a card, even while “on”.",
  "Spreads level with the market (-0.0006 ± 0.0015); moneyline Brier -0.0014 ± 0.0011 (-0.0025 ± 0.0012 Pinnacle-anchored).",
  "Early lines move toward the model by +0.73 ± 0.16 pts on live-logged rows (211), +1.13 ± 0.22 when 96+ hours out. This is real information."],
 ["Totals worse than the market by 2.5 SE (+0.0005 ± 0.0002) at only a 5% weight.",
  "The early-line moves don't reach the bets: opener-tier CLV +1.0% ± 1.1%; Recommended college spreads at the opener -0.64% ± 0.95%.",
  "Pinnacle moves against college flags after they post: -1.18% ± 0.42% (259, 2.8 SE)."],
 "Find why the early-line drift doesn't show up as opener CLV: bet timing, the price used, or the curve. College totals weight 0 was tested (E3) and not kept, so leave it.",
 "CFB_FEATURES and the page say stacked off. Correct.")
part(3, "NFL player projections and props", "D (prices F, projections C)", "High: 3,996 real DK/FD lines over 84 games.",
 ["Typical reached 0.525 ± 0.024 of the time (552); floors cleared 88.7%. As information they're calibrated.",
  "Records are exact (see part 16), and prop closes now exist for 12 of 13 week-13 games."],
 ["The model's prop chance is worse than the books' raw no-vig on every stat: +0.0103 ± 0.0028 (3.6 SE). Week 13: +0.0212 ± 0.0079. It reads overs low (0.435 vs books 0.496; 48.3% went over).",
  "This is still the chance the Props section shows first (“Ours”). E8 (headline = books' no-vig) passed tuning; its holdout starts with games from Dec 10.",
  "Receiving yards run 3.11 ± 1.11 yd low; week 13 +8.1 ± 1.8.",
  "Friday price vs last pregame board: a mean 1.8 receiving yards off, max 246 passing yards; 13-17% of receiving/receptions props end on the other side of the line. The daily refresh rows exist but never reach the page.",
  "Paper ROI: model side -0.8% ± 2.1%; would-be flags +2.4% ± 3.6%. No prop is a bet (FLAGS_ON False, 0 of 82,787 rows flagged)."],
 "When the E8 holdout is read in January and passes, lead with the books' no-vig. Until then, consider showing the refresh price, not the Friday one (open item 1.6).",
 "PROPS.md, FEATURES.md and whats_live match the code.")
part(4, "CFB player projections and props", "D", "Medium: 2,532 main lines; week 14 not graded.",
 ["Passing yards price equals the books (-0.0002 ± 0.0069). Paper ROI -0.2% ± 2.2%."],
 ["Model vs books +0.0036 ± 0.0024; week 13 +0.0116 ± 0.0043; alternate rungs +0.0026 ± 0.0011 (33,704).",
  "Live weeks 8-13 run high: passing -9.85 ± 3.23, rushing -1.83 ± 0.43, receiving -3.13 ± 0.30 yds. Typical reached 0.45/0.44.",
  "Q/GTD players produce 0.45 ± 0.09 of the shaded volume (E9 tested a fix; not kept).",
  "CLV can't be measured for most rows: 56.7% have no later snapshot than the priced one."],
 "Grade week 14 to see whether C9's rushing/receiving refit closed the level gap, then re-run E8's college piece (waiting, holdout after Dec 5).",
 "CFB_PLAYERS.md is now right about prop lines and rushing. One stale line: “No injury report” under Limits; the board uses Covers and official Q/GTD.")
part(5, "Rung and floor pricing", "C (floors as bets D)", "Medium.",
 ["RUNG_CAL accurate within 1.5 ± 1.0 pts on 32,480 NFL prices.",
  "CFB_RUNG_CAL beats a flat 10% margin by 3 SE on 44,398 prices (graded from archive stats)."],
 ["RUNG_CAL is no better than a flat 10% margin (+0.00004 ± 0.00016); the Parlays rung nudge adds nothing.",
  "CFB_RUNG_CAL fails its own band rule (20-35% band off by 2.2 SE).",
  "Floors as bets: -4.8% ± 2.8% (70 games): they lose the vig."],
 "Simplify: a flat 10% margin does the same job (E4 tested it and it didn't pass, so no change without a decision). Refit CFB_RUNG_CAL as its rule requires.",
 "Matches.")
part(6, "Parlays page and same-game links", "C; same-game record Incomplete", "Medium-low.",
 ["Leg chances equal the books' implied.",
  "Same-game pairs record now exists (B5): 52 NFL pairs from 11 games; joint chance 0.256 vs product 0.186, both legs won 0.288."],
 ["Claimed value is not in the results: NFL 2-leg +7.8% claimed vs +0.6% ± 19.9% (92); 3-leg +10.3% vs -2.2% ± 24.5%; CFB 2-leg +11.7% vs +1.2% ± 16.2%; 3-leg +16.7% vs -4.9% ± 19.5%.",
  "No college same-game pair graded (no results file yet). About 300 graded pairs needed."],
 "Stop showing a “value” figure on 2- and 3-leg parlays until the record supports it.",
 "Matches.")
part(7, "Recommended list", "Incomplete", "Low: no track has 100 graded picks.",
 ["CLV recorded on every graded game-line pick against Pinnacle's raw no-vig close (NFL 58/58, CFB 113/113). The CLV-first review rule (B8) is live.",
  "NFL price-agree: +3.78% ± 2.78% CLV (29), leaning B."],
 ["NFL spreads at the opener -2.50% ± 2.73% (29), leaning D.",
  "Prop-unders track: 0 of 36 rows have a close, so under the CLV-first rule it can never leave “on trial”.",
  "College grading lag: college ledger last graded Nov 29; 11 picks on Dec 4-6 games ungraded on Dec 7."],
 "Get prop-under closes from the C1 snapshots (they now exist), or retire the track.",
 "Rules text matches B8.")
part(8, "Betting strategies", "Teasers Inc.; agreed unders C; floors D; Pinnacle ref B NFL / C CFB; boosts Inc.", "Low-medium.",
 ["Pinnacle reference, NFL: price tier +2.95% ± 1.83% on the curve, +4.3% ± 2.0% raw at the same line (up from C).",
  "Boosts are now logged (B4). [Private My Bets figures removed from this public copy.]",
  "Wong teasers: legs went 7-1; closing cover chance 0.747 vs 0.739 break-even."],
 ["Model-agreed unders: CLV +0.37% ± 0.80% (271), ROI -3.7% ± 5.0%. The filter only removes the vig drag of all unders (-2.38% ± 0.61%).",
  "College Pinnacle reference: price tier -0.09% ± 0.60%.",
  "[Private My Bets stake and book checks removed from this public copy.]"],
 "Keep logging boosts with the book filled in. That is the only strategy with a positive expected value on paper, and the record will show it within a season.",
 "My Bets is an artifact, not a repo; read only.")
part(9, "NBA game model", "F (the board shows the market)", "Medium: 113 games.",
 ["Market ratings now on from early-season data (C8). The model margin's miss improved from +0.66 to +0.53 ± 0.24 vs the line, but it is still worse.",
  "The board's projection equals the line on 14 of 14 games since Dec 3, so the model can't hurt anyone."],
 ["Win chance from the card's projection: Brier +0.019 ± 0.007 vs the no-vig moneyline on the season; +0.0070 ± 0.0072 since Dec 3 (14).",
  "Model total still +5.8 pts above the line (MAE +2.03 ± 0.55). Hidden on cards (A6) but still in the public feed JSON and as the matchup PDF's “Projected total” when no market total is posted."],
 "Remove the model total from the feed JSON and the PDF fallback.",
 "whats_live has no row for C8 (filed as a fix, though it changes the model margin). Not wrong under the rules, but worth a row.")
part(10, "NBA projections and prop picks", "D (picks); projections C", "Medium: 650 picks, 77 games.",
 ["Picks produced every game from Dec 3 on (Dec 2: 9 of 11). Closing prices now logged (B6) for 69 of 85 picks Dec 5-6."],
 ["Picks 319-331, ROI -3.5% ± 4.6%; Dec 3 onward -7.9% ± 10.2% (141).",
  "First CLV: -1.27 ± 0.45 pts vs the books' close and -1.50 ± 0.54 vs Pinnacle. Lines move away from the picks.",
  "The raw model chance is 4 SE worse than the market (it said 63.7%; picks won 49.1%).",
  "No picks on Nov 30 and Dec 1 (no prop lines logged)."],
 "Treat prop picks as not a bet until CLV is positive over about 300 picks.",
 "prop_picks.json shows CLV SEs unclustered (±0.24 vs ±0.45 by game).")
part(11, "NBA matchup page", "B (accuracy A-, predictive value none)", "Medium.",
 ["Zone makes match box scores exactly; attempts within 0.5%; defence-by-position r = 0.999.",
  "Best/Toughest now labelled “Descriptive only” (A7)."],
 ["Grades predict nothing measurable: slope 0.24 ± 0.20 on 2,244 cards.",
  "The prompt lists play types; the page has no play-type section."],
 "Nothing urgent; the honest label was the fix.",
 "matchups.json still carries a “not in the model's projections” note while the grade is applied (not shown on the page).")
part(12, "College basketball", "F (game model); players B", "Medium.",
 ["Player projections beat season averages (B).",
  "The line drifts toward the model: +0.21 ± 0.06 pts.",
  "Games reaching the board rose from 49% to 89% after the schedule fixes."],
 ["Unlike NBA, the board shows the model's own number: miss +0.49 ± 0.11 vs the line, Brier +0.0116 ± 0.0036, record vs the line 269-331 (-14.4% ± 3.9%).",
  "E10 (bet the model at the open) not kept: drift too small to beat the vig.",
  "Three-formula blend vs ratings alone: Incomplete (-0.02 ± 0.05, 165 games)."],
 "Set the college basketball side weight to 0 at the current line, as NBA already is. That needs a pre-set test.",
 "Matches.")
part(13, "Prop Ladder", "F", "High: 42,508 plays.",
 ["Labels are honest on the ladder and plays pages (A1); clustered SEs and CLV vs Pinnacle (A2); stat-correction re-settlement works (19 results flipped, B7). Betting is paused (0.5)."],
 ["ROI -5.8% ± 2.3% clustered by game. CLV vs Pinnacle's close -1.08 ± 0.13 (1,309).",
  "Model chance runs 1-5 pts high in all 10 bands; slightly worse than the book's own price. E1 (band shrink) not kept.",
  "Sweet spot Incomplete: +6.8% ± 3.9% on Fixed, but CLV -1.9 ± 0.9.",
  "<b>Grading bug.</b> When a player isn't in the box score, scripts/espn_grade.py final_score takes the one player in the box with the same last name, without checking the team. Scottie Barnes sat out on Dec 2; his props were graded on Harrison Barnes's line: 70 plays in the 9-book log (-$674.93), 33 in Fixed, 49 in Pinnacle. The re-check uses the same rule, so it didn't catch it. I confirmed the rule in the code.",
  "results.html still says “true probability” and “+EV”; the Tested box figures are frozen at Dec 3."],
 "Fix the last-name fallback (same team only, otherwise DNP/void) and re-settle Dec 2. Small, and it corrects the record.",
 "Mostly honest now; results.html and the frozen Tested box are the leftovers (open item 2.4).")
part(14, "Data feeds and scheduled tasks", "C football / B basketball", "Medium: Actions run history wasn't readable (no API access).",
 ["NFL: no build gap over 26 h; prop closing snapshot for 12 of 13 games since C1 (was 29 of 71); daily refresh rows present Dec 5-7; injuries max gap 16 h since Dec 3.",
  "Basketball: NBA games with picks 55% to 15 of 15; college games reaching the board 49% to 89%; median NBA snapshot age at tip 2.2 h to 0.38 h.",
  "ledger_discovery.csv is now written and committed (NFL 250 rows, CFB 619)."],
 ["CFB dashboard: no daily refresh on Dec 4 or Dec 5 (72 h gap over championship weekend; I confirmed it in the cfb repo's history).",
  "College week 14 ungraded on Dec 7 (“games_through Nov 28”): 19 ledger rows and 3,013 prop rows waiting.",
  "College prop snapshot within 5 h of kickoff: 30% of games (7 of 10 since Dec 3).",
  "C5's first Sunday: no pre-tip loop ran before the 3:30 and 5 PM ET NBA tips on Dec 6; 13 picks got no closing price.",
  "Starting QB wrong on 2 week-13 team-games (ATL, WAS)."],
 "Give the CFB dashboard and college results the same Watchdog revival and staleness alerts the NFL props now have.",
 "PROPS.md timing matches. data/props/alerts.csv and docs/lines/nba_props_reads.csv are named in docs but don't exist yet (alerts.csv: no alert fired).")
part(15, "Testing process", "C- (up from D)", "Medium-high.",
 ["No trade-off found after Dec 3 went live (7 found). Tests were written down before running and reported plainly, including 22 failures since Dec 3.",
  "whats_live --check passes in both repos; every setting's value in code matches its row; pytest passes (fb 378, bb 105; one fb test needs pyarrow).",
  "Shadow columns run in both repos (fb 7 runs per board Dec 4-6; bb twice a day)."],
 ["Only 6 of the 32 live provisional pieces passed the current keep rule. 16 went live on your call or as trade-offs, 9 under the old Nov 4-10 rule, and 1 is a relabelled fix.",
  "Post-Dec 3 trade-offs aren't recorded as waiting rows, so they have no shadow column (e.g. NBA E8 “waits”, but bb's waiting list is empty; E8 P1 has no row).",
  "NFL shadow drift unfixed: columns that can't touch totals or projections still move them (up to 0.61 pts and 4.4 yds), with about 900-1,000 noise numbers per column on the last pre-kick build (open item 1.10).",
  "Uneven January bars: live rows come off only “if worse”; waiting rows must pass the full keep rule. Several “unseen” windows were read by the Dec 3 review.",
  "Four live switches change 0 board numbers on most runs (kneels, Questionable shade, college Q/GTD, NBA matchup), and the shadow log calls those runs OK.",
  "Null simulation: a no-effect change passes 2.5-18% of the time depending on versions tried; perhaps 5-15 of the 32 passes are noise."],
 "Give every live piece that didn't pass the current rule the same bar in January as the waiting ones (goes on only if it passes), and add a no-op control column so drift can be measured.",
 "Contradictions: “trade-offs recorded as waiting” vs practice; “every provisional fit stops at 2025” vs college widths fitted through 2026; the check's boundary is since > 2026-12-03, which lets a Dec 3 trade-off through.")
h3("Where I see it differently from the reviewer")
p("Reviewer D called the NBA win chance (a 5-of-6 trade-off applied Dec 3 at 6:33 PM) a breach of the waiting rule. It isn't: decision 0.3 was made about 10:10 PM that night and is explicitly not retroactive, and its own count lists the NBA win chance among the 19 pieces held as decided. It is still an open call (open item 1.14: read it from the projection, stop showing it, or leave it). The reviewer's point that the check's date boundary would let a same-day trade-off slip through stands.")
part(16, "Records and grading", "B football / C basketball", "High (NFL), medium (CFB, basketball).",
 ["Football: 0 mismatches re-grading 32,488 NFL prop rows under the B1 rule, and on every ledger, Best Bets and Recommended row checkable against independent scores. B2's close_novig reproduces (mean diff 0.0010, power method).",
  "Basketball: finals, ATS flags and the prop-pick record re-derive exactly."],
 ["Prop Ladder last-name grading bug (part 13).",
  "College props: “no box line” is voided, so a player who played and recorded nothing escapes an over loss. Up to 4.2% of rows; undocumented.",
  "Moneyline close_line values holding the game total are gone from the CSVs but still in the weekly archive files (NFL weeks 8-12: 142 rows; college 9-13: 616)."],
 "Fix the Prop Ladder fallback; then document or change the college void rule.",
 "CONVENTIONS' “B2 cleared those old values” is true of the CSVs only.")
s.append(PageBreak())

# ---------------- Known issues ----------------
h1("Known issues from Dec 3: where they stand")
table([["Issue", "Dec 3", "Dec 7"],
 ["STACK_MARGIN doesn't reach the board", "Confirmed (every game)", "Resolved: off, verified on 2,363 rows; code kept inert (PR #516)"],
 ["README NFL side weight 30%", "Refuted (page said 29%)", "README and page match live values; pooled-fit caveat missing"],
 ["Wednesday-open props lag the Thursday board", "Confirmed", "Partly fixed: Friday pricing matches the board; page still shows a ~2-day-old price"],
 ["No prop is a bet", "Confirmed", "Still true (FLAGS_ON False; 0 of 82,787 flagged)"],
 ["No piece passed keep rule + recheck", "True (no recheck yet)", "Still true; first rechecks Jan 11-12"],
 ["NBA prop picks stopped after Nov 29", "Holding on Dec 2-3", "Picks every game since Dec 3; none on Nov 30 or Dec 1"],
 ["OWN_HISTORY / CBB blend not in whats_live", "Missing", "Fixed (A5); OWN_HISTORY now off (D4)"],
 ["ledger_discovery.csv never written", "True", "Fixed (A9): written and committed"],
 ["No boosted bets logged", "True", "Fixed (B4): 31 logged"],
 ["Stale docs", "Several", "Mostly fixed (A8); new: CFB_PLAYERS “No injury report”, results.html labels, matchups.json note"],
], [2.3*inch, 1.8*inch, 3.2*inch])

h2("New since Dec 3")
bl(["Prop Ladder last-name grading bug (Scottie / Harrison Barnes, Dec 2; 152 plays across three logs).",
    "College pipeline over championship weekend: CFB dashboard missed Dec 4-5; week 14 ungraded on Dec 7.",
    "C5 missed the Dec 6 afternoon NBA tips; 13 picks without a close.",
    "Post-Dec 3 trade-offs without waiting rows (no shadow columns), and four live switches that change nothing on most runs.",
    "NBA model total still in the feed JSON and the matchup PDF fallback.",
    "Three saved Dec 3 scripts had bugs (fWORK typo in games_eval/ledger_eval; opener_moves mixes backfill rows; records_check uses the old void rule). Corrected copies are in this run's work folder (see appendix)."])

# ---------------- Business lens ----------------
h1("Business lens")
p("<b>Worth paying for today:</b> the stats dashboards and NBA matchup page (accurate, now honestly labelled); the early-week football line information, especially college, shown as information rather than picks; the records, which reproduce exactly and are a credibility asset few touts can match; the boost log, if it becomes a boost-value tool.")
p("<b>Would hurt credibility as shown:</b> Prop Ladder (the record is -5.8% and now has a grading error); the NFL Props headline leading with a model chance that's worse than the books'; parlay “value” figures the record doesn't support; the college basketball board showing its own number, which went 269-331 against the line.")

# ---------------- Verdict ----------------
h1("Overall verdict")
h3("1. Does it beat the close or make money today?")
table([["Sport / product", "Dec 3", "Dec 7"],
 ["NFL game lines", "No at bet time; can't tell early", "No at bet time. Early: no on live-logged rows (+0.09 ± 0.22)"],
 ["NFL props", "No", "No"],
 ["CFB game lines", "Can't tell yet", "Can't tell yet: ledger CLV +0.54% ± 0.37%; early lines move toward the model, but opener CLV doesn't show it"],
 ["CFB props", "No", "No"],
 ["NBA", "No", "No (prop-pick CLV -1.27 ± 0.45)"],
 ["College basketball", "No", "No"],
 ["Prop Ladder", "No", "No"],
 ["Boosts", "Not logged", "Can't tell yet [private figures removed]"],
], [1.7*inch, 2.2*inch, 3.4*inch])
h3("2. Strongest and weakest")
p("Strongest: records and settlement (football); stats-data accuracy (shot zones, box scores); early-week college line information. Weakest: Prop Ladder; player-prop model prices; the college basketball game board.")
h3("3. Stop doing")
bl(["Showing model prop chances and parlay “value” as the headline where the books' price is better.",
    "Rechecking live legacy pieces on a softer bar (“comes off if worse”) than waiting ones.",
    "Leaving trade-offs as text notes instead of waiting rows with shadow columns."])
h3("4. Top five fixes now, in order")
table([["#", "Fix", "Effort", "Needs your OK?"],
 ["1", "Prop Ladder: same-team-only name fallback; re-settle Dec 2 (Barnes) and check for other cross-team matches", "0.5-1 h", "Yes (changes the record)"],
 ["2", "Before Jan 11: fix or filter the NFL shadow drift and add a no-op control column; add waiting rows for post-Dec 3 trade-offs (E8 NBA/CFB, others); tighten the check's date boundary to >= Dec 3", "2-3 h", "Plan first"],
 ["3", "One January bar: live legacy pieces must pass on shadow data from Dec 4, the same as waiting ones (at least the Friday weight, checked against weight 0)", "1-2 h docs; board moves only in January", "Yes (a decision)"],
 ["4", "College pipeline: Watchdog revival and staleness alerts for the CFB dashboard and college results grading; grade week 14 now", "1.5-2 h", "Plan first"],
 ["5", "Clean-up bundle: NBA total out of feed JSON and PDF fallback; results.html labels and live Tested box; prop-unders closes from C1 snapshots; ML close_line totals out of the weekly archives", "2-3 h", "Mockup for page text"],
], [0.3*inch, 4.3*inch, 1.3*inch, 1.4*inch])
s.append(PageBreak())

# ---------------- Appendix ----------------
h1("Appendix: how the numbers were computed")
p("Repos cloned shallow on Dec 7 (fb-value-board 6fae02f, Dec 7 23:12 UTC; nfl 9fba614; cfb 83371d3; bb-value-board 3665017; nba f2f5702; cbb 718b53b; prop-ladder 76a0dd8; rhyman7.github.io d0b82f8), with history fetched to depth 1000 where a script needed it. Environment: REVIEW_REPOS=/home/claude/rhyman7, REVIEW_WORK=/home/claude/review/work. No PFF values appear here. The working scripts are in this chat's workspace (review/work/A-D/scripts/); they are not in a repo yet.")
table([["Numbers", "Script (work copy)", "Data and window", "n"],
 ["NFL/CFB board vs market, by anchor and slice", "A: games_eval.py, game_slices.py", "docs/archive, docs/cfb/archive; NFL wks 6-13, CFB wks 8-13", "110 / 377 games"],
 ["Ledger CLV, ROI (clustered by game)", "A: ledger_v2.py", "data/ledger*, data/cfb/ledger*", "245 / 611 rows"],
 ["Blend and Friday weight vs weight 0", "A: weight_2026.py, weight_since.py; D: nfl_friday_weight_replay", "forecast log + archive, after Nov 19", "41 games"],
 ["Line moves toward the model", "A: opener_moves_v2.py (live-only split)", "forecast log", "NFL 72 live / 143 all; CFB 211"],
 ["Rungs, floors, parlays, same-game pairs", "A: rungs_v2, floors_v2, parlays_v2, corr_check", "prop logs, archives, data/parlays", "32,480 / 44,398 prices"],
 ["Recommended tracks, teasers, unders, boosts", "A: recommended_v2, teaser_check, agreed_unders_v2", "data/recommended, data/teasers, prop log; boosts read from the private My Bets page (script not public)", "see part 7-8"],
 ["NFL props vs books' raw no-vig; CLV; ROI", "B: nfl_props_v2.py", "data/props/prop_log.csv, wks 8-13, first pricing snapshot, DK/FD power no-vig", "3,996 lines / 84 games"],
 ["NFL projections, Typical, floors", "B: nfl_proj_v2.py", "docs/archive wks 6-13", "772 rec, 552 Typical"],
 ["Wednesday/Friday lag", "B: nfl_props_lag_v2.py", "git history of docs/data.json, week 13", ""],
 ["CFB props and projections, Q/GTD", "B: cfb_props_v2.py, cfb_players_v2.py", "docs/cfb/props/2026_w10-13.json; live frozen wks 8-13", "2,532 lines"],
 ["Feeds and close coverage", "B: feeds_check_v2.py, close_coverage_v2.py", "git history of fb, nfl, cfb", "71+13 NFL games"],
 ["Records re-settlement", "B: nfl_props_regrade_v2.py, records_check_v2.py", "prop log, snaps_2026.csv, ledgers vs independent scores", "32,488 prop rows"],
 ["NBA and CBB game models; prop picks; matchup page", "C: p09_p12, p10, p11, p11b (+ date-slice scripts)", "bb-value-board, hoopR box scores through Dec 6", "113 NBA games; 650 picks; 2,244 cards"],
 ["Prop Ladder ROI, calibration, CLV", "C: p13_prop_ladder, p13b_pinnacle_clv", "prop-ladder data/*_log.json", "42,508 plays; 1,309 CLV"],
 ["Basketball coverage", "C: p14_coverage, p14_feed_history", "bb git history; shadow-log branch", ""],
 ["Test inventory, whats_live, shadow, pytest, complexity", "D: test_inventory, whats_live_values, null_pass_rates, complexity.sh (+ new)", "all repos' docs, json, git log", "180 tests since Oct 29"],
], [1.75*inch, 1.9*inch, 2.55*inch, 1.1*inch], font=SM)
p("Bugs found in the saved Dec 3 scripts: games_eval.py and ledger_eval.py crash on a “fWORK” typo; opener_moves.py mixes backfill rows with live ones; recommended_eval.py hard-codes Dec 4 as “now”; records_check.py uses the old “no offensive snap” void rule (29 false mismatches); nfl_props_live.py uses the shaded fair as the market (no practical difference); one hoopR path in the C scripts moved. “Since Dec 3” for NFL game models means week 13 and later (12 games).", SM)

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
    c.drawString(0.6*inch, 0.45*inch, "Prediction System Review re-run - Dec 7, 2026 - read-only review (fix F1)")
    c.drawRightString(7.9*inch, 0.45*inch, f"Page {d.page}"); c.restoreState()

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.6*inch, rightMargin=0.6*inch, topMargin=0.6*inch, bottomMargin=0.7*inch,
                        title="Prediction System Review - Dec 7, 2026", author="Claude")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print(OUT)
