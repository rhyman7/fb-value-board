"""The bet sheet: what each flagged bet is made of, which bucket it belongs to, and how the
sharp line has moved since it opened. Used by both boards (slate.build, cfbmodel/board.entries).

Every bet on the board carries:

  tier     price    a retail price beats the sharp book's own no-vig number at this line
                    with no model at all (bets.shop: beats_sharp) by PRICE_MIN or more. The
                    only bucket that makes money with a zero-skill model, so it is listed first.
           opener   the model is OPENER_GAP points or more off the opening line on this side
                    (3+ on totals), and the market has not yet taken it: the line is within
                    MOVED points of the opener, or the gap at the current line still clears
                    the threshold. The only edge the backtests have found (openers in
                    data.json): the line then tends to move toward the model, and once it has,
                    the same sides win below break-even at the close (close_win_pct). A bet
                    that was off the opener and has been priced out carries missed: True.
                    College spreads are never here: off the opener they have lost on the
                    holdout seasons at every threshold below 5; college totals are.
           wind     an under in an outdoor game with 10-19 mph of wind (backtest.wind_report),
                    while the total has not already dropped WIND_MOVED points since the open
                    (the market has priced the wind; missed: True).
           model    everything else the market-adjusted projection makes +EV on a spread or
                    total. Moneylines are never here: on the graded bets since 2019 they have
                    lost at every claimed edge, so a moneyline is a bet only in the price tier.
           None     not +EV on the market-adjusted projection, or not priced
  gap      model minus the current anchor line, signed toward this side (points; None for
           moneylines, where it is the spread gap)
  opener_gap  the same against the opener the bucket was backtested on (nfelo for the NFL,
              cfbfastR for college), else the sharp book's first stored line, else the
              board's first line
  move     how far the sharp line has moved from that opener toward this side (points;
           positive means the market has come the model's way)
  why      the rows of the model's number for this market (matchup.breakdown), largest
           first, each {label, value, news}: news marks the inputs that are this week's
           information (quarterbacks, injuries, snap shares, wind) rather than the
           ratings themselves

A game's derivative sides (`g["derivs"]`, nflmodel/derivs.py: team totals and first-half
lines, each with deriv: True) get the same keys: tier `price` when a retail price beats the
sharp book's own derivative quote by PRICE_MIN, else None (no opener, wind or model tier:
the curve's opinion on derivatives is not backtested against derivative lines yet), and
empty gap, move and why.
"""
from __future__ import annotations

OPENER_GAP = {"nfl": 2.0, "cfb": 3.0}       # points off the opener (spread) that count as the opener bucket
PRICE_MIN = 0.01                             # a price must beat the sharp no-vig number by this much per dollar to be a bet
TOTAL_GAP = 3.0
WIND_LO, WIND_HI = 10.0, 20.0
# breakdown keys that carry this week's news rather than the standing ratings
NEWS_KEYS = {"home_qb", "away_qb", "qb", "ol", "depth1", "snaps", "wind", "rest", "pre", "ret"}
TIERS = ["price", "opener", "wind", "model"]
# Staking rules from the audit (Nov 1, 2026, Ryan approved):
WIND_STAKE_SCALE = 0.5     # wind-under stakes at half until the forecast grade has a season (FEATURES.md, "The wind under")
CLV_GUARD_N = 50           # a kind of bet whose live closing line value, over at least this many graded bets,
CLV_GUARD_Z = 2.0          # is below zero by more than this many standard errors carries no stake until it recovers
MOVED = 0.5                # points toward the model after which an opener bet counts as taken by the market
WIND_MOVED = 1.5           # points the total has dropped after which the wind is priced in
# line movement (line_moves): the gap off the opener that makes a side worth watching, (spread, total)
MOVE_GAP = {"nfl": (2.0, 3.0), "cfb": (3.0, 3.0)}
TEASER_CLEAR = 0.7385      # a 6-point leg's chance that makes a two-team teaser at -120 break even (sqrt(120/220))


def _sgn(side: str) -> int:
    """+1 when more home margin / more points helps this side."""
    return 1 if side in ("home", "over") else -1


def _open_line(g: dict, market: str):
    """The opening line to measure against: the data's opener first (nfelo, cfbfastR), since
    that is the number the opener bucket was backtested on; else the sharp book's first stored
    quote when the log caught it at the open (its first snapshot no later than the day this
    board first saw the game); else the first line this board saw. Spreads home-positive."""
    key = "spread" if market in ("Spread", "Moneyline") else "total"
    v = g.get("opening_spread") if key == "spread" else g.get("opening_total")
    if v is not None:
        return float(v), "data"
    so, op = g.get("sharp_open") or {}, g.get("open") or {}
    if so.get(key) is not None and (op.get("seen") is None or str(so.get("seen", ""))[:10] <= str(op["seen"])[:10]):
        return float(so[key]), "sharp"
    if op.get(key) is not None:
        return float(op[key]), "board"
    return None, None


def why_rows(detail: dict | None, market: str) -> list[dict]:
    """The model's number for this market as its rows, largest first."""
    bd = (detail or {}).get("breakdown") or {}
    rows = bd.get("total" if market == "Total" else "margin") or []
    out = []
    for r in rows:
        if r.get("value") is None:
            continue
        if market == "Total" and r.get("key") == "base":
            continue                              # the league baseline is not a reason
        out.append({"label": r.get("label"), "value": round(float(r["value"]), 2), "news": r.get("key") in NEWS_KEYS})
    return sorted(out, key=lambda r: -abs(r["value"]))


def sharp_anchored(g: dict) -> bool:
    """The game's lines are anchored to the sharp book's quote (market.anchor), not the consensus."""
    return (g.get("anchor") or "consensus") != "consensus"


def annotate(g: dict, league: str = "nfl") -> None:
    """Add tier, gap, opener_gap, move and why to each bet of a board game entry, in place."""
    thresh = OPENER_GAP.get(league, 2.0)
    # A price bet is a book's price against the sharp book's own number. On a game the sharp book
    # does not quote, the reference is the consensus line, an average nobody can bet, and the
    # 444 price bets flagged that way through Dec 2, 2026 claimed +2.5% (NFL) and +5.2% (college)
    # and closed at +0.7% and +0.6%. So no sharp anchor, no `beats_sharp`, no price tier (Dec 3,
    # 2026; Ryan's call). The side can still be an opener or wind bet under those rules. Derivative
    # sides need no such rule: their `ev_line` exists only against the sharp book's own derivative
    # quote (derivs.shop), never the consensus.
    if not sharp_anchored(g):
        for b in g.get("bets") or []:
            if b.get("beats_sharp"):
                b["beats_sharp"], b["no_sharp"] = None, True
            b["other_beats"] = None
    for b in g.get("bets") or []:
        mk, side = b["market"], b["side"]
        s = _sgn(side)
        is_total = mk == "Total"
        model = g["model"]["total" if is_total else "margin"]
        now = g["market"]["total" if is_total else "spread"]
        b["gap"] = round(s * (model - now), 2)
        opened, src = _open_line(g, mk)
        if opened is not None:
            b["opener_gap"] = round(s * (model - opened), 2)
            b["opener_src"] = src
            b["move"] = round(s * (now - opened), 2)
        else:
            b["opener_gap"] = b["opener_src"] = b["move"] = None
        b["why"] = why_rows(g.get("detail"), mk)
        b["missed"] = False
        ev = b.get("ev") or 0.0
        best_ev = b.get("best_ev")
        plus = max(ev, best_ev if best_ev is not None else ev) > 0
        need = TOTAL_GAP if is_total else thresh
        off = b["opener_gap"] is not None and b["opener_gap"] >= need and (is_total or league != "cfb")
        wind = g.get("wind") or {}
        windy = bool(wind.get("under_angle")) and (g.get("roof") in (None, "outdoors", "open", "unknown"))
        wind_under = is_total and side == "under" and windy and league == "nfl"
        taken = off and b["move"] > MOVED and b["gap"] < need
        priced = wind_under and b["move"] is not None and b["move"] >= WIND_MOVED
        final_side = g.get("final_week") and not is_total      # config.FINAL_WEEK_MARKET: the market knows the final week better
        if b.get("beats_sharp") and (b.get("sharp_ev") or 0.0) >= PRICE_MIN:
            b["tier"] = "price"
        elif final_side:
            b["tier"] = None
        elif mk == "Moneyline":
            b["tier"] = None                      # a moneyline is only a bet when its price beats the sharp line
        elif off and plus and not taken:
            b["tier"] = "opener"                  # off the opener and the market has not taken it yet
        elif wind_under and not priced:
            b["tier"] = "wind"
        else:
            b["tier"] = "model" if plus else None
            b["missed"] = taken or priced         # the market has moved to the model, or priced the wind
        _other_only(b)
    # derivatives (nflmodel/derivs.py): a price bet when a retail price beats the sharp book's
    # own derivative quote by PRICE_MIN; never an opener, wind or model bet, since the curve's
    # opinion on derivatives has no graded history yet (FEATURES.md, "Derivative markets")
    for b in g.get("derivs") or []:
        b["gap"] = b["opener_gap"] = b["opener_src"] = b["move"] = None
        b["missed"] = False
        b["why"] = []
        b["tier"] = "price" if b.get("beats_sharp") and (b.get("sharp_ev") or 0.0) >= PRICE_MIN else None
        _other_only(b)


def _other_only(b: dict) -> None:
    """H-D1 (Dec 13, 2026): a side whose price beats the sharp line by PRICE_MIN only at a book
    Ryan does not bet (slate.bet_books: `other_beats`, BetMGM) is no bet: no tier, no stake, no
    "Bet now". It is marked `tracked` and `other_only` so the ledger still writes it, at no stake,
    as its own kind (ledger.PRICE_OTHER), and the "Other books (BetMGM)" record keeps growing."""
    ob = b.get("other_beats")
    b["other_only"] = bool(not b.get("tier") and ob and (ob.get("ev_line") or 0.0) >= PRICE_MIN)
    if b["other_only"]:
        b["tracked"] = True
        b["stake"] = 0.0
        for q in b.get("books") or []:
            q["stake"] = 0.0


def inputs_stamp(generated: str, **as_of) -> dict:
    """When each input was last read, for the sheet's "data as of" line: generated plus any
    of market, injuries, lines, designations (strings or None)."""
    return {"generated": generated, **{k: v for k, v in as_of.items() if v}}


BREAKEVEN = 0.5238          # at -110


def _rate(openers: dict | None, wind: dict | None, b: dict) -> float | None:
    """The measured win rate of the bet's bucket: the opener report's 2+ (3+ totals) row on the
    holdout seasons when it has 200 bets, else all seasons unless the holdout lost; the wind
    report's latest era for wind unders. Once the line has moved toward an opener bet, the
    rate is the bucket's win rate at the closing line (close_win_pct), which is what is left
    of the edge after the market has moved."""
    t = b.get("tier")
    if t == "wind" and wind and wind.get("eras"):
        return (wind["eras"][-1] or {}).get("win_pct")
    if t == "opener" and openers:
        thr = 3 if b["market"] == "Total" else 2
        if b["market"] == "Total":
            # the totals record: "total" on the college report, "totals" on the NFL one. Until Dec 3,
            # 2026 only "total" was read, so an NFL total fell through to the spread record and was
            # sized at the spread's 3+ rate (outside review F-22). A total with no totals record
            # gets no bucket stake: the spread record says nothing about it.
            src = openers.get("total") or openers.get("totals") or {}
        else:
            src = openers
        row = next((r for r in src.get("rows") or [] if r.get("threshold") == thr), None)
        if not row:
            return None
        h = row.get("holdout") or {}
        key = "close_win_pct" if (b.get("move") or 0) > 0 else "win_pct"
        if h.get("n", 0) >= 200:
            return h.get(key)
        return None if (h.get("roi") or 0) <= 0 else row.get(key)
    return None


def bucket_stakes(games: list[dict], openers: dict | None, wind: dict | None, kelly: float, max_stake: float) -> int:
    """For opener and wind bets, a stake from the bucket's own record: quarter (kelly) Kelly on the
    sharp line's chance for the side at that book's line
    plus the bucket's edge over a fair line (its win rate shrunk halfway to break-even, less
    0.5), at the
    net price of the book with the best price against the sharp line (ev_line; the bucket's
    rate was measured at about -110 at the opener, so the book is chosen on price, never on
    the model's EV). Written as `bucket_stake` and `bucket_book` on the bet (0 and None when
    there is none) so the page and the ledger size it the same way. `bucket_lift` (fix H6, Dec 14,
    2026) is the bucket's edge over a fair line, written whenever the bucket has a measured rate
    (None otherwise), so the ledger can record the bucket's own claimed EV at the book it logs
    (`bucket_ev`).

    A side whose book price is itself a little better than the sharp line already carries a small
    stake at that book. The larger of the two is the stake, never the sum (second review F43 and
    Master M25, Dec 30, 2026; Ryan's option B, wind and opener bets on both boards). When the
    bucket's is larger, the side's own stakes are set to 0, so the page, the alerts and the ledger
    read it as any other bucket bet. Until then a stake above 0, however small, blocked the
    bucket's, so a better price could shrink the bet. Returns the bets given one."""
    from . import odds as O
    n = 0
    for g in games:
        for b in g.get("bets") or []:
            b["bucket_stake"], b["bucket_book"], b["bucket_lift"] = 0.0, None, None
            if b.get("tier") not in ("opener", "wind"):
                continue
            w = _rate(openers, wind, b)
            # the bucket's edge is an edge over a fair -110 line: half of (w - 0.5) after the shrink to
            # break-even, added to what the sharp line says this side's chance is at this book's line
            # and price (from ev_line), so a plus-money price on a worse number is not sized as an edge
            lift = None if w is None else (w + BREAKEVEN) / 2 - 0.5
            b["bucket_lift"] = None if lift is None else round(lift, 4)
            best = next((x for x in b.get("books") or [] if x["book"] == b.get("best")), None)
            sized = (best["stake"] if best else b.get("stake", 0.0)) or 0.0
            priced = [x for x in b.get("books") or [] if x.get("ev_line") is not None and x.get("mine", True)]   # his books only (H-D1)
            q = max(priced, key=lambda x: x["ev_line"]) if priced else best
            if w is None or w <= BREAKEVEN:
                continue
            price = q["odds_net"] if q else b["odds"]
            push = (q.get("p_push") or 0.0) if q else 0.0
            if q is not None and q.get("ev_line") is not None:
                p = (q["ev_line"] + 1 - push) / float(O.american_to_decimal(price)) + lift
            else:
                p = 0.5 + lift
            k = float(O.kelly(p, price, push))
            scale = WIND_STAKE_SCALE if b.get("tier") == "wind" else 1.0
            own = round(min(k * kelly * scale, max_stake), 4)
            sized = max(sized, float((q or {}).get("stake") or 0.0))     # the stake at the book the bucket would use counts too
            if sized > 0:
                if own <= sized:
                    continue                                  # the side's own stake is the larger: it stands
                b["stake"] = 0.0
                for x in b.get("books") or []:
                    x["stake"] = 0.0
            b["bucket_stake"] = own
            b["bucket_book"] = q["book"] if q and b["bucket_stake"] > 0 else None
            n += int(b["bucket_stake"] > 0)
            if b["bucket_stake"] > 0:
                bucket_post_at(b, lift)
    return n


def bucket_post_at(b: dict, lift: float) -> int:
    """Review item B3 (Dec 18, 2026, Ryan's option A): on a bucket-staked bet, the Kalshi ceiling
    (`post_at`, `post_match`) is worked out from the chance the stake is sized from, the sharp
    line's chance at the Kalshi quote plus the bucket's `lift`, instead of the Pinnacle-only chance
    `bets.with_post_at` used before the bucket stakes existed (which could sit below the staked
    price). `post_match` matches the best DraftKings/FanDuel EV on the same bucket chance. Each
    rewritten quote gets `post_basis = "bucket"`. Display only: no stake, tier or record reads it.
    Returns the quotes rewritten."""
    from . import odds as O
    def chance(q):
        price = q.get("odds_net", q.get("odds"))
        if q.get("ev_line") is None or price is None:
            return None
        push = q.get("p_push") or 0.0
        return (q["ev_line"] + 1 - push) / float(O.american_to_decimal(price)) + lift
    qs = b.get("books") or []
    retail = [float(O.expected_value(c, x.get("odds_net", x.get("odds")), x.get("p_push") or 0.0))
              for x in qs if x["book"] != "kalshi" and x.get("mine", True) and (c := chance(x)) is not None]
    done = 0
    for q in qs:
        c = chance(q) if q["book"] == "kalshi" and q.get("mine", True) else None   # F19: no ceiling at a book he can't use
        if c is None:
            continue
        q.update(O.kalshi_post_at(c, q.get("p_push") or 0.0, max(retail) if retail else None))
        q["post_basis"] = "bucket"
        done += 1
    return done


def plain_post_at(games: list[dict]) -> int:
    """Outstanding tracker L20 (Jan 2, 2027): a bet whose bucket stake was taken away again (opener_hold,
    clv_guard) goes back to the ceiling every other side has, against Pinnacle's own number
    (bets.with_post_at). Until then a held opener kept `bucket_post_at`'s higher one: 53 cents on a bet at
    no stake where 50 was right. Run after the stake filters. Display only. Returns the bets reset."""
    from .bets import with_post_at
    n = 0
    for g in games:
        for b in g.get("bets") or []:
            qs = b.get("books") or []
            if taken_stake(b) > 0 or not any("post_basis" in q for q in qs):
                continue
            for q in qs:
                q.pop("post_basis", None)
            with_post_at({0: qs})
            n += 1
    return n


def bucket_ev(q: dict, lift: float | None) -> float | None:
    """The bucket's claimed EV at one book's quote (fix H6): the sharp line's chance for the side
    at that book's line and price (from its `ev_line`) plus the bucket's `lift`, priced at the
    book's net price, the same chance `bucket_stakes` sizes from. None without both."""
    from . import odds as O
    if q is None or lift is None or q.get("ev_line") is None:
        return None
    price = q.get("odds_net", q.get("odds"))
    push = q.get("p_push") or 0.0
    p = (q["ev_line"] + 1 - push) / float(O.american_to_decimal(price)) + lift
    return round(float(O.expected_value(p, price, push)), 4)


STAKED_TIERS = ("price", "opener", "wind")   # the only kinds of bet a stake is ever sized for


def no_book_no_stake(games: list[dict]) -> int:
    """No stake on a side no sportsbook quotes (Dec 3, 2026; Ryan's call). Such a side was sized
    at the anchor's own price (the consensus, or Pinnacle, where he does not bet): a stake on a
    bet that cannot be placed. The stake and bucket stake are set to 0 and the bet is marked
    `no_book`; it stays on the sheet and the ledger still records it (not counted,
    ledger.counted). Only when the board has book quotes at all: with no market feed (no key, a
    failed read) nothing changes, as before. Returns the bets changed."""
    if not any(b.get("books") for g in games for b in g.get("bets") or []):
        return 0
    n = 0
    for g in games:
        for b in g.get("bets") or []:
            if any(q.get("mine", True) for q in b.get("books") or []):   # quoted at one of his books (H-D1: BetMGM alone is no book)
                continue
            had = float(b.get("stake") or 0) > 0 or float(b.get("bucket_stake") or 0) > 0
            b["stake"] = 0.0
            if "bucket_stake" in b:
                b["bucket_stake"], b["bucket_book"] = 0.0, None
            if had:
                b["no_book"] = True
                n += 1
    return n


def model_no_stake(games: list[dict]) -> int:
    """No stake outside the price, opener and wind tiers (Nov 26, 2026; Ryan's call).

    A model-tier or untiered side used to pick up a small stake whenever one book's line or
    price was a little better than the number the stake is sized from (the market's own, on
    a board whose haircut is 0): an edge under the price tier's PRICE_MIN, which the sheet's
    own note says is not staked. Those stakes are set to 0 here, on the bet and on every
    book quote.

    A model-tier side that had one is marked `tracked`, so the ledger keeps writing the same
    rows it always has, now at no stake (ledger.flagged): they are the whole "Model edges"
    line of the Live record, and that record is the evidence on whether the model's side
    plus a better number is worth anything. A derivative side (team total, first half) is a price
    bet or nothing, so an untiered one carries no stake either (Outstanding tracker L20, Jan 2,
    2027; before, the boost box said "the card's stake applies ($1)" on two of them). Returns the
    bets changed."""
    n = 0
    for g in games:
        for b in list(g.get("bets") or []) + list(g.get("derivs") or []):
            if b.get("tier") in STAKED_TIERS:
                continue
            had = False
            for x in [b] + list(b.get("books") or []):
                if float(x.get("stake") or 0) > 0:
                    x["stake"], had = 0.0, True
            if had:
                n += 1
                if b.get("tier") == "model":
                    b["tracked"] = True
    return n


def clv_guard(games: list[dict], ledger_summary: dict | None, n_min: int = CLV_GUARD_N, z: float = CLV_GUARD_Z) -> dict:
    """Turn off the stake of every bet of a kind the live ledger says is losing to the close:
    over at least n_min bets with closing line value, the average below zero by more than z
    standard errors. The bets stay on the sheet, marked, at no stake. Returns {tier: reason} for
    the kinds turned off (meta.muted_tiers), {} when none is."""
    muted = {}
    for tier, r in ((ledger_summary or {}).get("by_tier") or {}).items():
        n, clv, se = r.get("clv_n") or 0, r.get("clv"), r.get("clv_se")
        if n >= n_min and clv is not None and se and clv + z * se < 0:
            muted[tier] = f"closing line value {clv:+.1%} ± {se:.1%} over {n} graded bets"
    if not muted:
        return {}
    for g in games:
        for b in list(g.get("bets") or []) + list(g.get("derivs") or []):
            if (b.get("tier") or "model") not in muted:
                continue
            b["muted"] = True
            for key in ("stake", "bucket_stake"):
                if b.get(key):
                    b[key] = 0.0
            for x in b.get("books") or []:
                if x.get("stake"):
                    x["stake"] = 0.0
    return muted


def _clv_stat(x) -> dict:
    """n, mean clv and its standard error clustered by game, on ledger rows with a numeric clv."""
    n = len(x)
    if n == 0:
        return {"n": 0, "clv": None, "se": None}
    m = float(x["clv"].mean())
    if n < 2:
        return {"n": n, "clv": round(m, 4), "se": None}
    e = (x["clv"] - m).groupby(x["game_id"]).sum()
    g = len(e)
    se = float((g / (g - 1) * (e ** 2).sum()) ** 0.5 / n) if g > 1 else None
    return {"n": n, "clv": round(m, 4), "se": round(se, 4) if se is not None else None}


def _with_fresh(x, stat: dict) -> dict:
    """Review item I5 (Dec 19, 2026), reported only: the same statistic on rows whose close was taken
    within ledger.CLOSE_FRESH_MIN minutes of kickoff, plus how many rows have a close time at all.
    Never used to stake, hold or release anything. Second review F24 (Dec 29, 2026): kickoff is the
    schedule's (ledger.real_kickoffs), and the close is timed by when it was last seen, not only when
    its price last changed (ledger.fresh_age_min)."""
    from . import ledger as LG
    if "close_at" not in x.columns:
        return {**stat, "fresh": None}
    age = [LG.fresh_age_min(k, c) for k, c in zip(LG.real_kickoffs(x), x["close_at"])]
    timed = [a is not None for a in age]
    keep = [a is not None and 0 <= a <= LG.CLOSE_FRESH_MIN for a in age]
    f = _clv_stat(x[keep])
    return {**stat, "fresh": {**f, "max_min": LG.CLOSE_FRESH_MIN, "timed": int(sum(timed))}}


PRICE_RELEASE_Z = 1.0      # H-D3: a held price tier is staked again once its CLV is above zero by this many SEs


H1_ML_OWN_FROM = "2027-01-02 03:12"      # UTC: first-half moneylines are judged on Pinnacle's own moneyline from here (L20, PR 835)


def _old_h1_ml(x):
    """Rows logged as price bets on a first-half moneyline before H1_ML_OWN_FROM: tagged from Pinnacle's
    first-half spread, not its moneyline, so they don't count toward a release (Ryan, Jan 1, 2027,
    Outstanding tracker L20). They stay in the ledger."""
    return (x["market"] == "1H Moneyline") & (x["flagged_at"].astype(str) < H1_ML_OWN_FROM)


def price_release_stat(ledger_path, results_path, markets=None) -> dict | None:
    """The price tier's closing line value at Ryan's books, for the H-D3 stake rule: graded
    Pinnacle-anchored `price` rows (not price_cons, not price_other, not BetMGM) at
    ledger.MY_BOOKS, with the standard error clustered by game. `markets`: only these ledger
    markets (DERIV_MARKETS for the derivative rule); None = every market, as H-D3 reads it.
    None when the ledger can't be read."""
    import pandas as pd
    from . import bowls
    from . import ledger as LG
    from pathlib import Path
    lp, rp = Path(ledger_path), Path(results_path)
    if not lp.exists() or not rp.exists():
        return {"n": 0, "clv": None, "se": None}
    led, res = LG.one_bet(pd.read_csv(lp, dtype=str)), pd.read_csv(rp, dtype=str)   # a moved game's bet counts once (L4)
    x = led.merge(res[["row_id", "clv"] + (["close_at"] if "close_at" in res.columns else [])], on="row_id", how="inner")
    x = bowls.drop_bowls(x)   # college bowls never count (Ryan, Dec 20, 2026)
    x = x[(x["tier"].fillna("") == "price") & (x["anchor"].astype(str).str.lower() == "pinnacle")
          & LG.mine_mask(x)]
    if markets is not None:
        x = x[x["market"].isin(list(markets))]
    if "flagged_at" in x.columns:
        x = x[~_old_h1_ml(x)]
    x = x.assign(clv=pd.to_numeric(x["clv"], errors="coerce")).dropna(subset=["clv"])
    return _with_fresh(x, _clv_stat(x))


def price_hold(games: list[dict], stat: dict | None, n_min: int = CLV_GUARD_N, z: float = PRICE_RELEASE_Z) -> dict:
    """H-D3 (Dec 13, 2026; Ryan's call, college board only): the price tier carries no stake until
    its closing line value at his books is above zero by `z` standard errors over at least `n_min`
    graded bets (price_release_stat). Until then every `price` bet and derivative keeps its tier, is
    set to no stake (model, book and bucket stakes) and is marked `tracked` and `price_hold`; the
    ledger still writes it as `price` at no stake (ledger.FLAG_TIERS), so the record that can
    release it keeps growing. Once released, nothing is changed. Returns meta.price_rule:
    {state: "tracked"|"staked", n, clv, se, since}. sheet.clv_guard still applies on top."""
    st = stat or {}
    n, clv, se = int(st.get("n") or 0), st.get("clv"), st.get("se")
    released = n >= n_min and clv is not None and se is not None and clv - z * se > 0
    out = {"state": "staked" if released else "tracked", "n": n, "clv": clv, "se": se, "z": z, "n_min": n_min, "since": "2026-12-13",
           "fresh": st.get("fresh")}
    if released:
        return out
    for g in games:
        for b in list(g.get("bets") or []) + list(g.get("derivs") or []):
            if b.get("tier") != "price":
                continue
            b["price_hold"] = b["tracked"] = True
            b["stake"] = 0.0
            if b.get("bucket_stake"):
                b["bucket_stake"] = 0.0
            for q in b.get("books") or []:
                if q.get("stake"):
                    q["stake"] = 0.0
    return out


def opener_release_stat(ledger_path, results_path, market: str) -> dict:
    """I1 (Dec 19, 2026): the NFL opener tier's closing line value at Ryan's books for one market
    ("Spread" or "Total"): graded `opener` ledger rows at ledger.MY_BOOKS (consensus rows have no
    book and are not counted), standard error clustered by game, as price_release_stat."""
    import pandas as pd
    from . import bowls
    from . import ledger as LG
    from pathlib import Path
    lp, rp = Path(ledger_path), Path(results_path)
    if not lp.exists() or not rp.exists():
        return {"n": 0, "clv": None, "se": None}
    led, res = LG.one_bet(pd.read_csv(lp, dtype=str)), pd.read_csv(rp, dtype=str)   # a moved game's bet counts once (L4)
    x = led.merge(res[["row_id", "clv"] + (["close_at"] if "close_at" in res.columns else [])], on="row_id", how="inner")
    x = bowls.drop_bowls(x)   # college bowls never count (Ryan, Dec 20, 2026)
    x = x[(x["tier"].fillna("") == "opener") & (x["market"] == market)
          & LG.mine_mask(x)]
    x = x.assign(clv=pd.to_numeric(x["clv"], errors="coerce")).dropna(subset=["clv"])
    return _with_fresh(x, _clv_stat(x))


OPENER_MARKETS = ("Spread", "Total")


def opener_hold(games: list[dict], stats: dict | None, n_min: int = CLV_GUARD_N, z: float = PRICE_RELEASE_Z) -> dict:
    """I1 (Dec 19, 2026; Ryan's call, NFL board only): opener bets carry no stake until their market's
    closing line value at his books is above zero by `z` SEs over at least `n_min` graded bets
    (opener_release_stat), judged per market. Until then every `opener` bet in a held market keeps its
    tier, is set to no stake (model, book and bucket stakes) and is marked `tracked` and `opener_hold`;
    the ledger still writes it as `opener` at no stake (ledger.FLAG_TIERS), so the record that can
    release it keeps growing. A missing stat holds (never released blind). Returns meta.opener_rule:
    {market: {state, n, clv, se}, z, n_min, since}. sheet.clv_guard still applies on top."""
    out = {"z": z, "n_min": n_min, "since": "2026-12-19"}
    held = set()
    for mk in OPENER_MARKETS:
        st = (stats or {}).get(mk) or {}
        n, clv, se = int(st.get("n") or 0), st.get("clv"), st.get("se")
        released = n >= n_min and clv is not None and se is not None and clv - z * se > 0
        out[mk] = {"state": "staked" if released else "tracked", "n": n, "clv": clv, "se": se, "fresh": st.get("fresh")}
        if not released:
            held.add(mk)
    for g in games:
        for b in g.get("bets") or []:
            if b.get("tier") != "opener" or b.get("market") not in held:
                continue
            b["opener_hold"] = b["tracked"] = True
            b["stake"] = 0.0
            if b.get("bucket_stake"):
                b["bucket_stake"] = 0.0
            for q in b.get("books") or []:
                if q.get("stake"):
                    q["stake"] = 0.0
    return out


def apply_opener_rule(games: list[dict], data_dir) -> dict:
    """NFL pipeline: hold opener bets under config.OPENER_STAKE_RULE, reading the NFL ledger. An
    unreadable record holds them."""
    from pathlib import Path
    d = Path(data_dir)
    stats = {}
    for mk in OPENER_MARKETS:
        try:
            stats[mk] = opener_release_stat(d / "ledger.csv", d / "ledger_results.csv", mk)
        except Exception as exc:
            print(f"::warning title=Opener stake rule (NFL)::record unreadable, {mk.lower()} openers held at no stake ({exc})")
            stats[mk] = None
    return opener_hold(games, stats)


# Derivatives (team totals and first-half lines, derivs.py) are tracked at no stake on both boards
# until their own price-tier closing line value at Ryan's books is above zero by PRICE_RELEASE_Z SEs
# over CLV_GUARD_N graded bets (Ryan, Dec 17, 2026; plan claude/plan-derivatives-logging-restore-2026-12-17.md).
# "clv_release" holds them; "staked" (or None) leaves them as annotate made them.
DERIV_STAKE_RULE = "clv_release"
DERIV_MARKETS = ("Team total", "1H Spread", "1H Total", "1H Moneyline")


def deriv_hold(games: list[dict], stat: dict | None, n_min: int = CLV_GUARD_N, z: float = PRICE_RELEASE_Z) -> dict:
    """Derivative price bets carry no stake until released (DERIV_STAKE_RULE): as price_hold,
    but for g["derivs"] only and judged on the derivative rows' own CLV (price_release_stat with
    markets=DERIV_MARKETS). Held sides keep their tier, are marked `tracked`, `price_hold` (so the
    card says Track only and the kickoff alert leaves them out) and `deriv_hold`, and are still
    written to the ledger as `price` at no stake. Returns meta.deriv_rule."""
    st = stat or {}
    n, clv, se = int(st.get("n") or 0), st.get("clv"), st.get("se")
    released = n >= n_min and clv is not None and se is not None and clv - z * se > 0
    out = {"state": "staked" if released else "tracked", "n": n, "clv": clv, "se": se, "z": z, "n_min": n_min, "since": "2026-12-17",
           "fresh": st.get("fresh")}
    if released:
        return out
    for g in games:
        for b in g.get("derivs") or []:
            if b.get("tier") != "price":
                continue
            b["price_hold"] = b["tracked"] = b["deriv_hold"] = True
            b["stake"] = 0.0
            if b.get("bucket_stake"):
                b["bucket_stake"] = 0.0
            for q in b.get("books") or []:
                if q.get("stake"):
                    q["stake"] = 0.0
    return out


def apply_deriv_rule(games: list[dict], data_dir) -> dict | None:
    """Both pipelines: hold derivative price bets under DERIV_STAKE_RULE, reading this board's
    ledger. An unreadable record holds them (never released blind)."""
    if DERIV_STAKE_RULE != "clv_release":
        return None
    from pathlib import Path
    d = Path(data_dir)
    try:
        stat = price_release_stat(d / "ledger.csv", d / "ledger_results.csv", markets=DERIV_MARKETS)
    except Exception as exc:
        print(f"::warning title=Derivative stake rule::record unreadable, derivatives held at no stake ({exc})")
        stat = None
    return deriv_hold(games, stat)


# ---------------- line movement ----------------
# The opener edge is the line moving to the model: these are the sides where the model
# disagrees with the opener by MOVE_GAP or more, with how far the sharp line has come since.
# Written into data.json by the board builds (slate["moves"]) and, after every Market lines
# snapshot, to docs/moves.json and docs/cfb/moves.json by `run_market.py alerts` with
# Pinnacle's newest line, which is also what the push alerts are made from.

def _teaser_leg(g: dict, market: str, side: str, now: float) -> dict | None:
    """The 6-point teaser leg on this side at the line `now`: the teased line (from this
    side's view), its chance from the board's alternate-line ladder (market-anchored curve),
    whether it clears a two-team teaser at -120, and whether it is a Wong leg (NFL)."""
    from . import alts as A
    key = "total" if market == "Total" else "spread"
    teased = now - 6 if side in ("home", "over") else now + 6
    row = next((r for r in ((g.get("alts") or {}).get(key) or []) if abs(float(r["line"]) - teased) < 1e-6), None)
    if row is None or row.get(side) is None:
        return None
    p = float(row[side])
    shown = teased if key == "total" else (-teased if side == "home" else teased)
    return {"line": round(shown, 1), "prob": round(p, 4), "clears": p >= TEASER_CLEAR,
            "wong": key == "spread" and A.wong(now, side)}


def _pick(g: dict, market: str, side: str, line: float) -> str:
    if market == "Total":
        return f"{'Over' if side == 'over' else 'Under'} {line:g}"
    team = g["home"] if side == "home" else g["away"]
    v = -line if side == "home" else line
    return f"{team} {'PK' if v == 0 else f'{v:+g}'}"


def move_status(left: float, move: float, need: float) -> str:
    """Live: the gap at the current line still clears the threshold, or the line has moved no
    more than MOVED toward the model (the sheet's opener tier, annotate). Partly gone: the line
    has come part of the way. Missed: it has reached or passed the model."""
    if left <= 0:
        return "Missed"
    return "Live" if left >= need or move <= MOVED else "Partly gone"


def bucket_record(openers: dict | None, market: str, gap: float) -> dict | None:
    """The opener report's row for a side this far off the opener: the highest threshold the
    gap clears, when that row made money on the holdout seasons (else None: no backtested
    edge). {threshold, win_pct, roi, n} on the holdout seasons."""
    src = (openers or {}).get("total") if market == "Total" else openers
    rows = [r for r in (src or {}).get("rows") or [] if (r.get("threshold") or 0) > 0 and gap >= r["threshold"]]
    if not rows:
        return None
    r = max(rows, key=lambda r: r["threshold"])
    h = r.get("holdout") or r
    if (h.get("roi") or 0) <= 0:
        return None
    return {"threshold": r["threshold"], "win_pct": h.get("win_pct"), "roi": h.get("roi"), "n": h.get("n")}


def line_moves(games: list[dict], league: str, openers: dict | None = None, now: dict | None = None) -> list[dict]:
    """One row per game and market (spread, total) where the model is MOVE_GAP or more off the
    opener (or off the current line): the model's side, opener -> now, how much of the gap
    the market has closed, the status, and the model's side as a 6-point teaser leg. `now`
    overrides the board's anchor line per game ({id: {"spread": .., "total": ..}}, home-positive)
    with a fresher sharp quote (`fresh` on the row says which). `bucket` is the opener report's
    record for a side this far off (bucket_record), None when no backtested edge covers it:
    those rows are information, and the push alerts leave them out."""
    rows = []
    for g in games:
        model = g.get("model") or {}
        for market, mkey, key in (("Spread", "margin", "spread"), ("Total", "total", "total")):
            m = model.get(mkey)
            if market == "Spread" and g.get("final_week"):
                continue                                  # config.FINAL_WEEK_MARKET: no model sides in the final week
            fresh = ((now or {}).get(g["id"]) or {}).get(key)
            cur = fresh if fresh is not None else (g.get("market") or {}).get(key)
            opened, src = _open_line(g, market)
            if m is None or cur is None or opened is None:
                continue
            need = MOVE_GAP.get(league, (2.0, 3.0))[1 if market == "Total" else 0]
            side = ("home" if m > opened else "away") if market == "Spread" else ("over" if m > opened else "under")
            s = _sgn(side)
            gap_open, left, move = s * (m - opened), s * (m - float(cur)), s * (float(cur) - opened)
            if gap_open < need and left < need:
                continue
            if gap_open < need:                    # only off the current line: the line moved away from the model
                side = ("home" if m > cur else "away") if market == "Spread" else ("over" if m > cur else "under")
                s = _sgn(side)
                gap_open, left, move = s * (m - opened), s * (m - float(cur)), s * (float(cur) - opened)
            rows.append({
                "game": g["id"], "away": g["away"], "home": g["home"], "kickoff": g.get("kickoff"),
                "market": market, "side": side, "pick": _pick(g, market, side, float(cur)),
                "model": round(float(m), 1), "opener": float(opened), "opener_src": src, "now": float(cur),
                "fresh": fresh is not None, "gap_open": round(gap_open, 1), "left": round(left, 1), "move": round(move, 1),
                "closed": round(min(max(move / gap_open, 0.0), 1.0), 2) if gap_open > 0 else None,
                "status": move_status(left, move, need),
                # the bucket is judged on the gap at the opener, which is what was backtested
                "bucket": bucket_record(openers, market, gap_open) if gap_open >= need else None,
                "tease": _teaser_leg(g, market, side, float(cur)),
            })
    order = {"Live": 0, "Partly gone": 1, "Missed": 2}
    return sorted(rows, key=lambda r: (order[r["status"]], -r["left"], r["kickoff"] or ""))


# ---------------- weekly exposure cap ----------------

def taken_stake(b: dict) -> float:
    """The stake the sheet puts on a bet: at the book it is taken at (the one beating the sharp
    line for a price bet, else the bucket's book or the best book), else the side's own; the
    bucket stake when the model sizes nothing."""
    if not b.get("tier"):
        return 0.0
    want = b.get("beats_sharp") if b.get("tier") == "price" and b.get("beats_sharp") else (b.get("bucket_book") or b.get("best"))
    q = next((x for x in b.get("books") or [] if x["book"] == want), None)
    s = float((q["stake"] if q else b.get("stake")) or 0.0)
    return s if s > 0 else float(b.get("bucket_stake") or 0.0)


def _scale(bets: list[dict], scale: float) -> None:
    for b in bets:
        b["stake"] = round(float(b.get("stake") or 0.0) * scale, 4)
        if b.get("bucket_stake"):
            b["bucket_stake"] = round(b["bucket_stake"] * scale, 4)
        for q in b.get("books") or []:
            q["stake"] = round(float(q.get("stake") or 0.0) * scale, 4)


def cap_games(games: list[dict], cap: float) -> int:
    """The per-game cap (MAX_GAME_STAKE), on the stakes the sheet finally shows: every bet and
    derivative side of a game, bucket stakes included (`taken_stake`). Over `cap`, every stake in
    the game (anchor, each book, bucket) is multiplied by one factor. Writes `game_stake` (the sum
    before the cap) and `stake_scale` on each game. Runs after bucket_stakes and the stake filters
    (clv_guard, price_hold, no_book_no_stake, model_no_stake) and before cap_week (fix H8b, Dec 14,
    2026; before, slate.cap_game ran inside the slate build, before the bucket stakes existed and
    before stakes later set to 0 were removed). Returns the number of games scaled."""
    n = 0
    for g in games:
        bets = list(g.get("bets") or []) + list(g.get("derivs") or [])
        total = sum(taken_stake(b) for b in bets)
        scale = 1.0 if total <= cap or total <= 0 else cap / total
        if scale < 1.0:
            _scale(bets, scale)
            n += 1
        g["game_stake"], g["stake_scale"] = round(total, 4), round(scale, 4)
    return n


def cap_week(games: list[dict], cap: float) -> dict:
    """Scale every stake of a week down together when the bets the sheet flags that week add up
    to more than `cap` of bankroll (on top of the per-bet and per-game caps; cap_games is
    the same rule per game). Every stake in the week, at the anchor, at each book and the bucket
    stake, is multiplied by one factor, written as `week_scale` on each game. Returns
    {week: {"stake": the sum before the cap, "scale": the factor}} for the weeks on the board."""
    out = {}
    weeks: dict = {}
    for g in games:
        weeks.setdefault(g.get("week"), []).append(g)
    for wk, gs in weeks.items():
        bets = [b for g in gs for b in list(g.get("bets") or []) + list(g.get("derivs") or [])]
        total = sum(taken_stake(b) for b in bets)
        scale = 1.0 if total <= cap or total <= 0 else cap / total
        if scale < 1.0:
            _scale(bets, scale)
        for g in gs:
            g["week_scale"] = round(scale, 4)
        out[str(wk)] = {"stake": round(total, 4), "scale": round(scale, 4)}
    return out


# ---------------- "still a bet to" (review item I3, Dec 19, 2026) ----------------

BET_TO_BOOKS = ("draftkings", "fanduel")   # Kalshi keeps its own ceiling (post_at); other books never qualify (H-D1)
BET_TO_STEPS = 40                          # half points searched before a line limit is called "none"


def _worst_american(dec_min: float) -> int | None:
    """The worst American price whose decimal odds are at least `dec_min` (rounded so that
    price still qualifies)."""
    import math
    if not dec_min or dec_min <= 1.0 or not math.isfinite(dec_min):
        return None
    if dec_min >= 2.0:
        return int(math.ceil(round((dec_min - 1.0) * 100.0, 9)))
    return -int(math.floor(round(100.0 / (dec_min - 1.0), 9)))


def _side_line(market: str, side: str, line: float) -> float:
    """The board's anchor number (home margin for spreads, the total) as the side's own line."""
    return -_sgn(side) * line if market == "Spread" else line


def _line_limit(g: dict, b: dict, league: str):
    """The last half-point anchor line at which the bet still meets its tier's line rule, moving
    against the bettor from the current line, with the model's number held at build time
    (Ryan, Dec 19, 2026, I3 decision 2); None when the tier has no line rule (price bets,
    derivatives) or no limit within BET_TO_STEPS half points. Wind: not yet priced (the total
    has not moved WIND_MOVED from the opener). Opener: not yet taken (moved more than MOVED
    toward the model with the gap under the threshold), the gap off the opener being fixed."""
    mk, side, tier = b.get("market"), b.get("side"), b.get("tier")
    if mk not in ("Spread", "Total") or tier not in ("wind", "opener") or b.get("deriv"):
        return None
    is_total = mk == "Total"
    now = (g.get("market") or {}).get("total" if is_total else "spread")
    opened, _ = _open_line(g, mk)
    model = (g.get("model") or {}).get("total" if is_total else "margin")
    if now is None or opened is None or model is None:
        return None
    s = _sgn(side)
    need = TOTAL_GAP if is_total else OPENER_GAP.get(league, 2.0)

    def ok(L: float) -> bool:
        move = s * (L - opened)
        if tier == "wind":
            return move < WIND_MOVED
        return not (move > MOVED and s * (model - L) < need)

    L = round(float(now) * 2) / 2
    if not ok(L):
        return None
    last = L
    for _ in range(BET_TO_STEPS):
        L = last + s * 0.5
        if not ok(L):
            return _side_line(mk, side, last)
        last = L
    return None


def bet_to(games: list[dict], league: str) -> int:
    """For every staked bet (taken_stake > 0), `bet_to`: how far the line and the price can move
    before the bet stops meeting its own existing rule (review item I3, Dec 19, 2026). Display
    only: no stake, tier, ledger or record reads it. Run last, after the caps.
      line  the side's last qualifying line (_line_limit), or None (no line rule, or none near)
      books {draftkings|fanduel: {line, odds}}: the worst price at that book's own line that
            still qualifies. Price bets: beats Pinnacle's no-vig number by PRICE_MIN (`ev_line`).
            Opener and wind bets staked on the bucket: the stake stays above 0 (the sharp line's
            chance at the book's line plus `bucket_lift`, as bucket_stakes sizes it). Other
            staked bets: the model's chance (`prob`) is +EV, the rule model stakes use.
      basis "price" | "bucket" | "model"
    Kalshi is left out: its quote already carries `post_at`, the maker ceiling. Returns the
    number of bets given one."""
    from . import odds as O
    n = 0
    for g in games:
        for b in list(g.get("bets") or []) + list(g.get("derivs") or []):
            b.pop("bet_to", None)
            if taken_stake(b) <= 0:
                continue
            tier = b.get("tier")
            bucket = tier in ("opener", "wind") and b.get("bucket_lift") is not None and float(b.get("bucket_stake") or 0) > 0
            basis = "price" if tier == "price" else ("bucket" if bucket else "model")
            books = {}
            for q in b.get("books") or []:
                if q.get("book") not in BET_TO_BOOKS or q.get("odds") is None:
                    continue
                push = float(q.get("p_push") or 0.0)
                dec = float(O.american_to_decimal(q.get("odds_net", q["odds"])))
                if basis == "model":
                    p = q.get("prob")
                    need = 1.0
                elif q.get("ev_line") is not None:
                    p = (float(q["ev_line"]) + 1.0 - push) / dec + (float(b["bucket_lift"]) if basis == "bucket" else 0.0)
                    need = 1.0 + (PRICE_MIN if basis == "price" else 0.0)
                else:
                    p = None
                if p is None or p <= 0:
                    continue
                # qualifies when p * dec + push - 1 clears the bar (>= PRICE_MIN for price bets, > 0 otherwise)
                dmin = (need - push) / float(p)
                if basis != "price":
                    dmin += 1e-9
                am = _worst_american(dmin)
                if am is not None:
                    books[q["book"]] = {"line": q.get("line"), "odds": am}
            b["bet_to"] = {"line": _line_limit(g, b, league), "books": books, "basis": basis}
            n += 1
    return n
