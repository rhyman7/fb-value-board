"""The Props section of the NFL board: one file per week, built from the prop log.

  docs/props/<season>_w<WW>.json   every prop priced that week (main lines and ladder
                                   rungs), one record per player x market x line: the
                                   books' prices, our chances, the vig-free market chance,
                                   the edge, the closing line and the result
  docs/props/index.json            the weeks on file with a summary each, and the season
  docs/props/pricing/<season>_w<WW>.json   the same week at the pricing snapshot only (the
                                   record's view), for the machine readers: the Recommended
                                   list's prop unders, the shadow columns and the dashboards'
                                   main lines (recommended.py, scripts/shadow_columns.py,
                                   dashfeed.py)

Rebuilt from data/props/ on every props run (run_props.py), so it always matches the log.
The page fetches these files when the Props section is opened (they are too big to inline).
What a week shows (Dec 9, 2026, Ryan's call): each game's latest daily price run, its
`flag` (pricing) snapshot or a later `refresh`, so lines and prices are the newest the
books had; a flagged bet whose line is gone by then keeps its pricing row. Before a game has
a pricing snapshot, its latest opening snapshot, marked as early. The week's summary (record,
Brier against the books, line moves), the wind-under tag and grading stay on the pricing
snapshot, where bets are decided (records(view="pricing")).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C, odds as O, propdist as D, proplog as PLOG, propshade, windtag
from .propmarket import LADDER_GAP

OUT = C.DOCS / "props"
KEY = ["game_id", "player_id", "market", "line"]


def _week(game_id: str) -> int:
    return int(str(game_id).split("_")[1])


def _num(x, d=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) or pd.isna(x) else round(float(x), d)


def _clean(o):
    """JSON-safe: NaN and missing values become null (the page's JSON.parse rejects NaN)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if o is pd.NaT or (not isinstance(o, (str, bytes)) and pd.api.types.is_scalar(o) and pd.isna(o)):
        return None
    return o


def _dump(path, body):
    path.write_text(json.dumps(_clean(body), separators=(",", ":"), default=str, allow_nan=False))


def _books(s) -> dict:
    try:
        return json.loads(s) if isinstance(s, str) and s else {}
    except ValueError:
        return {}


def _is_flagged(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def _base_pricing(log: pd.DataFrame) -> pd.DataFrame:
    """Per prop: the pricing snapshot if there is one, else the latest opening snapshot."""
    rank = {"flag": 2, "open": 1}
    base = log[log["snapshot"].isin(rank)].copy()
    base["rk"] = base["snapshot"].map(rank)
    base = base.sort_values(["rk", "time"]).groupby(KEY + ["side"], as_index=False).tail(1)
    best = base.groupby(KEY)["rk"].transform("max")
    return base[base["rk"] == best]


def _base_latest(log: pd.DataFrame) -> pd.DataFrame:
    """Per game: its latest daily price run (the `flag` snapshot or a later `refresh`), whole, so
    the lines are the ones the books had then; plus both sides of any flagged bet whose line is
    gone by that run. A game with no pricing snapshot yet: its latest opening snapshot, per prop."""
    pr = log[log["snapshot"].isin(["flag", "refresh"])]
    cur = pr[pr["time"] == pr.groupby("game_id")["time"].transform("max")]
    have = pd.MultiIndex.from_frame(cur[KEY])
    fl = pr[(pr["snapshot"] == "flag") & _is_flagged(pr["flagged"])]
    bet_keys = pd.MultiIndex.from_frame(fl[KEY]).difference(have) if len(fl) else have[:0]
    kept = pr[(pr["snapshot"] == "flag") & pd.MultiIndex.from_frame(pr[KEY]).isin(bet_keys)] if len(bet_keys) else pr.iloc[0:0]
    op = log[(log["snapshot"] == "open") & ~log["game_id"].isin(set(pr["game_id"]))]
    op = op.sort_values("time").groupby(KEY + ["side"], as_index=False).tail(1)
    return pd.concat([cur, kept, op], ignore_index=True)


def _results_by_line(out: pd.DataFrame, log: pd.DataFrame, res: pd.DataFrame, settle=None) -> pd.DataFrame:
    """Rows shown at a line the pricing snapshot didn't grade (a refresh line): the result from the
    player's graded stat for that game, as grading would settle it (void if he didn't play). A prop
    with no graded pricing row for that player and stat (it first appeared in a refresh run) is
    settled from the box scores by the grader's own rule (proplog.Settle; fix H7, Dec 14, 2026):
    games not in the box scores yet, and players whose snap counts aren't in, stay blank."""
    if not len(out):
        return out
    need = out["result"].isna() | (out["result"] == "") if "result" in out else pd.Series(True, index=out.index)
    if len(res):
        g = log[log["snapshot"] == "flag"][["row_id", "game_id", "player_id", "stat"]].merge(res[["row_id", "result", "actual"]], on="row_id")
    else:
        g = pd.DataFrame(columns=["game_id", "player_id", "stat", "result", "actual"])
    void = set(zip(*[g.loc[g["result"] == "void", c] for c in ("game_id", "player_id")]))
    act = g[g["actual"].notna()].groupby(["game_id", "player_id", "stat"])["actual"].first()
    left = []
    for i in out.index[need.to_numpy()]:
        k = (out.at[i, "game_id"], out.at[i, "player_id"])
        if (k + (out.at[i, "stat"],)) in act.index:
            y = float(act.loc[k + (out.at[i, "stat"],)])
            L = float(out.at[i, "line"])
            out.at[i, "actual"] = y
            out.at[i, "result"] = "push" if y == L else ("win" if y > L else "loss")
        elif k in void:
            out.at[i, "result"] = "void"
        else:
            left.append(i)
    if not left:
        return out
    if settle is None:
        settle = PLOG.Settle(out.loc[left, "season"].dropna().astype(int).unique())
    for i in left:
        r = out.loc[i]
        st = settle.status(r["game_id"], r["player_id"], r["season"], r["week"], [r["team"]],
                           commence=r.get("commence") if pd.notna(r.get("commence")) else r.get("time"))
        if st in ("pending", "wait"):
            continue
        if st == "void":
            out.at[i, "result"] = "void"
            continue
        y = settle.value(r["game_id"], r["player_id"], r["stat"])
        L = float(r["line"])
        out.at[i, "actual"] = y
        out.at[i, "result"] = "push" if y == L else ("win" if y > L else "loss")
    return out


def records(log: pd.DataFrame, res: pd.DataFrame, view: str = "pricing") -> pd.DataFrame:
    """One row per prop (both sides together). view="pricing": at its pricing snapshot, or latest
    open one (the record's view). view="latest": each game's latest daily price run (_base_latest),
    what the page shows; bet marks and stakes still come from the pricing snapshot."""
    if log.empty:
        return pd.DataFrame()
    log = log.copy()
    log["line"] = log["line"].astype(float)
    log["week"] = log["game_id"].map(_week)
    base = _base_latest(log) if view == "latest" else _base_pricing(log)
    over = base[base["side"] == "over"].set_index(KEY)
    under = base[base["side"] == "under"].set_index(KEY)
    idx = over.index.union(under.index)
    o, u = over.reindex(idx), under.reindex(idx)
    first = o.combine_first(u)
    out = pd.DataFrame(index=idx)
    for c in ("season", "week", "player", "team", "pos", "stat", "proj", "books", "commence", "time", "snapshot",
              "n_books", "one_sided", "hold"):
        out[c] = first[c]
    out["p_over"] = o["our_p"]
    out["p_under"] = u["our_p"].where(u["our_p"].notna(), 1 - o["our_p"] - o["our_push"])
    out["p_push"] = first["our_push"]
    out["fair_over"] = o["fair"].where(o["fair"].notna(), 1 - u["fair"])
    out["edge_over"], out["edge_under"] = o["edge"], u["edge"]
    out["ev_over"], out["ev_under"] = o["ev"], u["ev"]
    out["price_over"], out["price_under"] = o["price"], u["price"]
    out["book_over"], out["book_under"] = o["book"], u["book"]
    out["flag_over"] = o["flagged"].fillna(0).astype(bool)
    out["flag_under"] = u["flagged"].fillna(0).astype(bool)
    out["stake_over"], out["stake_under"] = o["stake"], u["stake"]
    out["why_not"] = first["why_not"]
    out["row_over"], out["row_under"] = o["row_id"], u["row_id"]
    out = out.reset_index()
    # market-only tags (propmarket.market_tags), by the pricing row's id
    tg = PLOG.read_tags()
    if len(tg):
        tg = tg.drop_duplicates("row_id").set_index("row_id")
        to, tu = tg.reindex(out["row_over"]), tg.reindex(out["row_under"])
        out["book_gap"] = to["book_gap"].where(to["book_gap"].notna(), tu["book_gap"]).to_numpy()
        out["middle"] = to["middle"].where(to["middle"].notna(), tu["middle"]).fillna(0).to_numpy()
        out["ladder_gap"] = to["ladder_gap"].where(to["ladder_gap"].notna(), tu["ladder_gap"]).to_numpy()
        out["tag_book"] = to["tag_book"].where(to["tag_book"].notna(), tu["tag_book"]).to_numpy()
        out["take"] = np.where(to["take"].notna() & (to["take"] != ""), to["take"], np.where(tu["take"].notna(), tu["take"], "")).astype(object)
    else:
        out["book_gap"] = out["tag_book"] = out["take"] = None
        out["middle"], out["ladder_gap"] = 0, np.nan
    nw = PLOG.read_new()
    if len(nw):
        nw = nw.drop_duplicates("row_id").set_index("row_id")
        pno, pnu = nw["our_p_new"].reindex(out["row_over"]).to_numpy(), nw["our_p_new"].reindex(out["row_under"]).to_numpy()
        out["pn_over"] = pno
        out["proj_new"] = nw["proj_new"].reindex(out["row_over"]).to_numpy()
        out["pn_under"] = np.where(np.isnan(pnu), 1 - pno - nw["our_push_new"].reindex(out["row_over"]).fillna(0).to_numpy(), pnu)
    else:
        out["pn_over"] = out["pn_under"] = out["proj_new"] = np.nan

    # closing line for the same player and market: same line if the books still had it
    cl = log[log["snapshot"] == "close"]
    if len(cl):
        c_over = cl[cl["side"] == "over"].sort_values("time").groupby(KEY).tail(1)
        same = c_over.set_index(KEY)[["fair", "price"]].rename(columns={"fair": "close_fair_over", "price": "close_price_over"})
        out = out.join(same, on=KEY)
        main = cl[~cl["market"].str.endswith("_alternate")]
        cline = main.groupby(["game_id", "player_id", "market"])["line"].median().rename("close_line")
        out = out.join(cline, on=["game_id", "player_id", "market"])
    else:
        out["close_fair_over"] = out["close_price_over"] = out["close_line"] = np.nan

    # results (graded on the pricing rows)
    if len(res):
        r = res.set_index("row_id")
        for side in ("over", "under"):
            rr = r.reindex(out[f"row_{side}"])
            out[f"res_{side}"] = rr["result"].to_numpy()
            out[f"actual_{side}"] = rr["actual"].to_numpy()
        out["actual"] = out["actual_over"].where(out["actual_over"].notna(), out["actual_under"])
        out["result"] = np.where(out["res_over"].isin(["win", "loss", "push"]), out["res_over"],
                                 np.where(out["res_under"] == "win", "loss", np.where(out["res_under"] == "loss", "win",
                                          out["res_under"])))     # result of the over
        out.loc[out["result"].isin(["void"]), "actual"] = np.nan
    else:
        out["actual"], out["result"] = np.nan, None
    if view == "latest":
        # bet marks and stakes are decided at the pricing snapshot: carry them to the same prop
        fl = log[log["snapshot"] == "flag"]
        for side in ("over", "under"):
            f = fl[fl["side"] == side].sort_values("time").groupby(KEY).tail(1).set_index(KEY)
            j = pd.MultiIndex.from_frame(out[KEY])
            out[f"flag_{side}"] = _is_flagged(f["flagged"]).reindex(j).fillna(False).astype(bool).to_numpy()
            out[f"stake_{side}"] = f["stake"].reindex(j).to_numpy()
        out["result"] = out["result"].astype(object)
        out = _results_by_line(out, log, res)
    return out


def _move(r) -> float | None:
    """Points the main line moved toward the side we preferred (positive = toward us)."""
    if pd.isna(r["close_line"]) or str(r["market"]).endswith("_alternate"):
        return None
    side_over = (r["p_over"] or 0) / max((r["p_over"] or 0) + (r["p_under"] or 0), 1e-9) > (r["fair_over"] or 0.5)
    return float(r["close_line"] - r["line"]) * (1 if side_over else -1)


def summary(x: pd.DataFrame) -> dict:
    if x.empty:
        return {"props": 0}
    main = x[~x["market"].str.endswith("_alternate")]
    # a quarterback the books post passing lines for while the board has him at 0 passes (why_not "starter",
    # propmarket.starter_conflict, from Dec 10, 2026): his numbers are not the board's view, so they are not in its record
    conflict = x["why_not"].astype(str).str.contains(r"(?:^|,)starter(?:,|$)") if "why_not" in x else pd.Series(False, index=x.index)
    dec = x[~conflict & x["result"].isin(["win", "loss"]) & x["fair_over"].notna() & x["p_over"].notna()]
    hit = (dec["result"] == "win").astype(float)
    ours = dec["p_over"] / (dec["p_over"] + dec["p_under"])
    old = ours
    if "pn_over" in dec:                          # weeks priced with both: the page shows only the New chances (Oct 31, 2026)
        nw = dec["pn_over"] / (dec["pn_over"] + dec["pn_under"])
        ours = nw.where(nw.notna(), ours)
    # line moves leave out the same starter-conflict rows as the record (fix H12, Dec 15, 2026; review F-17)
    mvm = main[~conflict.loc[main.index]]
    mv = mvm.apply(_move, axis=1).dropna() if len(mvm) else pd.Series(dtype=float)
    fl = []
    for side in ("over", "under"):
        f = x[x[f"flag_{side}"] & x["result"].isin(["win", "loss", "push"])]
        won = (f["result"] == ("win" if side == "over" else "loss"))
        fl += list(np.where(f["result"] == "push", 0.0, np.where(won, 1.0, -1.0)))
    # model-agreed unders, a record only (Nov 9, 2026; claude/betting-strategies.md strategy 4): main-line unders
    # where the board's over chance is below AGREE, passing yards and quarterback rushing left out; never a bet
    au = dec[~dec["market"].str.endswith("_alternate") & dec["price_under"].notna()
             & (dec["stat"] != "pass_yds") & ~((dec["pos"] == "QB") & dec["stat"].isin(["rush_yds", "carries"]))]
    au = au[(au["p_over"] / (au["p_over"] + au["p_under"])) < AGREE]
    au_won = au["result"] == "loss"                                   # the over lost: the under won
    au_ret = np.where(au_won, O.american_to_decimal(au["price_under"]) - 1, -1.0) if len(au) else np.array([])
    return {
        "props": int(len(x)), "main_lines": int(len(main)), "ladder_rungs": int(len(x) - len(main)),
        "agreed_unders": {"n": int(len(au)), "record": f"{int(au_won.sum())}-{int((~au_won).sum())}",
                          "return": _num(au_ret.mean(), 4) if len(au) else None},
        "players": int(x["player_id"].nunique()), "games": int(x["game_id"].nunique()),
        "graded": int(len(dec)),
        "brier_ours": _num(D.brier(ours, hit), 5) if len(dec) else None,
        "brier_books": _num(D.brier(dec["fair_over"], hit), 5) if len(dec) else None,
        "moved_toward": _num((mv > 0).mean(), 3) if len(mv) else None,
        "moved_away": _num((mv < 0).mean(), 3) if len(mv) else None,
        "moved_points": _num(mv.mean(), 2) if len(mv) else None, "moved_n": int(len(mv)),
        "flagged": int((x["flag_over"] | x["flag_under"]).sum()),
        "book_gaps": int(x["book_gap"].map(lambda v: isinstance(v, str) and bool(v)).sum()) if "book_gap" in x else 0,
        "middles": int(x["middle"].fillna(0).astype(bool).sum()) if "middle" in x else 0,
        "ladder_gaps": int((x["ladder_gap"].abs() > LADDER_GAP).sum()) if "ladder_gap" in x else 0,
        "flag_record": f"{fl.count(1.0)}-{fl.count(-1.0)}-{fl.count(0.0)}",
        "new": _new_vs(dec, hit, old),
        "calibration": D.calibration_table(ours, hit, np.r_[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]) if len(dec) else [],
        "calibration_books": D.calibration_table(dec["fair_over"], hit, np.r_[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]) if len(dec) else [],
    }


def _new_vs(dec, hit, ours) -> dict | None:
    """The new projections against the current ones and the books, on the props both priced."""
    if "pn_over" not in dec:
        return None
    m = dec["pn_over"].notna().to_numpy()
    if not m.any():
        return None
    new = dec["pn_over"][m] / (dec["pn_over"][m] + dec["pn_under"][m])
    return {"n": int(m.sum()), "brier_new": _num(D.brier(new, hit[m]), 5), "brier_ours": _num(D.brier(ours[m], hit[m]), 5),
            "brier_books": _num(D.brier(dec["fair_over"][m], hit[m]), 5)}


# A quarterback's rush attempts are priced with his expected kneel-downs (nflmodel/kneels.py) in
# rows priced from this UTC time on; the page labels those rows so the number is not read as his
# carries on the Players tab. Earlier rows keep the plain label: they were priced without kneels.
KNEELS_FROM = "2026-11-10 00:00:00"
KNEELS_LABEL = "Rush attempts (with kneels)"


AGREE = 0.35                          # model-agreed under: the board's over chance below this
# Every bare time in a props file (a row's "at", a week's "priced_at", the index's "updated") is UTC:
# the prop log's clock (proplog._now). Each file says so in "times" (Dec 29, 2026, tracker item W11);
# the values and their format are unchanged, because the pages and SHADE_FROM below read them as they are.
TIMES = "UTC"
SHADE_FROM = "2026-11-10 00:00:00"    # rows priced from here carry the shaded books' number (propshade.py)


def _plain_fair(r) -> float | None:
    """The books' vig-free over chance before the shade, from the row's two-sided prices (the
    unweighted average over books), for the page's hover."""
    try:
        bk = json.loads(r["books"]) if isinstance(r["books"], str) else (r["books"] or {})
    except ValueError:
        return None
    ps = [float(O.no_vig_power(float(q[0]), float(q[1]))[0]) for q in bk.values() if q and q[0] is not None and q[1] is not None]
    return float(np.mean(ps)) if ps else None


def _rec(r) -> dict:
    kn = r["stat"] == "carries" and r["pos"] == "QB" and str(r["time"]) >= KNEELS_FROM
    sh = propshade.shade_for(r["stat"], r["pos"]) if (str(r["time"]) >= SHADE_FROM and not r.get("one_sided")) else 0.0
    return {
        **({"sl": KNEELS_LABEL} if kn else {}),
        **({"sh": round(sh, 4), "fr": _num(_plain_fair(r))} if sh else {}),
        "g": r["game_id"], "id": r["player_id"], "n": r["player"], "t": r["team"], "pos": r["pos"], "s": r["stat"],
        "alt": bool(str(r["market"]).endswith("_alternate")), "L": _num(r["line"], 1), "mu": _num(r["proj"], 1),
        "po": _num(r["p_over"]), "pu": _num(r["p_under"]), "pp": _num(r["p_push"]), "fo": _num(r["fair_over"]),
        "pno": _num(r.get("pn_over")), "pnu": _num(r.get("pn_under")), "mun": _num(r.get("proj_new"), 1),
        "eo": _num(r["edge_over"]), "eu": _num(r["edge_under"]), "vo": _num(r["ev_over"]), "vu": _num(r["ev_under"]),
        "bk": _books(r["books"]), "fl": "over" if r["flag_over"] else "under" if r["flag_under"] else None,
        "wn": r["why_not"] if isinstance(r["why_not"], str) else "",
        "snap": r["snapshot"], "at": r["time"], "ko": r["commence"],
        "cL": _num(r.get("close_line"), 1), "cfo": _num(r.get("close_fair_over")),
        # market-only tags: bg = the two books' lines a step apart, mid = a middle, lg = ladder-rung
        # gap against the book's own main line (over terms), tb = that book, take = the side to take
        "bg": r.get("book_gap") if isinstance(r.get("book_gap"), str) and r.get("book_gap") else None,
        "mid": bool(r.get("middle")) if r.get("middle") is not None and not pd.isna(r.get("middle")) else False,
        "lg": _num(r.get("ladder_gap")), "tb": r.get("tag_book") if isinstance(r.get("tag_book"), str) and r.get("tag_book") else None,
        "take": r.get("take") if isinstance(r.get("take"), str) and r.get("take") else None,
        "y": _num(r.get("actual"), 1), "res": r.get("result") if isinstance(r.get("result"), str) else None,
        # the tracked wind-under tag (windtag.py, Dec 2, 2026): game-day forecast mph, main lines only
        **({"wu": _num(r.get("wu"), 1)} if r.get("wu") is not None and not pd.isna(r.get("wu")) and not str(r["market"]).endswith("_alternate") else {}),
    }


def _rows(x: pd.DataFrame) -> list[dict]:
    return [_rec(r) for r in x.sort_values(["game_id", "player", "stat", "market", "line"]).to_dict("records")]


def build(out_dir=OUT) -> dict:
    log, res = PLOG.read_log(), PLOG.read_results()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pricing").mkdir(exist_ok=True)
    rec = records(log, res)                       # the pricing view: summaries, wind tag, machine readers
    shown = records(log, res, view="latest")      # what the page shows (Dec 9, 2026)
    wind = {}
    try:   # the tracked wind-under tag; a failure never stops the props board
        wlog = windtag.update(rec)
        wt = windtag.tags(wlog)
        for x in (rec, shown):
            if len(x):
                x["wu"] = [wt.get((g, str(p), s)) for g, p, s in zip(x["game_id"], x["player_id"], x["stat"])]
        wind = windtag.record(windtag.grade(wlog, log, res))
    except Exception as exc:   # noqa: BLE001
        print(f"  wind tag skipped: {exc}")
    weeks = []
    if len(rec):
        sh = dict(iter(shown.groupby(["season", "week"]))) if len(shown) else {}
        for (season, week), x in rec.groupby(["season", "week"]):
            f = f"{int(season)}_w{int(week):02d}.json"
            summ = summary(x)
            _dump(out_dir / "pricing" / f, {"season": int(season), "week": int(week), "times": TIMES, "view": "pricing", "props": _rows(x)})
            y = sh.get((season, week), x)
            pt = y.loc[y["snapshot"].isin(["flag", "refresh"]), "time"]
            body = {"season": int(season), "week": int(week), "times": TIMES, "view": "latest",
                    "priced_at": str(pt.max()) if len(pt) else None, "summary": summ, "props": _rows(y)}
            _dump(out_dir / f, body)
            weeks.append({"file": f, "season": int(season), "week": int(week), **{k: v for k, v in summ.items() if not k.startswith("calibration")}})
    ix = {"updated": PLOG._now(), "times": TIMES, "flags_on": _flags_on(), "weeks": weeks, "wind_tag": wind,
          "season": summary(rec) if len(rec) else {"props": 0}}
    _dump(out_dir / "index.json", ix)
    return ix


def _flags_on() -> bool:
    from .propmarket import FLAGS_ON
    return bool(FLAGS_ON)
