"""P5 (Dec 3, 2026): where does the NFL player model's low lean at the main lines sit?

A diagnosis, not a model test: nothing is changed and there is no keep rule. Plan (the eight splits,
fixed before any run): Project doc claude/plan-nfl-prop-under-lean-diagnosis-2026-12-03.md.

Population: the live prop log (data/props/prop_log.csv, 2026 week 8 on) joined to its results;
two-sided main lines, the over, graded win or loss, the first time each prop was logged.
gap = share that went over minus the model's chance of the over. Standard errors clustered by game.

  1 by stat and position        5 posted by the books or not (same position, same projection band)
  2 level or spread             6 clear role or not
  3 volume or efficiency        7 weeks 8-10 against 11 on
  4 bet-time against game-day   8 the same table on 2023-25 backfilled lines, today's widths

A split is called out only if one side carries at least half the gap and differs from the other by
two standard errors.

    python experiments/nfl_prop_lean_diag.py        # writes experiments/out/nfl_prop_lean_diag.json
"""
from __future__ import annotations
def _prop_log(path):
    """The NFL prop log became weekly files under data/props/prop_log/ on Dec 19, 2026 (review item B1).
    Given the old prop_log.csv path, hand pandas the weekly files joined, header once (same rows,
    same order as nflmodel.proplog.read_log). The old file is used if it still exists."""
    import glob as _g, io as _io, os as _os
    path = str(path)
    if _os.path.exists(path):
        return path
    files = sorted(_g.glob(_os.path.join(path[:-len(".csv")], "*.csv")))
    if not files:
        return path
    parts = []
    for i, f in enumerate(files):
        with open(f, newline="") as fh:
            t = fh.read()
        parts.append(t if i == 0 else t.split("\n", 1)[1] if "\n" in t else "")
    return _io.StringIO("".join(parts))


import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nflmodel import config as C, propbackfill as B, propmarket as PM, props as P  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "out" / "nfl_prop_lean_diag.json"
ROOT = Path(__file__).resolve().parent.parent
VOL = {"rush_yds": ("carries", "rush_yds"), "rec_yds": ("targets", "rec_yds")}


def cse(d, key):
    """Mean and its standard error, clustered by key."""
    df = pd.DataFrame({"d": np.asarray(d, float), "k": np.asarray(key)}).dropna()
    if len(df) < 2:
        return (float(df.d.mean()) if len(df) else float("nan")), float("nan"), int(len(df))
    g = df.groupby("k").d.agg(["sum", "count"])
    n, m = len(df), len(g)
    mean = df.d.mean()
    r = g["sum"] - mean * g["count"]
    se = float(np.sqrt((r ** 2).sum() * m / (m - 1)) / n) if m > 1 else float("nan")
    return float(mean), se, n


def row(d, col="gap"):
    m, se, n = cse(d[col], d.game_id)
    return {"n": n, "gap": round(m, 4), "se": round(se, 4), "over_rate": round(float(d.y.mean()), 4) if n else None,
            "model": round(float(d.p.mean()), 4) if n else None, "books": round(float(d.fair.mean()), 4) if n and "fair" in d else None}


def split(d, by, col="gap"):
    """Rows per group, each with its share of the total gap, and the 2-SE test between two sides."""
    out = {}
    tot = d[col].sum()
    for k, g in d.groupby(by):
        r = row(g, col)
        r["share_of_gap"] = round(float(g[col].sum() / tot), 3) if tot else None
        out[str(k)] = r
    return out


def two_sided(d, mask, col="gap"):
    a, b = d[mask], d[~mask]
    ma, sa, na = cse(a[col], a.game_id)
    mb, sb, nb = cse(b[col], b.game_id)
    diff, se = ma - mb, float(np.sqrt(sa ** 2 + sb ** 2))
    tot = d[col].sum()
    share = float(a[col].sum() / tot) if tot else float("nan")
    return {"yes": {"n": na, "gap": round(ma, 4), "se": round(sa, 4), "share_of_gap": round(share, 3)},
            "no": {"n": nb, "gap": round(mb, 4), "se": round(sb, 4), "share_of_gap": round(1 - share, 3)},
            "difference": round(diff, 4), "se": round(se, 4),
            "called_out": bool(abs(diff) >= 2 * se and max(share, 1 - share) >= 0.5 and min(na, nb) >= 100)}


def chance(table_rows, model, stat_col="stat"):
    """The model's chance of the over at each row's line, from a projection table's rows."""
    out = pd.Series(np.nan, index=table_rows.index)
    for (stat, grp), g in table_rows.groupby([stat_col, "group"]):
        if (stat, grp) not in model.counts and (stat, grp) not in model.yards:
            continue
        over, push, under = model.probs(g.reset_index(drop=True), stat, grp, g["line"].to_numpy(float))
        out.loc[g.index] = np.asarray(over) / (np.asarray(over) + np.asarray(under))
    return out


def live():
    lg = pd.read_csv(_prop_log(ROOT / "data/props/prop_log.csv"), low_memory=False, dtype={"player_id": str})
    rs = pd.read_csv(ROOT / "data/props/prop_results.csv")
    acct = {"rows_logged": int(len(lg))}
    d = lg[~lg.market.str.contains("alternate") & (lg.one_sided == 0)]
    acct["two_sided_main_rows"] = int(len(d))
    d = d[(d.side == "over") & d.our_p.notna()]
    acct["over_rows_with_model_chance"] = int(len(d))
    d = d.merge(rs[["row_id", "actual", "result"]], on="row_id", how="left")
    acct["not_graded_yet"] = int(d.result.isna().sum())
    acct["void"] = int((d.result == "void").sum())
    d = d[d.result.isin(["win", "loss"])]
    acct["graded_win_or_loss"] = int(len(d))
    d = d.sort_values("time").drop_duplicates(["game_id", "player_id", "market"], keep="first")
    acct["first_log_per_prop"] = int(len(d))
    d["y"] = (d.result == "win").astype(float)
    d["p"] = d.our_p.astype(float)
    d["gap"] = d.y - d.p
    return d.reset_index(drop=True), acct


def main():
    from props_calibration import load_proj
    from props_real_lines import load_pregame, priced
    model = P.PropModel.load()
    d, acct = live()
    res = {"plan": "claude/plan-nfl-prop-under-lean-diagnosis-2026-12-03.md", "accounting": acct}
    res["all"] = row(d)
    brier = lambda p, y: float(((p - y) ** 2).mean())
    res["all"]["brier_model"], res["all"]["brier_books"] = round(brier(d.p, d.y), 5), round(brier(d.fair, d.y), 5)
    res["snapshot_of_first_log"] = d.snapshot.value_counts().to_dict()

    # 1 by stat and position
    d["sp"] = d.stat + " " + d.pos
    res["1_by_stat_pos"] = split(d, "sp")

    # 2 level or spread: where the projection and the result sit against the line
    lv = {}
    for k, g in d.groupby("sp"):
        a, sa, n = cse(g.proj - g.line, g.game_id)
        b, sb, _ = cse(g.actual - g.line, g.game_id)
        lv[k] = {"n": n, "proj_minus_line": round(a, 2), "se": round(sa, 2), "actual_minus_line": round(b, 2), "se_actual": round(sb, 2),
                 "median_actual_minus_line": round(float((g.actual - g.line).median()), 2), "line": round(float(g.line.mean()), 1),
                 "proj_below_line_share": round(float((g.proj < g.line).mean()), 3),
                 "over_rate_when_proj_within_10pct": round(float(g[(g.proj - g.line).abs() <= 0.1 * g.line].y.mean()), 3)
                 if ((g.proj - g.line).abs() <= 0.1 * g.line).sum() >= 30 else None,
                 "n_within_10pct": int(((g.proj - g.line).abs() <= 0.1 * g.line).sum())}
    res["2_level_or_spread"] = lv

    # the two projection tables for 2026 (bet-time and game-day)
    pre, gd = load_pregame(None), load_proj(None)
    keep = lambda t: t[(t.season == 2026)].copy()
    pre26, gd26 = keep(pre), keep(gd)
    key = ["game_id", "player_id"]
    j = d.merge(pre26.drop(columns=[c for c in ("pos", "team", "week", "season") if c in pre26.columns]), on=key, how="left", suffixes=("", "_t"))
    acct["matched_to_bet_time_table"] = int(j["group"].notna().sum())

    # 3 volume or efficiency (bet-time table's own parts, against the box score)
    ve = {}
    for stat, (v, yd) in VOL.items():
        for pos, g in j[(j.stat == stat) & j["group"].notna() & j[f"{v}_proj"].notna()].groupby("pos"):
            pv, py = g[f"{v}_proj"].to_numpy(float), g[f"{yd}_proj"].to_numpy(float)
            av, ay = g[v].fillna(0).to_numpy(float), g[yd].fillna(0).to_numpy(float)
            pe = np.divide(py, pv, out=np.zeros_like(py), where=pv > 0)
            ae = np.divide(ay, av, out=np.zeros_like(ay), where=av > 0)
            vol, eff = (av - pv) * pe, av * (ae - pe)
            a, sa, n = cse(vol, g.game_id)
            b, sb, _ = cse(eff, g.game_id)
            t, st, _ = cse(ay - py, g.game_id)
            ve[f"{stat} {pos}"] = {"n": n, "actual_minus_proj": round(t, 2), "se": round(st, 2), "from_volume": round(a, 2), "se_volume": round(sa, 2),
                                   "from_efficiency": round(b, 2), "se_efficiency": round(sb, 2),
                                   "volume_proj": round(float(pv.mean()), 2), "volume_actual": round(float(av.mean()), 2),
                                   "per_touch_proj": round(float(py.sum() / pv.sum()), 2), "per_touch_actual": round(float(ay.sum() / max(av.sum(), 1)), 2)}
    res["3_volume_or_efficiency"] = ve

    # 4 bet-time against game-day: the same props and lines, chance from each table
    jg = d.merge(gd26.drop(columns=[c for c in ("pos", "team", "week", "season") if c in gd26.columns]), on=key, how="left", suffixes=("", "_t"))
    both = j["group"].notna() & jg["group"].notna()
    x = d[both.to_numpy()].copy()
    x["p_bet"] = chance(j[both.to_numpy()], model).to_numpy()
    x["p_game"] = chance(jg[both.to_numpy()], model).to_numpy()
    x = x.dropna(subset=["p_bet", "p_game"])
    acct["scored_from_both_tables"] = int(len(x))
    f4 = {}
    for name, col in (("logged_by_the_board", "p"), ("bet_time_table", "p_bet"), ("game_day_table", "p_game")):
        m, se, n = cse(x.y - x[col], x.game_id)
        f4[name] = {"n": n, "gap": round(m, 4), "se": round(se, 4), "model": round(float(x[col].mean()), 4), "brier": round(brier(x[col], x.y), 5)}
    f4["books_brier"] = round(brier(x.fair, x.y), 5)
    dm, dse, _ = cse((x.y - x.p_bet) - (x.y - x.p_game), x.game_id)
    f4["bet_time_minus_game_day_gap"] = {"diff": round(dm, 4), "se": round(dse, 4)}
    f4["by_stat_pos"] = {k: {"n": int(len(g)), "bet_time_gap": round(float((g.y - g.p_bet).mean()), 4), "game_day_gap": round(float((g.y - g.p_game).mean()), 4)}
                         for k, g in x.groupby("sp") if len(g) >= 50}
    res["4_bet_time_vs_game_day"] = f4

    # 5 posted or not: actual minus projection for players the books posted against those they did not
    f5 = {}
    weeks = set(d.week.unique())
    t = pre26[pre26.week.isin(weeks) & pre26.played.astype(bool)]
    for stat, (v, yd) in VOL.items():
        posted = set(map(tuple, d.loc[d.stat == stat, key].to_numpy()))
        for pos, g in t[t["group"].isin(["RB", "WR", "TE"]) & t[f"{yd}_proj"].notna()].groupby("group"):
            g = g.assign(posted=[(a, b) in posted for a, b in zip(g.game_id, g.player_id)], miss=g[yd].fillna(0) - g[f"{yd}_proj"])
            if g.posted.sum() < 100:
                continue
            cuts = g.loc[g.posted, f"{yd}_proj"].quantile([0, 0.25, 0.5, 0.75, 1.0]).to_numpy()
            bands = {}
            for i in range(4):
                b = g[(g[f"{yd}_proj"] >= cuts[i]) & (g[f"{yd}_proj"] <= cuts[i + 1])]
                mp, sp_, n_p = cse(b[b.posted].miss, b[b.posted].game_id)
                mn, sn, n_n = cse(b[~b.posted].miss, b[~b.posted].game_id)
                bands[f"{cuts[i]:.0f}-{cuts[i + 1]:.0f}"] = {"posted_n": n_p, "posted_actual_minus_proj": round(mp, 2), "se": round(sp_, 2),
                                                            "not_posted_n": n_n, "not_posted_actual_minus_proj": round(mn, 2), "se_not": round(sn, 2)}
            mp, sp_, n_p = cse(g[g.posted].miss, g[g.posted].game_id)
            f5[f"{stat} {pos}"] = {"posted_n": n_p, "posted_actual_minus_proj": round(mp, 2), "se": round(sp_, 2), "bands": bands}
    res["5_posted_or_not"] = f5

    # 6 clear role, 7 week
    res["6_role_clear"] = two_sided(d, d.role_clear == 1)
    res["7_weeks_8_10_vs_later"] = two_sided(d, d.week <= 10)
    res["7_by_week"] = split(d, "week")

    # 8 the same table on 2023-25 backfilled lines (pricing snapshot, bet-time table, today's widths)
    f8, a8 = {}, []
    for season in (2023, 2024, 2025):
        snaps = B.load(season, "flag")
        fl = priced(pre, model, snaps[~snaps.market.str.contains("alternate")], season)
        n_in = int(snaps[~snaps.market.str.contains("alternate")].drop_duplicates(["game_id", "player", "market"]).shape[0])
        fl = fl[fl.y != fl.line].sort_values("book").drop_duplicates(["game_id", "player_id", "market"])
        fl = fl.assign(p=fl.our_over / (fl.our_over + fl.our_under), fair=fl.fair_over)
        fl["y"] = (fl.y > fl.line).astype(float)
        fl["gap"] = fl.y - fl.p
        fl["sp"] = fl.stat + " " + fl["group"]
        f8[str(season)] = {"all": row(fl), "by_stat_pos": split(fl, "sp")}
        a8.append({"season": season, "posted_main_props": n_in, "two_sided_matched_and_graded": int(len(fl))})
    res["8_backfilled_2023_25"] = f8
    acct["backfill"] = a8
    called = [k for k in ("6_role_clear", "7_weeks_8_10_vs_later") if res[k]["called_out"]]
    res["called_out"] = called
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps({k: res[k] for k in ("accounting", "all", "6_role_clear", "7_weeks_8_10_vs_later", "4_bet_time_vs_game_day")}, indent=1)[:5000])


if __name__ == "__main__":
    main()
