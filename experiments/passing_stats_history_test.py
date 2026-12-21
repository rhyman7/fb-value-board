"""Pre-set test: calibration history for NFL passing touchdowns, completions, attempts and interceptions
(Dec 5, 2026).

    PFF_DATA_DIR=<pff-data clone> python experiments/passing_stats_history_test.py

Rule written before running (Project doc claude/plan-nfl-passing-stats-history-test-2026-12-05.md). Follows
experiments/passing_history_test.py (passing yards, Dec 3, 2026), whose side table showed these four stats
also move with the history length. The board calibrates them on the previous season only
(players.walk_forward(ptable, first_test=season)).

Versions ("up to N seasons", never before 2013); current = the board, 1: A 2, B 3, C 6.
Pieces, each judged on its own: pass_td, completions, pass_att, ints. Only that stat's projection changes.
Rows: quarterbacks with 10+ projected attempts on the tests' fit who played.
Measures per stat, version minus the board, paired, SE clustered by game:
  1-2 RMSE tuning 2014-18, game-day and bet-time; 3-4 RMSE holdout 2019-25, game-day (seen on Dec 3) and
  bet-time; 5 Brier at the 2026 live DK/FD main line (data/props/prop_log.csv, first pricing snapshot of
  each prop, bet-time projections), judged only with 200+ scored props, else reported as thin.
Rule: a version is chosen per stat on tuning alone (better on both tuning measures; tie-break the lowest
game-day tuning RMSE). None better on both: the holdout is not read. Kept only if better on every judged
measure, each holdout RMSE gain >= 1 SE. Anything else is a trade-off, which waits (Dec 3, 2026 rule).

Writes experiments/out/passing_stats_history_test.json (scores only).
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import passing_history_test as H  # noqa: E402
from nflmodel import config as C  # noqa: E402

OUT = HERE / "out" / "passing_stats_history_test.json"
STATS = {"pass_td": "player_pass_tds", "completions": "player_pass_completions", "pass_att": "player_pass_attempts", "ints": "player_pass_interceptions"}
NAMES = {"A": 2, "B": 3, "C": 6}
BOOKS = ("draftkings", "fanduel")
MIN_PROPS = 200


def log_snaps(market: str, snapshot: str) -> pd.DataFrame:
    """The live 2026 prop log as two-sided DK/FD quotes: the first row of that snapshot for each prop."""
    log = pd.read_csv(_prop_log(C.DATA / "props" / "prop_log.csv"), low_memory=False)
    x = log[(log["market"] == market) & (log["snapshot"] == snapshot) & (log["side"] == "over")].sort_values("time")
    x = x.drop_duplicates(["game_id", "player_id"], keep="first" if snapshot == "flag" else "last")
    rows = []
    for r in x.itertuples(index=False):
        for bk, pr in json.loads(r.books).items():
            if bk in BOOKS and len(pr) == 2 and pr[0] is not None and pr[1] is not None:
                for side, price in (("over", pr[0]), ("under", pr[1])):
                    rows.append({"game_id": r.game_id, "player": r.player, "market": market, "line": float(r.line), "book": bk, "side": side, "price": float(price)})
    return pd.DataFrame(rows)


def lines_2026(base: pd.DataFrame, cand: pd.DataFrame, stat: str, snapshot: str) -> dict:
    import props_real_lines as RL
    from nflmodel import props as P
    from props_calibration import FAMILY
    snaps = log_snaps(STATS[stat], snapshot)
    acct = {"two_sided_book_lines_in": int(len(snaps) // 2), "props_in": int(snaps.drop_duplicates(["game_id", "player"]).shape[0]) if len(snaps) else 0}
    if snaps.empty:
        return {"n": 0, "accounting": acct}
    saved = P.PropModel.load()
    got = {}
    for k, t in (("now", base), ("cand", cand)):
        mdl = P.PropModel(FAMILY).fit(t[(t.season < 2026) & (t.season >= 2013)])
        if saved is not None:
            mdl.iso = saved.iso
        x = RL.priced(t, mdl, snaps, 2026)
        got[k] = x[x["stat"] == stat] if len(x) else x
    if got["now"].empty or got["cand"].empty:
        return {"n": 0, "accounting": acct}
    key = ["game_id", "nname", "market", "line", "book"]
    x = got["cand"].merge(got["now"][key + ["our_over", "our_under"]].rename(columns={"our_over": "b_over", "our_under": "b_under"}), on=key, how="inner")
    # one row per prop: the two books' fair chances averaged, the model's chance at each book's line averaged
    x["hit"] = np.where(x["y"] == x["line"], np.nan, (x["y"] > x["line"]).astype(float))
    acct["book_lines_priced"] = int(len(x)); acct["pushes_dropped"] = int(x["hit"].isna().sum())
    x = x.dropna(subset=["hit"])
    acct["props_scored"] = int(x.drop_duplicates(["game_id", "nname"]).shape[0])
    acct["not_priced_no_match_or_not_played_or_not_eligible"] = acct["two_sided_book_lines_in"] - acct["book_lines_priced"]
    acct["matched_pct"] = round(100 * acct["book_lines_priced"] / max(1, acct["two_sided_book_lines_in"]), 1)
    out = H.brier_out(x["b_over"] / (x["b_over"] + x["b_under"]), x["our_over"] / (x["our_over"] + x["our_under"]), x["fair_over"], x["hit"], x["game_id"].to_numpy(), {"accounting": acct})
    out["props"] = acct["props_scored"]
    out["judged"] = bool(acct["props_scored"] >= MIN_PROPS)
    return out


def main():
    T = H.nfl_tables()
    res = {"plan": "claude/plan-nfl-passing-stats-history-test-2026-12-05.md", "board_history": 1, "versions": NAMES, "stats": {}}
    M = {}
    for when in ("gameday", "bettime"):
        fr = T[when]["frame"]
        M[when] = (fr["played"].astype(bool) & (fr["active"] == 1) & (fr["group"] == "QB") & (fr["pass_att_proj"] >= 10)).to_numpy()
    res["rows"] = {when: {"projected_starter_rows_2014_25": int(((T[when]["frame"]["group"] == "QB") & (T[when]["frame"]["pass_att_proj"] >= 10) & T[when]["frame"]["season"].between(2014, 2025)).sum()),
                          "of_which_played": int((M[when] & T[when]["frame"]["season"].between(2014, 2025).to_numpy()).sum())} for when in M}
    for st in STATS:
        col = st + "_proj"
        F = {when: {n: H.with_proj(T[when]["frame"], T[when]["versions"][n], col) for n in (1, 2, 3, 6)} for when in ("gameday", "bettime")}
        chk = {when: round(float((F[when][6][col] - T[when]["frame"][col]).abs().max()), 6) for when in F}

        def e(when, n, lo, hi):
            fr = F[when][1]
            k = M[when] & fr["season"].between(lo, hi).to_numpy() & fr[st].notna().to_numpy()
            return H.err(fr[st].to_numpy()[k], fr[col].to_numpy()[k], F[when][n][col].to_numpy()[k], fr["game_id"].to_numpy()[k])

        r = {"check_six_equals_tests_fit_max_abs_diff": chk, "tuning": {v: {"gameday": e("gameday", n, 2014, 2018), "bettime": e("bettime", n, 2014, 2018)} for v, n in NAMES.items()}}
        ok = [v for v in NAMES if all(r["tuning"][v][w]["mse_diff"] < 0 for w in ("gameday", "bettime"))]
        r["better_on_both_tuning"] = ok
        if not ok:
            r["chosen"], r["verdict"] = None, "No version better than the board on both tuning measures: the holdout is not read, nothing kept."
        else:
            def raw_mse(n):                      # unrounded: touchdown RMSEs tie at three decimals
                fr = F["gameday"][1]
                k = M["gameday"] & fr["season"].between(2014, 2018).to_numpy() & fr[st].notna().to_numpy()
                return float(((F["gameday"][n][col].to_numpy()[k] - fr[st].to_numpy()[k]) ** 2).mean())
            r["tuning_gameday_mse_unrounded"] = {k: raw_mse(NAMES[k]) for k in ok}
            v = min(ok, key=lambda k: r["tuning_gameday_mse_unrounded"][k])
            n = NAMES[v]
            r["chosen"] = v
            r["holdout"] = {"gameday (seen Dec 3)": e("gameday", n, 2019, 2025), "bettime": e("bettime", n, 2019, 2025)}
            r["lines_2026_first_pricing_bettime"] = lines_2026(F["bettime"][1], F["bettime"][n], st, "flag")
            r["reported"] = {"lines_2026_close_gameday": lines_2026(F["gameday"][1], F["gameday"][n], st, "close"),
                             "holdout, every version": {k: {w: e(w, m, 2019, 2025) for w in ("gameday", "bettime")} for k, m in NAMES.items()},
                             "2026 so far": {k: {w: e(w, m, 2026, 2026) for w in ("gameday", "bettime")} for k, m in NAMES.items()}}
            L = r["lines_2026_first_pricing_bettime"]
            judged = [r["tuning"][v][w]["mse_diff"] < 0 for w in ("gameday", "bettime")] + [x["mse_diff"] < 0 for x in r["holdout"].values()]
            if L.get("judged"):
                judged.append(L["diff"] < 0)
            one_se = all(x["z"] <= -1 for x in r["holdout"].values())
            k = int(sum(judged))
            r["better_on"] = f"{k} of {len(judged)}"
            r["lines_judged"] = bool(L.get("judged"))
            r["verdict"] = ("KEPT (provisional)" if k == len(judged) and one_se else
                            f"Trade-off (waits): better on all {len(judged)} judged measures, a holdout gain under 1 SE" if k == len(judged) else f"Trade-off (waits): better on {k} of {len(judged)}")
        res["stats"][st] = r
        print(st, "|", r["verdict"], flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
