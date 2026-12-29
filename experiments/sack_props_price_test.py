"""NFL sack props: a pre-set price test (Dec 29, 2026).

    PFF_DATA_DIR=../pff-data python experiments/sack_props_price_test.py --stage tuning
    PFF_DATA_DIR=../pff-data python experiments/sack_props_price_test.py --stage holdout

Plan (saved before the past prices were pulled or scored): Project doc
claude/plan-sack-props-price-test-2026-12-29.md. Nothing on the boards, the model, the stakes or
the scheduled tasks changes. PFF rows are read from the private checkout; only scores are saved.

MODEL (fixed)  B from experiments/sack_pressure_check.py (past sacks and pressure), walk-forward
  as there, fitted twice: any sack credit (0.5+) and 1.0+. S the same way, for comparison only.
  Over 0.25 wins on any sack credit. Over 0.5 wins on 1.0+ and pushes on exactly 0.5. Unders
  are the complements. Other lines are counted and left out. A posted player gets a number if
  he has a model row for the game (1+ pass-rush snap) and 1+ earlier game.

BET (fixed)    At the pricing snapshot (`flag`), any posted side whose expected value at the
  model's chance is at or above the threshold, at the better price of DraftKings and FanDuel
  for the same line and side. Flat stake. One bet per player, game and side (the line with the
  higher expected value). Versions: threshold 0%, 5%, 10%.

SEASONS        tuning 2024; holdout 2025, read once for the chosen version. (Amended Dec 29, 2026,
  after the pull and before any price was scored: the Odds API's history holds no 2023 sack
  props. Also added then, reported only: the same rule at closing prices, return only.)

MEASURES (2, higher is better, SEs clustered by game)
  1 return       at the pricing-snapshot price.
  2 price move   the close's implied chance minus the pricing snapshot's, the bet's side at
                 the same book and line.

RULE  The version is chosen on tuning by return; it needs 30+ tuning bets and both measures
  above zero, or the holdout is not read. It passes only if both holdout measures are above
  zero by 1 SE on 100+ bets.

Writes experiments/out/sack_props_price_test_<stage>.json (scores only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import sack_pressure_check as SP  # noqa: E402
from nflmodel import odds as O, propbackfill as PB  # noqa: E402
from nflmodel.propmarket import norm_name  # noqa: E402

OUT = HERE / "out"
TUNING, HOLDOUT = [2024], [2025]   # amended Dec 29, 2026 before scoring: the history holds no 2023 sack props
THRESHOLDS = (0.0, 0.05, 0.10)
BOOKS = ("draftkings", "fanduel")
MIN_TUNING, MIN_HOLDOUT = 30, 100


def model_rows() -> pd.DataFrame:
    """Every defender-game with 1+ earlier game and finite inputs, with B and S chances for
    0.5+ and 1.0+ sacks, each fitted on the earlier seasons' eligible rows (as the check)."""
    d, q, _ = SP.load()
    f = SP.features(d, q)
    need = sorted(set(SP.S_FEATS + SP.P_FEATS))
    ok = f[need].notna().all(axis=1) & np.isfinite(f[need]).all(axis=1)
    elig = ok & (f["games_before"] >= SP.MIN_GAMES) & (f["exp_snaps"] >= SP.MIN_SNAPS)
    use = f[ok & (f["games_before"] >= 1)].copy()
    for target, tag in (("y_half", "half"), ("y", "one")):
        for m in ("B", "S"):
            use[f"p_{m}_{tag}"] = np.nan
            for s in sorted(set(TUNING + HOLDOUT)):
                tr = f[elig & (f["season"] >= SP.FIT_FROM) & (f["season"] < s)]
                b, mu, sd = SP._fit(tr[SP.MODELS[m]].to_numpy(float), tr[target].to_numpy(float))
                te = use["season"] == s
                Z = np.c_[np.ones(int(te.sum())), (use.loc[te, SP.MODELS[m]].to_numpy(float) - mu) / sd]
                use.loc[te, f"p_{m}_{tag}"] = 1 / (1 + np.exp(-Z @ b))
    names = pd.read_csv(SP.STATS / "players.csv").dropna(subset=["gsis_id"]).drop_duplicates("gsis_id").set_index("gsis_id")["display_name"]
    use["nname"] = use["gsis"].map(names).map(lambda s: norm_name(s) if isinstance(s, str) else None)
    return use[use["season"].isin(TUNING + HOLDOUT)]


def props(season: int, kind: str) -> pd.DataFrame:
    x = PB.load(season, kind)
    x = x[(x["market"] == "player_sacks") & x["book"].isin(BOOKS)].copy()
    if x.empty:
        return x
    x["season"] = season
    x["week"] = x["game_id"].str.split("_").str[1].astype(int)
    x["away"] = x["game_id"].str.split("_").str[2]
    x["home"] = x["game_id"].str.split("_").str[3]
    x["nname"] = x["player"].map(norm_name)
    x["side"] = x["side"].str.lower()
    return x


def attach(x: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    r = rows[["season", "week", "team", "nname", "gsis", "sacks", "game", "p_B_half", "p_B_one", "p_S_half", "p_S_one"]]
    r = r[~r.duplicated(["season", "week", "team", "nname"], keep=False)]
    a = x.merge(r.rename(columns={"team": "home"}), on=["season", "week", "home", "nname"], how="left")
    b = x.merge(r.rename(columns={"team": "away"}), on=["season", "week", "away", "nname"], how="left")
    for c in ("gsis", "sacks", "game", "p_B_half", "p_B_one", "p_S_half", "p_S_one"):
        a[c] = a[c].where(a[c].notna(), b[c])
    return a


def chances(x: pd.DataFrame, m: str) -> tuple[np.ndarray, np.ndarray]:
    """(win, push) chances of each posted side at the model's numbers; NaN for lines left out."""
    half, one = x[f"p_{m}_half"].to_numpy(float), x[f"p_{m}_one"].to_numpy(float)
    one = np.minimum(one, half)
    line, over = x["line"].to_numpy(float), (x["side"] == "over").to_numpy()
    win, push = np.full(len(x), np.nan), np.zeros(len(x))
    q, h = np.isclose(line, 0.25), np.isclose(line, 0.5)
    win[q & over], win[q & ~over] = half[q & over], 1 - half[q & ~over]
    win[h & over], win[h & ~over] = one[h & over], 1 - half[h & ~over]
    push[h] = (half - one)[h]
    return win, push


def settle(x: pd.DataFrame) -> np.ndarray:
    s, line, over = x["sacks"].to_numpy(float), x["line"].to_numpy(float), (x["side"] == "over").to_numpy()
    d = np.sign(np.round(s - line, 6))
    return np.where(over, d, -d)


def _se(v, groups) -> float:
    v = np.asarray(v, float)
    if len(v) < 2:
        return float("nan")
    g = pd.Series(v).groupby(np.asarray(groups)).sum()
    return float(g.std(ddof=1) * np.sqrt(len(g)) / len(v)) if len(g) > 1 else float("nan")


def _stat(v, groups) -> dict:
    v = pd.Series(np.asarray(v, float))
    ok = v.notna().to_numpy()
    v, groups = v[ok], np.asarray(groups)[ok]
    return {"n": int(len(v)), "mean": round(float(v.mean()), 5) if len(v) else None, "se": round(_se(v, groups), 5) if len(v) > 1 else None}


def build(seasons: list[int], rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    flags, closes, acct = [], [], []
    for s in seasons:
        fl, cl = props(s, "flag"), props(s, "close")
        a = {"season": s, "games_with_sack_props_flag": int(fl["game_id"].nunique()) if len(fl) else 0,
             "games_with_sack_props_close": int(cl["game_id"].nunique()) if len(cl) else 0,
             "posted_sides_flag": len(fl), "posted_sides_close": len(cl)}
        fl, cl = (attach(z, rows) if len(z) else z.assign(gsis=None) for z in (fl, cl))
        a["flag_matched_to_player"] = int(fl["gsis"].notna().sum()) if len(fl) else 0
        a["close_matched_to_player"] = int(cl["gsis"].notna().sum()) if len(cl) else 0
        a["flag_lines"] = {str(k): int(v) for k, v in fl["line"].value_counts().items()} if len(fl) else {}
        a["flag_sides"] = {str(k): int(v) for k, v in fl["side"].value_counts().items()} if len(fl) else {}
        a["flag_by_book"] = {str(k): int(v) for k, v in fl["book"].value_counts().items()} if len(fl) else {}
        a["close_by_book"] = {str(k): int(v) for k, v in cl["book"].value_counts().items()} if len(cl) else {}
        flags.append(fl)
        closes.append(cl)
        acct.append(a)
    return pd.concat(flags, ignore_index=True), pd.concat(closes, ignore_index=True), acct


def bets(fl: pd.DataFrame, cl: pd.DataFrame, m: str, thr: float) -> pd.DataFrame:
    x = fl[fl["gsis"].notna()].copy()
    if x.empty:
        return x
    win, push = chances(x, m)
    dec = O.american_to_decimal(x["price"].to_numpy(float))
    x["ev"] = win * (dec - 1) - (1 - win - push)
    x = x[x["ev"].notna() & (x["ev"] >= thr)]
    # better price across the two books for the same line and side, then the better line
    x = x.sort_values("ev", ascending=False).drop_duplicates(["season", "week", "gsis", "side"])
    if x.empty:
        return x
    x["res"] = settle(x)
    d = O.american_to_decimal(x["price"].to_numpy(float))
    x["profit"] = np.where(x["res"] > 0, d - 1, np.where(x["res"] < 0, -1.0, 0.0))
    c = cl[["season", "week", "gsis", "book", "side", "line", "price"]].dropna(subset=["gsis"]).drop_duplicates(["season", "week", "gsis", "book", "side", "line"])
    x = x.merge(c.rename(columns={"price": "close_price"}), on=["season", "week", "gsis", "book", "side", "line"], how="left")
    x["move"] = O.implied_prob(x["close_price"].astype(float)) - O.implied_prob(x["price"].astype(float))
    return x


def version_table(fl, cl, m="B") -> dict:
    out = {}
    for thr in THRESHOLDS:
        b = bets(fl, cl, m, thr)
        if b.empty:
            out[str(thr)] = {"bets": 0}
            continue
        w, l, p = int((b.res > 0).sum()), int((b.res < 0).sum()), int((b.res == 0).sum())
        out[str(thr)] = {"bets": len(b), "record": f"{w}-{l}-{p}", "return": _stat(b["profit"], b["game"]), "move": _stat(b["move"], b["game"]),
                         "avg_price_decimal": round(float(O.american_to_decimal(b["price"].to_numpy(float)).mean()), 3),
                         "by_book": {k: int(v) for k, v in b["book"].value_counts().items()},
                         "by_side_line": {f"{s} {ln}": int(n) for (s, ln), n in b.groupby(["side", "line"]).size().items()},
                         "by_season": {int(s): {"bets": len(g), "return": _stat(g["profit"], g["game"])} for s, g in b.groupby("season")}}
    return out


def books_vs_model(x: pd.DataFrame) -> dict:
    """Posted overs with a model number: Brier of B, S and the book's raw implied chance; and the
    return of betting every one."""
    o = x[(x["side"] == "over") & x["gsis"].notna() & x["line"].isin([0.25, 0.5])].copy()
    if o.empty:
        return {"overs": 0}
    res = settle(o)
    o = o[res != 0]
    y = (settle(o) > 0).astype(float)
    pb, _ = chances(o, "B")
    ps, _ = chances(o, "S")
    imp = O.implied_prob(o["price"].to_numpy(float))
    dec = O.american_to_decimal(o["price"].to_numpy(float))
    prof = np.where(y > 0, dec - 1, -1.0)
    g = o["game"].to_numpy()
    band = pd.cut(pd.Series(imp), [0, 0.2, 0.3, 0.4, 1.0], labels=["under 20%", "20-30%", "30-40%", "40%+"]).astype(str).to_numpy()
    return {"overs": len(o), "hit_rate": round(float(y.mean()), 4), "mean_implied": round(float(imp.mean()), 4),
            "mean_B": round(float(np.nanmean(pb)), 4), "mean_S": round(float(np.nanmean(ps)), 4),
            "brier_book_implied": round(float(((imp - y) ** 2).mean()), 5),
            "B_minus_book": _stat((pb - y) ** 2 - (imp - y) ** 2, g), "S_minus_book": _stat((ps - y) ** 2 - (imp - y) ** 2, g),
            "return_every_over": _stat(prof, g),
            "return_by_book": {b: _stat(prof[(o["book"] == b).to_numpy()], g[(o["book"] == b).to_numpy()]) for b in BOOKS},
            "return_by_price_band": {b: _stat(prof[band == b], g[band == b]) for b in sorted(set(band))}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tuning", "holdout"], required=True)
    a = ap.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    rows = model_rows()
    tpath = OUT / "sack_props_price_test_tuning.json"
    if a.stage == "tuning":
        fl, cl, acct = build(TUNING, rows)
        t = version_table(fl, cl)
        ok = {k: v for k, v in t.items() if v["bets"] >= MIN_TUNING}
        best = max(ok, key=lambda k: ok[k]["return"]["mean"]) if ok else None
        gate = bool(best and t[best]["return"]["mean"] > 0 and (t[best]["move"]["mean"] or 0) > 0)
        rep = {"stage": "tuning", "seasons": TUNING, "accounting": acct, "versions_B": t, "chosen": best, "gate": gate,
               "picked_with_S": version_table(fl, cl, "S"), "reported_at_close_prices": version_table(cl, cl),
               "books_vs_model_flag": books_vs_model(fl), "books_vs_model_close": books_vs_model(cl)}
    else:
        if not tpath.exists():
            sys.exit("run --stage tuning first")
        tun = json.loads(tpath.read_text())
        if not tun["gate"]:
            sys.exit("no version cleared the tuning gate: the holdout is not read")
        fl, cl, acct = build(HOLDOUT, rows)
        b = bets(fl, cl, "B", float(tun["chosen"]))
        r, mv = _stat(b["profit"], b["game"]), _stat(b["move"], b["game"])
        passed = bool(len(b) >= MIN_HOLDOUT and r["se"] and mv["se"] and r["mean"] - r["se"] > 0 and mv["mean"] - mv["se"] > 0)
        rep = {"stage": "holdout", "seasons": HOLDOUT, "accounting": acct, "chosen": tun["chosen"],
               "holdout_chosen": version_table(fl, cl)[tun["chosen"]], "verdict": "pass" if passed else "not kept",
               "picked_with_S": version_table(fl, cl, "S")[tun["chosen"]],
               "reported_at_close_prices": version_table(cl, cl)[tun["chosen"]],
               "books_vs_model_flag": books_vs_model(fl), "books_vs_model_close": books_vs_model(cl)}
    (OUT / f"sack_props_price_test_{a.stage}.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
