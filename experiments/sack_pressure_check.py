"""NFL sack props from pressure: a no-price check (pre-set rule, Dec 28, 2026).

    PFF_DATA_DIR=../pff-data python experiments/sack_pressure_check.py --stage tuning
    PFF_DATA_DIR=../pff-data python experiments/sack_pressure_check.py --stage holdout

Plan (saved before any sack model was fitted): Project doc
claude/plan-sack-props-pressure-check-2026-12-28.md. No board, model, stake or task changes;
no Odds API credits; no prices, so nothing can be kept from it. PFF rows are read from the
private pff-data checkout and never written anywhere: this script prints and saves scores only.

DEFINITIONS (fixed)
  Row       a defender in a regular-season game with 1+ PFF pass-rush snap who, before the game,
            had 4+ earlier games and a decayed average of 15+ pass-rush snaps.
  Outcome   1.0 or more official sacks (nflverse weekly player stats). Reported: 0.5 or more.
  Player    decayed with a half-life of 16 of his games, from 2016: official sacks per pass-rush
            snap (shrunk to his position group's earlier league rate with 300 snaps), PFF
            pressures per pass-rush snap (100 snaps), pass-rush snaps a game.
  Opponent  half-life 8 games: sacks allowed and pressures allowed per dropback, dropbacks a game.
  QB        the opponent's quarterback with the most dropbacks in the game; his sacks per
            pressured dropback over earlier games from 2016, shrunk to the league rate with 150.
  Models    logistic regressions on logs, fitted on earlier seasons only (2017 to the season before):
            S his sack rate, his snaps, opponent sacks allowed, opponent dropbacks.
            P his pressure rate, his snaps, opponent pressures allowed, QB sack-when-pressured
              rate, opponent dropbacks.
            B every input of S and P.

SEASONS   scored 2019-2025: tuning 2019-2022, holdout 2023-2025; 2026 reported only.

MEASURES AND RULE
  Brier and log loss, candidate minus S (lower is better), SE clustered by game. P or B is
  chosen on tuning by Brier and must beat S on both tuning measures, or the holdout is not
  read. The idea goes on only if the chosen version beats S on both holdout measures by 1 SE.

Needs: PFF_DATA_DIR (nfl/<season>/wNN_defense_pass_rush.csv.gz, wNN_passing_pressure.csv.gz) and
SACK_STATS_DIR holding nflverse's players.csv (gsis_id, pff_id) and week_<season>.csv
(player_id, season, week, season_type, team, opponent_team, position, def_sacks), 2016 on.
Writes experiments/out/sack_pressure_check_<stage>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
PFF = Path(os.environ.get("PFF_DATA_DIR", HERE.parent.parent / "pff-data"))
STATS = Path(os.environ.get("SACK_STATS_DIR", HERE.parent.parent / "sackdata"))
FIRST, FIT_FROM = 2016, 2017
TUNING, HOLDOUT = (2019, 2022), (2023, 2025)
HL_P, HL_T = 16.0, 8.0
K_SACK, K_PRESS, K_QB = 300.0, 100.0, 150.0
MIN_GAMES, MIN_SNAPS = 4, 15.0
S_FEATS = ["l_sack", "l_snaps", "l_opp_sack", "l_opp_db"]
P_FEATS = ["l_press", "l_snaps", "l_opp_press", "l_qb", "l_opp_db"]
MODELS = {"S": S_FEATS, "P": P_FEATS, "B": sorted(set(S_FEATS + P_FEATS))}


def _read(season: int, table: str, cols: list[str]) -> pd.DataFrame:
    parts = []
    for w in range(1, 19):
        f = PFF / "nfl" / str(season) / f"w{w:02d}_{table}.csv.gz"
        if f.exists():
            x = pd.read_csv(f, usecols=lambda c: c in cols)
            if len(x):
                parts.append(x.assign(season=season, week=w))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols + ["season", "week"])


def load() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    ids = pd.read_csv(STATS / "players.csv").dropna(subset=["gsis_id", "pff_id"])
    ids["pff_id"] = ids["pff_id"].astype(float).astype(int)
    idmap = ids.drop_duplicates("pff_id").set_index("pff_id")["gsis_id"]
    d_all, q_all, acct = [], [], []
    for s in range(FIRST, 2027):
        off = pd.read_csv(STATS / f"week_{s}.csv")
        off = off[off["season_type"] == "REG"]
        d = _read(s, "defense_pass_rush", ["player_id", "position", "team_name", "snap_counts_pass_rush", "total_pressures"])
        d = d[d["snap_counts_pass_rush"].fillna(0) >= 1]
        n0 = len(d)
        d["gsis"] = d["player_id"].map(idmap)
        n1 = int(d["gsis"].notna().sum())
        d = d[d["gsis"].notna()]
        d = d.merge(off[["player_id", "week", "team", "opponent_team", "def_sacks"]].rename(columns={"player_id": "gsis"}), on=["gsis", "week"], how="left")
        # PFF team name -> league team, learned from the rows that have an official stat line
        tm = d.dropna(subset=["team"]).groupby("team_name")["team"].agg(lambda v: v.mode().iat[0])
        d["team"] = d["team"].fillna(d["team_name"].map(tm))
        opp = off.drop_duplicates(["team", "week"]).set_index(["team", "week"])["opponent_team"]
        d["opp"] = d["opponent_team"].where(d["opponent_team"].notna(), pd.Series(list(zip(d["team"], d["week"])), index=d.index).map(opp))
        d["sacks"] = d["def_sacks"].fillna(0.0)
        n2 = int(d["opp"].notna().sum())
        d = d[d["opp"].notna()]
        q = _read(s, "passing_pressure", ["player_id", "pressure_dropbacks", "no_pressure_dropbacks", "pressure_sacks"])
        q["gsis"] = q["player_id"].map(idmap)
        q = q[q["gsis"].notna()].merge(off[["player_id", "week", "team"]].rename(columns={"player_id": "gsis"}), on=["gsis", "week"], how="inner")
        q["db"] = q["pressure_dropbacks"].fillna(0) + q["no_pressure_dropbacks"].fillna(0)
        d_all.append(d[["season", "week", "gsis", "position", "team", "opp", "snap_counts_pass_rush", "total_pressures", "sacks"]])
        q_all.append(q[["season", "week", "gsis", "team", "db", "pressure_dropbacks", "pressure_sacks"]])
        acct.append({"season": s, "pff_rows": n0, "with_league_id": n1, "with_team_and_opponent": n2})
    d = pd.concat(d_all, ignore_index=True).rename(columns={"snap_counts_pass_rush": "snaps", "total_pressures": "press"})
    d["press"] = d["press"].fillna(0.0)
    d["grp"] = d["position"].map(lambda p: p if p in ("ED", "DI", "LB") else "DB")
    return d, pd.concat(q_all, ignore_index=True), acct


def _decay_prior(df: pd.DataFrame, key: str, cols: list[str], hl: float) -> pd.DataFrame:
    """For each row, the decayed sums of `cols` (and of 1, as `n`) over the key's earlier rows."""
    df = df.sort_values(["season", "week"])
    f = 0.5 ** (1.0 / hl)
    out = {c: np.zeros(len(df)) for c in cols + ["n"]}
    pos = {k: i for i, k in enumerate(df.index)}
    for _, g in df.groupby(key, sort=False):
        acc = {c: 0.0 for c in cols + ["n"]}
        vals = {c: g[c].to_numpy(float) for c in cols}
        for j, ix in enumerate(g.index):
            i = pos[ix]
            for c in cols + ["n"]:
                out[c][i] = acc[c]
            for c in cols:
                acc[c] = acc[c] * f + vals[c][j]
            acc["n"] = acc["n"] * f + 1.0
    return pd.DataFrame({f"h_{c}": v for c, v in out.items()}, index=df.sort_values(["season", "week"]).index)


def features(d: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values(["season", "week"]).reset_index(drop=True)
    h = _decay_prior(d, "gsis", ["snaps", "press", "sacks"], HL_P)
    d = d.join(h)
    d["games_before"] = d.groupby("gsis").cumcount()
    # league rates by position group from earlier seasons
    lg = d.groupby(["season", "grp"])[["snaps", "press", "sacks"]].sum().reset_index()
    rows = []
    for s in sorted(d["season"].unique()):
        p = lg[lg["season"] < s].groupby("grp")[["snaps", "press", "sacks"]].sum()
        if len(p):
            rows.append(pd.DataFrame({"season": s, "grp": p.index, "lg_sack": (p["sacks"] / p["snaps"]).to_numpy(), "lg_press": (p["press"] / p["snaps"]).to_numpy()}))
    d = d.merge(pd.concat(rows, ignore_index=True), on=["season", "grp"], how="left")
    d["sack_rate"] = (d["h_sacks"] + K_SACK * d["lg_sack"]) / (d["h_snaps"] + K_SACK)
    d["press_rate"] = (d["h_press"] + K_PRESS * d["lg_press"]) / (d["h_snaps"] + K_PRESS)
    d["exp_snaps"] = d["h_snaps"] / d["h_n"].replace(0, np.nan)
    # opponent (the offense): per team-game allowed sacks, pressures, dropbacks
    tq = q.groupby(["season", "week", "team"])["db"].sum().rename("db").reset_index()
    ta = d.groupby(["season", "week", "opp"])[["sacks", "press"]].sum().reset_index().rename(columns={"opp": "team"})
    t = ta.merge(tq, on=["season", "week", "team"], how="inner").sort_values(["season", "week"]).reset_index(drop=True)
    th = _decay_prior(t, "team", ["sacks", "press", "db"], HL_T)
    t = t.join(th)
    lgt = t[["sacks", "press", "db"]].sum()
    t["opp_sack"] = (t["h_sacks"] + 100 * lgt["sacks"] / lgt["db"]) / (t["h_db"] + 100)
    t["opp_press"] = (t["h_press"] + 100 * lgt["press"] / lgt["db"]) / (t["h_db"] + 100)
    t["opp_db"] = (t["h_db"] / t["h_n"].replace(0, np.nan)).fillna(lgt["db"] / len(t))
    d = d.merge(t[["season", "week", "team", "opp_sack", "opp_press", "opp_db"]].rename(columns={"team": "opp"}), on=["season", "week", "opp"], how="left")
    # opposing quarterback: most dropbacks for the opponent that week; his earlier sack-when-pressured rate
    q = q.sort_values(["season", "week"]).reset_index(drop=True)
    q["pressure_dropbacks"] = q["pressure_dropbacks"].fillna(0.0)
    q["pressure_sacks"] = q["pressure_sacks"].fillna(0.0)
    q["c_pd"] = q.groupby("gsis")["pressure_dropbacks"].cumsum() - q["pressure_dropbacks"]
    q["c_ps"] = q.groupby("gsis")["pressure_sacks"].cumsum() - q["pressure_sacks"]
    lgq = q["pressure_sacks"].sum() / q["pressure_dropbacks"].sum()
    q["qb_p2s"] = (q["c_ps"] + K_QB * lgq) / (q["c_pd"] + K_QB)
    st = q.sort_values("db").groupby(["season", "week", "team"]).tail(1)[["season", "week", "team", "qb_p2s"]]
    d = d.merge(st.rename(columns={"team": "opp"}), on=["season", "week", "opp"], how="left")
    for c, src in (("l_sack", "sack_rate"), ("l_press", "press_rate"), ("l_snaps", "exp_snaps"), ("l_opp_sack", "opp_sack"),
                   ("l_opp_press", "opp_press"), ("l_opp_db", "opp_db"), ("l_qb", "qb_p2s")):
        d[c] = np.log(d[src].astype(float).clip(lower=1e-6))
    d["y"] = (d["sacks"] >= 1.0).astype(int)
    d["y_half"] = (d["sacks"] >= 0.5).astype(int)
    d["game"] = d["season"].astype(str) + "_" + d["week"].astype(str) + "_" + d[["team", "opp"]].min(axis=1) + "_" + d[["team", "opp"]].max(axis=1)
    return d


def _fit(X: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    b = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ b))
        W = p * (1 - p)
        step = np.linalg.solve(Z.T @ (Z * W[:, None]) + 1e-6 * np.eye(Z.shape[1]), Z.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b, mu, sd


def predict(e: pd.DataFrame, target: str = "y") -> pd.DataFrame:
    e = e.copy()
    for m in MODELS:
        e[f"p_{m}"] = np.nan
    for s in range(TUNING[0], 2027):
        tr, te = e[(e["season"] >= FIT_FROM) & (e["season"] < s)], e["season"] == s
        if not te.any():
            continue
        for m, feats in MODELS.items():
            b, mu, sd = _fit(tr[feats].to_numpy(float), tr[target].to_numpy(float))
            Z = np.c_[np.ones(int(te.sum())), (e.loc[te, feats].to_numpy(float) - mu) / sd]
            e.loc[te, f"p_{m}"] = 1 / (1 + np.exp(-Z @ b))
    return e


def _se(v: np.ndarray, groups: np.ndarray) -> float:
    g = pd.Series(v).groupby(groups).sum()
    return float(g.std(ddof=1) * np.sqrt(len(g)) / len(v))


def score(e: pd.DataFrame, lo: int, hi: int, target: str = "y") -> dict:
    x = e[e["season"].between(lo, hi) & e["p_S"].notna()]
    y = x[target].to_numpy(float)
    g = x["game"].to_numpy()
    br = {m: (x[f"p_{m}"].to_numpy() - y) ** 2 for m in MODELS}
    ll = {m: -(y * np.log(x[f"p_{m}"].clip(1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - x[f"p_{m}"].clip(1e-6, 1 - 1e-6))).to_numpy() for m in MODELS}
    out = {"rows": len(x), "games": int(x["game"].nunique()), "base_rate": round(float(y.mean()), 4),
           "brier_S": round(float(br["S"].mean()), 6), "logloss_S": round(float(ll["S"].mean()), 6), "versions": {}}
    for m in ("P", "B"):
        out["versions"][m] = {"brier": [round(float((br[m] - br["S"]).mean()), 6), round(_se(br[m] - br["S"], g), 6)],
                              "logloss": [round(float((ll[m] - ll["S"]).mean()), 6), round(_se(ll[m] - ll["S"], g), 6)]}
    out["top_tenth_hit_rate"] = {m: round(float(x.loc[x[f"p_{m}"] >= x[f"p_{m}"].quantile(0.9), target].mean()), 4) for m in MODELS}
    return out


def carry(d: pd.DataFrame) -> dict:
    """Season-to-season: sack rate and pressure rate per pass-rush snap, players with 200+ snaps both years."""
    s = d.groupby(["gsis", "season"])[["snaps", "press", "sacks"]].sum().reset_index()
    s = s[s["snaps"] >= 200]
    s["sr"], s["pr"] = s["sacks"] / s["snaps"], s["press"] / s["snaps"]
    nx = s.assign(season=s["season"] - 1)[["gsis", "season", "sr", "pr"]].rename(columns={"sr": "sr_next", "pr": "pr_next"})
    m = s.merge(nx, on=["gsis", "season"])
    m = m[m["season"] <= TUNING[1] - 1]
    return {"pairs": len(m), "sack_to_next_sack": round(float(m["sr"].corr(m["sr_next"])), 3),
            "pressure_to_next_pressure": round(float(m["pr"].corr(m["pr_next"])), 3),
            "pressure_to_next_sack": round(float(m["pr"].corr(m["sr_next"])), 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tuning", "holdout"], required=True)
    a = ap.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    d, q, acct = load()
    f = features(d, q)
    elig = (f["games_before"] >= MIN_GAMES) & (f["exp_snaps"] >= MIN_SNAPS)
    need = sorted(set(S_FEATS + P_FEATS))
    for a_, n in zip(acct, [int((elig & (f["season"] == r["season"])).sum()) for r in acct]):
        a_["eligible"] = n
        a_["eligible_with_qb"] = int((elig & (f["season"] == a_["season"]) & f["qb_p2s"].notna() & f["opp_sack"].notna()).sum())
    e = f[elig & f[need].notna().all(axis=1) & np.isfinite(f[need]).all(axis=1)]
    e = predict(e)
    tpath = OUT / "sack_pressure_check_tuning.json"
    if a.stage == "tuning":
        t = score(e, *TUNING)
        best = min(("P", "B"), key=lambda m: t["versions"][m]["brier"][0])
        v = t["versions"][best]
        rep = {"stage": "tuning", "seasons": TUNING, "accounting": [r for r in acct if r["season"] <= TUNING[1]],
               "tuning": t, "chosen": best, "gate": bool(v["brier"][0] < 0 and v["logloss"][0] < 0), "carry_over_to_2022": carry(d[d.season <= TUNING[1]])}
    else:
        if not tpath.exists():
            sys.exit("run --stage tuning first")
        tun = json.loads(tpath.read_text())
        if not tun["gate"]:
            sys.exit("no pressure version beat S on tuning: the holdout is not read")
        h = score(e, *HOLDOUT)
        v = h["versions"][tun["chosen"]]
        ok = v["brier"][0] + v["brier"][1] < 0 and v["logloss"][0] + v["logloss"][1] < 0
        eh = predict(f[elig & f[need].notna().all(axis=1)], target="y_half")
        rep = {"stage": "holdout", "seasons": HOLDOUT, "accounting": acct, "chosen": tun["chosen"], "holdout": h,
               "verdict": "goes on to a costed price-logging plan" if ok else "stops here",
               "reported_any_sack_credit": {"tuning": score(eh, *TUNING, target="y_half"), "holdout": score(eh, *HOLDOUT, target="y_half")},
               "reported_2026": score(e, 2026, 2026)}
        x = e[e["season"].between(*HOLDOUT)]
        ch = f"p_{tun['chosen']}"
        x = x.assign(bin=pd.qcut(x[ch], 10, labels=False, duplicates="drop"))
        rep["calibration_holdout"] = [{"said": round(float(g[ch].mean()), 3), "S_said": round(float(g["p_S"].mean()), 3), "got": round(float(g["y"].mean()), 3), "n": len(g)} for _, g in x.groupby("bin")]
    (OUT / f"sack_pressure_check_{a.stage}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
