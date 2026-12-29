"""NFL Questionable tags by team: does a team's habit carry forward? (pre-set check, Dec 28, 2026)

    python experiments/questionable_by_team_check.py --stage tuning
    python experiments/questionable_by_team_check.py --stage holdout    # only after tuning passes its gate

Plan (saved before any team's rate was computed): Project doc
claude/plan-questionable-by-team-check-2026-12-28.md. Read-only: no board, model, stake or task
changes, no Odds API credits. Not a model test; nothing can be kept from it.

DEFINITIONS (fixed)
  Listing   a QB, RB, WR, TE or FB tagged Questionable on the final report, on the roster as
            ACT or INA, regular season, 2016 on (the Probable tag ended after 2015).
  Played    an offensive snap or any stat in that game.
  p0        share who played among earlier seasons' listings with the same position and last
            practice status, shrunk toward the overall earlier rate by n / (n + 200).
  residual  mean of (played - p0) over a group's earlier listings, shrunk by n / (n + K).
  p1        p0 + shrunk residual, kept in [0.02, 0.98].
  Versions  A group = team, all earlier seasons. B group = head coach. C group = team, the last
            two seasons. K in 25, 50, 100, 200.

SEASONS   rates from 2016; tuning 2018-2021; holdout 2022-2025; 2026 reported only.

MEASURES AND RULE
  1 carry-over  team-seasons 2018-2025: correlation of the season's residual with the residual
                over all earlier seasons, weighted by listings; SE from resampling teams.
  2 Brier       p1 minus p0, clustered by team-season; lower is better.
  The version and K are chosen on tuning alone (lowest Brier, and below p0's). If none is below
  p0 the holdout is not read. The idea goes on only if the chosen version beats p0 on the
  holdout by 1 SE and the carry-over correlation is above zero by 2 SE.

Writes experiments/out/questionable_by_team_check_<stage>.json. Prints aggregates only.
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
from nflmodel import config as C  # noqa: E402

OUT = HERE / "out"
FIRST, TUNING, HOLDOUT = 2016, (2018, 2021), (2022, 2025)
KS = (25, 50, 100, 200)
SHRINK0 = 200


def listings() -> tuple[pd.DataFrame, list[dict]]:
    games = pd.read_csv(C.RAW / "games.csv", usecols=["game_id", "season", "game_type", "week", "away_team", "home_team", "away_coach", "home_coach"])
    reg = games[games["game_type"] == "REG"]
    tg = pd.concat([reg[["game_id", "season", "week"]].assign(team=reg[f"{s}_team"], coach=reg[f"{s}_coach"]) for s in ("home", "away")])
    rows, acct = [], []
    for s in range(FIRST, 2027):
        a = pd.read_csv(C.CACHE / f"player_avail_{s}.csv")
        q = a[a["report"] == "Questionable"]
        n0 = len(q)
        q = q[q["status"].isin(["ACT", "INA"])]
        n1 = len(q)
        q = q.merge(tg, on=["season", "week", "team"], how="inner")
        n2 = len(q)
        pr = pd.read_csv(C.CACHE / f"practice_{s}.csv")[["season", "week", "team", "player_id", "practice"]].drop_duplicates(["season", "week", "team", "player_id"])
        q = q.merge(pr, on=["season", "week", "team", "player_id"], how="left")
        sn = pd.read_csv(C.CACHE / f"snaps_{s}.csv", usecols=["game_id", "player_id", "offense_snaps"])
        on = set(zip(sn.loc[sn["offense_snaps"] > 0, "game_id"], sn.loc[sn["offense_snaps"] > 0, "player_id"]))
        pg = pd.read_csv(C.CACHE / f"player_games_{s}.csv", usecols=["game_id", "player_id", "pass_att", "targets", "receptions", "carries"])
        st = pg[pg[["pass_att", "targets", "receptions", "carries"]].fillna(0).sum(axis=1) > 0]
        on |= set(zip(st["game_id"], st["player_id"]))
        q["played"] = [int((g, p) in on) for g, p in zip(q["game_id"], q["player_id"])]
        rows.append(q)
        acct.append({"season": s, "questionable_rows": n0, "on_roster": n1, "regular_season_game": n2,
                     "with_practice": int(q["practice"].notna().sum()), "with_coach": int(q["coach"].notna().sum())})
    x = pd.concat(rows, ignore_index=True)
    x["cell"] = x["position"].astype(str) + "|" + x["practice"].fillna(-1).astype(int).astype(str)
    return x, acct


def add_p0(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    x["p0"] = np.nan
    for s in sorted(x["season"].unique()):
        past = x[x["season"] < s]
        if past.empty:
            continue
        base = past["played"].mean()
        c = past.groupby("cell")["played"].agg(["sum", "count"])
        rate = (c["sum"] + SHRINK0 * base) / (c["count"] + SHRINK0)
        m = x["season"] == s
        x.loc[m, "p0"] = x.loc[m, "cell"].map(rate).fillna(base)
    x["res"] = x["played"] - x["p0"]
    return x


def group_res(x: pd.DataFrame, key: str, window: int | None) -> pd.DataFrame:
    """Per (season, group): sum and count of residuals over earlier scored seasons."""
    d = x[x["p0"].notna()]
    out = []
    for s in sorted(d["season"].unique()):
        past = d[(d["season"] < s) & ((d["season"] >= s - window) if window else True)]
        g = past.groupby(key)["res"].agg(["sum", "count"]).reset_index().assign(season=s)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def _se(v, groups) -> float:
    g = pd.Series(np.asarray(v, float)).groupby(np.asarray(groups)).sum()
    return float(g.std(ddof=1) * np.sqrt(len(g)) / len(v))


def brier_table(x: pd.DataFrame, lo: int, hi: int) -> dict:
    d = x[x["season"].between(lo, hi) & x["p0"].notna()].copy()
    cl = d["team"] + d["season"].astype(str)
    b0 = (d["played"] - d["p0"]) ** 2
    out = {"listings": len(d), "played_rate": round(float(d["played"].mean()), 4), "brier_p0": round(float(b0.mean()), 5), "versions": {}}
    for name, key, window in (("A", "team", None), ("B", "coach", None), ("C", "team", 2)):
        g = group_res(x, key, window)
        m = d.merge(g, on=["season", key], how="left")
        for k in KS:
            adj = (m["sum"].fillna(0) / (m["count"].fillna(0) + k)).to_numpy()
            p1 = np.clip(m["p0"].to_numpy() + adj, 0.02, 0.98)
            diff = (m["played"].to_numpy() - p1) ** 2 - b0.to_numpy()
            out["versions"][f"{name}{k}"] = {"diff": round(float(diff.mean()), 6), "se": round(_se(diff, cl.to_numpy()), 6)}
    return out


def carry_over(x: pd.DataFrame, key: str, lo: int, hi: int, seed: int = 7) -> dict:
    d = x[x["p0"].notna()]
    now = d[d["season"].between(lo, hi)].groupby(["season", key])["res"].agg(["mean", "count"]).reset_index()
    past = group_res(x, key, None)
    past["past"] = past["sum"] / past["count"]
    m = now.merge(past[["season", key, "past", "count"]].rename(columns={"count": "n_past"}), on=["season", key], how="inner")
    m = m[m["n_past"] >= 10]

    def wcorr(t):
        w = t["count"].to_numpy(float)
        a, b = t["mean"].to_numpy(), t["past"].to_numpy()
        ma, mb = np.average(a, weights=w), np.average(b, weights=w)
        cov = np.average((a - ma) * (b - mb), weights=w)
        return float(cov / np.sqrt(np.average((a - ma) ** 2, weights=w) * np.average((b - mb) ** 2, weights=w)))

    r = wcorr(m)
    rng = np.random.default_rng(seed)
    groups = m[key].unique()
    parts = {g: t for g, t in m.groupby(key)}
    boots = [wcorr(pd.concat([parts[g] for g in rng.choice(groups, len(groups))])) for _ in range(2000)]
    return {"group_seasons": len(m), "corr": round(r, 4), "se": round(float(np.std(boots, ddof=1)), 4)}


def spread(x: pd.DataFrame, lo: int, hi: int) -> dict:
    """Team-season rates: observed spread against what chance alone gives at these sizes."""
    d = x[x["season"].between(lo, hi) & x["p0"].notna()]
    g = d.groupby(["season", "team"]).agg(n=("played", "size"), res=("res", "mean"), var=("p0", lambda p: float((p * (1 - p)).mean())))
    g = g[g["n"] >= 5]
    return {"team_seasons": len(g), "median_listings": float(g["n"].median()),
            "sd_observed": round(float(g["res"].std(ddof=1)), 4), "sd_chance_alone": round(float(np.sqrt((g["var"] / g["n"]).mean())), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tuning", "holdout"], required=True)
    a = ap.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    x, acct = listings()
    x = add_p0(x)
    tpath = OUT / "questionable_by_team_check_tuning.json"
    if a.stage == "tuning":
        t = brier_table(x, *TUNING)
        best = min(t["versions"], key=lambda k: t["versions"][k]["diff"])
        rep = {"stage": "tuning", "seasons": TUNING, "accounting": acct, "tuning": t, "chosen": best,
               "gate": bool(t["versions"][best]["diff"] < 0),
               "league_rate_by_season": {int(s): round(float(v), 4) for s, v in x[x.season <= TUNING[1]].groupby("season")["played"].mean().items()},
               "spread_tuning": spread(x, *TUNING)}
    else:
        if not tpath.exists():
            sys.exit("run --stage tuning first")
        tun = json.loads(tpath.read_text())
        if not tun["gate"]:
            sys.exit("no version beat p0 on tuning: the holdout is not read")
        h = brier_table(x, *HOLDOUT)
        ch = h["versions"][tun["chosen"]]
        co = carry_over(x, "team", TUNING[0], HOLDOUT[1])
        passed = bool(ch["diff"] + ch["se"] < 0 and co["corr"] - 2 * co["se"] > 0)
        tot = x[x["p0"].notna() & (x["season"] <= HOLDOUT[1])].groupby("team").agg(n=("played", "size"), res=("res", "mean")).sort_values("res")
        rep = {"stage": "holdout", "seasons": HOLDOUT, "chosen": tun["chosen"], "holdout": h, "chosen_holdout": ch,
               "carry_over_team": co, "carry_over_coach": carry_over(x, "coach", TUNING[0], HOLDOUT[1]),
               "verdict": "goes on to a test plan" if passed else "stops here",
               "league_rate_by_season": {int(s): round(float(v), 4) for s, v in x.groupby("season")["played"].mean().items()},
               "spread_all": spread(x, TUNING[0], HOLDOUT[1]),
               "lowest_teams": {t: [int(r.n), round(float(r.res), 3)] for t, r in tot.head(5).iterrows()},
               "highest_teams": {t: [int(r.n), round(float(r.res), 3)] for t, r in tot.tail(5).iterrows()},
               "reported_2026": brier_table(x, 2026, 2026)}
    (OUT / f"questionable_by_team_check_{a.stage}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
