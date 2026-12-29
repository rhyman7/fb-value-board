"""Sample accounting for the prop joins in experiments/steadier_new_projections_test.py (Dec 29, 2026):
two-sided DraftKings/FanDuel main lines in the stored history, how many join to a player-game, and why not."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from nflmodel import config as C, propbackfill as B, propmarket as PM  # noqa: E402
import steadier_new_projections_test as T  # noqa: E402
import steadier_measures as M  # noqa: E402
import props_real_lines as RL  # noqa: E402

MARKETS = {"player_rush_yds": "rush_yds", "player_receptions": "receptions", "player_reception_yds": "rec_yds", "player_pass_yds": "pass_yds"}
out = {}
for kind, when in (("close", "gameday"), ("flag", "bettime")):
    base = T.projections("base", "now", when)
    for season in (2023, 2024, 2025):
        snaps = B.load(season, kind)
        s = snaps[snaps["market"].isin(MARKETS)].copy()
        s["nname"] = s["player"].map(PM.norm_name)
        s["side"] = s["side"].str.lower()
        w = s.pivot_table(index=["game_id", "nname", "market", "line", "book"], columns="side", values="price", aggfunc="last").reset_index()
        two = w.dropna(subset=["over", "under"])
        info = pd.read_csv(C.CACHE / f"player_info_{season}.csv", dtype={"player_id": str})
        rows = base[(base["season"] == season)].merge(info[["player_id", "name"]], on="player_id", how="left")
        rows["nname"] = rows["name"].map(PM.norm_name)
        games = set(rows["game_id"])
        names = set(zip(rows["game_id"], rows["nname"]))
        played = set(zip(rows.loc[rows["played"].astype(bool), "game_id"], rows.loc[rows["played"].astype(bool), "nname"]))
        k = list(zip(two["game_id"], two["nname"]))
        in_game = np.array([g in games for g in two["game_id"]])
        in_name = np.array([x in names for x in k])
        in_played = np.array([x in played for x in k])
        m = M._models(base, base, season)[0]
        x = RL.priced(base, m, snaps, season)
        x = x[x["stat"].isin(MARKETS.values()) & x["market"].isin(MARKETS)]
        out[f"{kind} {season}"] = {"lines in the history (one side or two)": int(len(w)), "two-sided lines": int(len(two)),
                                   "game not in the model's schedule (playoffs)": int((~in_game).sum()),
                                   "name not matched to a player in that game": int((in_game & ~in_name).sum()),
                                   "matched but he did not play": int((in_name & ~in_played).sum()),
                                   "joined and priced": int(len(x)), "share of two-sided lines scored": round(len(x) / max(len(two), 1), 4),
                                   "share, games the model covers": round(len(x) / max(int(in_game.sum()), 1), 4)}
        print(kind, season, out[f"{kind} {season}"], flush=True)
(T.OUT / "prop_joins.json").write_text(json.dumps(out, indent=1))
