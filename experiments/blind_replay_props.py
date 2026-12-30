"""Blind replay, the stopped NFL prop-unders track, 2023-25. BACKTEST. Reported on its own, no verdict.

Less strict than the game-line replay: the projections are the repo's season-by-season walk-forward
(`props_real_lines.load_pregame`: last week's quarterbacks, no injury news), not rebuilt from a cut
data set each week. `pick` writes the picks with no result; `grade` runs after the lock.

    python experiments/blind_replay_props.py pick on|off     # off: run without PFF_DATA_DIR
    python experiments/blind_replay_props.py grade
"""
import hashlib
import sys
import warnings

import blind_replay_lib as B  # noqa: F401
from blind_replay_lib import WORK, np, pd

warnings.filterwarnings("ignore")
import props_over_lean_test as T  # noqa: E402
import props_real_lines as RL  # noqa: E402
from nflmodel import config as C, data, players_ml as ML, roles  # noqa: E402

KEEP = ["season", "week", "game_id", "player_id", "name", "group", "stat", "book", "line", "under", "ours", "fair_over"]


def in_rule(x):
    return x["stat"].isin(["receptions", "rec_yds"]) | (x["stat"].isin(["rush_yds", "carries"]) & (x["group"] == "RB"))


def pick(arm):
    from cfbmodel import pff_data
    assert pff_data.available() == (arm == "on")
    games, _, _ = data.load_all(refresh=False, verbose=False)
    table = ML.add_features(RL.load_pregame(C.RAW / f"replay_pregame_{arm}.pkl"), roles.load_all(games, verbose=False))
    x = T.board_rows(table, ML.walk_forward(table, first=2023), "flag")
    truth = x[["game_id", "player_id", "stat", "book", "line", "y"]]
    truth.to_pickle(WORK / "out" / f"props_truth_{arm}.pkl")
    x = x[in_rule(x) & (x.ours < T.AGREE)].copy()
    x["d"] = T.dec(x.under)
    x = x.sort_values(["line", "d"], ascending=False, kind="stable").drop_duplicates(["game_id", "player_id", "stat"])
    x[[c for c in KEEP if c in x]].sort_values(["game_id", "player_id", "stat"]).to_csv(WORK / "picks" / f"props_{arm}.csv", index=False, float_format="%.6g")
    print("props", arm, x.groupby("season").size().to_dict())


def grade():
    from blind_replay_grade import se
    from nflmodel import odds as O, propbackfill as PB, propmarket as PM
    lock = dict(reversed(l.split()) for l in (WORK / "picks" / "LOCK.txt").read_text().splitlines())
    for arm in ("on", "off"):
        f = WORK / "picks" / f"props_{arm}.csv"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == lock[f.name]
        p = pd.read_csv(f).merge(pd.read_pickle(WORK / "out" / f"props_truth_{arm}.pkl").drop_duplicates(["game_id", "player_id", "stat", "book", "line"]),
                                 on=["game_id", "player_id", "stat", "book", "line"], how="left")
        p["win"] = p.y < p.line
        p["profit"] = np.where(p.win, T.dec(p.under) - 1, -1.0)
        c = pd.concat([PB.load(s, "close") for s in (2023, 2024, 2025)])
        c["stat"] = c.market.map(PM.MARKET_STAT); c["nn"] = c.player.map(PM.norm_name); c["side"] = c.side.str.lower()
        c = c[~c.market.str.contains("alternate")]
        w = c.pivot_table(index=["game_id", "nn", "stat", "line", "book"], columns="side", values="price", aggfunc="last").reset_index().dropna(subset=["over", "under"])
        w["cu"] = O.no_vig_power(w.over, w.under)[1]
        m = w.groupby(["game_id", "nn", "stat", "line"])["cu"].mean().reset_index()
        p["nn"] = p.name.map(PM.norm_name); p = p.merge(m, on=["game_id", "nn", "stat", "line"], how="left")
        p["clv"] = p.cu * T.dec(p.under) - 1
        p.to_csv(WORK / "out" / f"props_graded_{arm}.csv", index=False)
        for k, z in [("all", p), *p.groupby("season")]:
            q = z[z.clv.notna()]
            print(arm, k, f"n {len(z)} W {int(z.win.sum())} L {int((~z.win).sum())} ${10*z.profit.sum():.0f} ret {z.profit.mean():+.3%} se {se(z.profit, z.game_id, z.season.astype(str)+z.week.astype(str)):.3%}"
                  f" | same-line close {len(q)} clv {q.clv.mean():+.3%} se {se(q.clv, q.game_id, q.season.astype(str)+q.week.astype(str)):.3%}")


if __name__ == "__main__":
    pick(sys.argv[2]) if sys.argv[1] == "pick" else grade()
