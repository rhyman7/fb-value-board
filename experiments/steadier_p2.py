"""Part 2 of the steadier New projections test (Dec 29, 2026): nflmodel/players.py with every all-season
average taken from earlier seasons only.

    from steadier_p2 import module;  PL2 = module()

Builds a patched copy of nflmodel/players.py in memory (nothing in nflmodel/ is changed). For a row in season
S each average below is taken over seasons before S; the first season in the table uses its own. Each
replacement must match the source exactly once, so a change to players.py stops this script instead of
silently testing something else.
  1. league team pass attempts and carries (the fill for a team with no history)
  2. position share averages (an unknown player's starting share)
  3. the starting quarterback's carry-share prior
  4. position efficiency totals, capped totals and the quarterback rates players are shrunk toward
  5. league receiving averages by position (defense against position)
  6. league rushing and passing averages (the defense adjustments)
  7. not an average: "last game's starting quarterback" picked the passer with the most attempts by an
     unstable sort, so an exact tie (2017 week 4, Tennessee) fell either way depending on how many rows the
     table held. Ties now go to the higher player id, the same way every build. Found by the identity check.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class P2:
    @staticmethod
    def seasons(frame) -> list:
        return sorted(int(s) for s in pd.unique(frame["season"].dropna()))

    @staticmethod
    def _before(frame, s, first):
        return frame[frame["season"] == first] if s == first else frame[frame["season"] < s]

    @staticmethod
    def by_season(frame, fn, seasons=None) -> pd.Series:
        """season -> fn(rows of earlier seasons)."""
        seasons = seasons or P2.seasons(frame)
        first = seasons[0]
        return pd.Series({s: fn(P2._before(frame, s, first)) for s in seasons})

    @staticmethod
    def by_season_group(frame, fn, seasons=None) -> pd.DataFrame:
        """(season, group) -> fn(rows of earlier seasons), fn returning a frame indexed by group."""
        seasons = seasons or P2.seasons(frame)
        first = seasons[0]
        return pd.concat({s: fn(P2._before(frame, s, first)) for s in seasons}, names=["season", "group"])

    @staticmethod
    def look(rows, table) -> pd.Series:
        """table (indexed by season, group) read for each row's own season and group."""
        at = pd.MultiIndex.from_arrays([rows["season"].to_numpy(), rows["group"].to_numpy()])
        return pd.Series(table.reindex(at).to_numpy(), index=rows.index)

    class G:
        """Stands in for pl["group"]: .map(table) reads the row's own season and group."""
        def __init__(self, rows):
            self.rows = rows

        def map(self, table):
            return P2.look(self.rows, table)

    @staticmethod
    def rowwise(rows, table) -> pd.DataFrame:
        """table (indexed by season) read for each row's season, aligned to rows."""
        return pd.DataFrame(table.reindex(rows["season"].to_numpy()).to_numpy(), index=rows.index, columns=table.columns)


REPL = [
    # 1
    ('    lg_att, lg_car = tg["team_att"].mean(), tg["team_car"].mean()\n'
     '    for c, lg in (("team_att_avg", lg_att), ("opp_att_allowed", lg_att), ("team_car_avg", lg_car), ("opp_car_allowed", lg_car)):\n'
     '        tg[c] = tg[c].fillna(lg)\n',
     '    lg_att = _P2.by_season(tg, lambda x: x["team_att"].mean())\n'
     '    lg_car = _P2.by_season(tg, lambda x: x["team_car"].mean())\n'
     '    for c, lg in (("team_att_avg", lg_att), ("opp_att_allowed", lg_att), ("team_car_avg", lg_car), ("opp_car_allowed", lg_car)):\n'
     '        tg[c] = tg[c].fillna(tg["season"].map(lg))\n'),
    # 2
    ('    pos_share = act[use].groupby("group")[["tgt_share", "car_share", "att_share"]].mean()\n',
     '    pos_share = _P2.by_season_group(act[use], lambda x: x.groupby("group")[["tgt_share", "car_share", "att_share"]].mean(), _P2.seasons(act))\n'),
    ('        prior = pl["group"].map(pos_share[c]).fillna(0.0) * 0.5',
     '        prior = _P2.look(pl, pos_share[c]).fillna(0.0) * 0.5'),
    # 3
    ('    pl["qb_car_share_prior"] = float(qb_st["car_share"].mean()) if len(qb_st) else 0.1\n',
     '    pl["qb_car_share_prior"] = pl["season"].map(_P2.by_season(qb_st, lambda x: float(x["car_share"].mean()) if len(x) else 0.1, _P2.seasons(act))).astype(float)\n'),
    # 4
    ('    tot = act[use].groupby("group")[["targets", "receptions", "rec_yds", "carries", "rush_yds", "pass_att", "completions", "pass_yds", "pass_td", "ints"]].sum()\n',
     '    tot = _P2.by_season_group(act[use], lambda x: x.groupby("group")[["targets", "receptions", "rec_yds", "carries", "rush_yds", "pass_att", "completions", "pass_yds", "pass_td", "ints"]].sum(), _P2.seasons(act))\n'),
    ('    g = pl["group"]\n', '    g = _P2.G(pl)\n'),
    ('        ct = act[use].groupby("group")[[rc, tc]].sum()\n',
     '        ct = _P2.by_season_group(act[use], lambda x: x.groupby("group")[[rc, tc]].sum(), _P2.seasons(act))\n'),
    ('    qb = lambda a: tot.loc["QB", a] if "QB" in tot.index else np.nan\n',
     '    qb = lambda a: pd.Series(tot[a].reindex(pd.MultiIndex.from_arrays([pl["season"].to_numpy(), np.repeat("QB", len(pl))])).to_numpy(), index=pl.index)\n'),
    # 5
    ('    lg = rec.groupby("group")[["targets", "receptions", "rec_yds"]].sum()\n'
     '    lg_ypt, lg_cr = d["group"].map(lg["rec_yds"] / lg["targets"]), d["group"].map(lg["receptions"] / lg["targets"])\n',
     '    _gs = dgames[["game_id", "season"]].drop_duplicates("game_id")\n'
     '    lg = _P2.by_season_group(rec.merge(_gs, on="game_id", how="left"), lambda x: x.groupby("group")[["targets", "receptions", "rec_yds"]].sum(), _P2.seasons(dgames))\n'
     '    lg_ypt, lg_cr = _P2.look(d, lg["rec_yds"] / lg["targets"]), _P2.look(d, lg["receptions"] / lg["targets"])\n'),
    # 7
    ('    top = pg[pg["pass_att"] > 0].sort_values("pass_att").groupby(["game_id", "posteam"]).tail(1)[["game_id", "posteam", "player_id"]]\n',
     '    top = pg[pg["pass_att"] > 0].sort_values(["pass_att", "player_id"]).groupby(["game_id", "posteam"]).tail(1)[["game_id", "posteam", "player_id"]]\n'),
    # 6
    ('    lgr = ru[["carries", "rush_yds", "pass_att", "completions", "pass_yds"]].sum()\n',
     '    lgr = _P2.rowwise(dr, pd.DataFrame(_P2.by_season(ru.merge(_gs, on="game_id", how="left"), lambda x: x[["carries", "rush_yds", "pass_att", "completions", "pass_yds"]].sum(), _P2.seasons(dgames)).to_dict()).T)\n'),
]


def module():
    """nflmodel.players with the replacements above, as a separate module object."""
    src = (ROOT / "nflmodel" / "players.py").read_text()
    for old, new in REPL:
        assert src.count(old) == 1, f"expected exactly one match for: {old[:70]!r} (found {src.count(old)})"
        src = src.replace(old, new)
    spec = importlib.util.spec_from_loader("nflmodel.players_p2", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "nflmodel"
    mod.__file__ = str(ROOT / "nflmodel" / "players.py")
    mod._P2 = P2
    sys.modules["nflmodel.players_p2"] = mod
    exec(compile(src, "players_p2.py", "exec"), mod.__dict__)
    return mod


if __name__ == "__main__":
    m = module()
    print("patched copy built:", len(REPL), "replacements")
