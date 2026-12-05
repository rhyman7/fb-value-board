"""Posted-player level offset for NFL skill-player props (fix E5, Dec 4, 2026).

Waiting, switched off: provisional [whats_live: nfl-posted-offset], config.POSTED_OFFSET = False.
It goes on only if its pre-set recheck on NFL games kicked off from Dec 10, 2026 (week 14 on; unseen) passes the keep rule, and then
only with Ryan's OK.

The lead: players the books post a line for land above the board's projection, while unposted
players with the same projection land below it (Project doc
claude/nfl-prop-under-lean-diagnosis-results-2026-12-03.md, section 5). Version B2 of the pre-set
test (claude/plan-nfl-posted-player-offset-2026-12-04.md) adds half the average result-minus-
projection of such players in earlier seasons to the projection, only for a player-game with a
two-sided DraftKings or FanDuel main line for either stat of the piece. It passed tuning on
2024-25 in all four pieces (claude/nfl-posted-player-offset-results-2026-12-04.md).

OFFSETS are half the 2023-25 fit (experiments/out/nfl_posted_offset_2026_offsets.json), fixed: they
are never refitted on 2026. Only prop prices move (propmarket.price and the shadow columns); the
Players tab, Typical and the outlook keep the board's projection.
"""
from __future__ import annotations

import pandas as pd

# piece -> (position group, {stat: offset added to the projection}); half of the 2023-25 fit
OFFSETS = {
    "WR receiving": ("WR", {"rec_yds": 1.265, "receptions": 0.097}),
    "RB receiving": ("RB", {"rec_yds": 0.880, "receptions": 0.095}),
    "RB rushing": ("RB", {"rush_yds": 1.628, "carries": 0.377}),
    "TE receiving": ("TE", {"rec_yds": 2.137, "receptions": 0.183}),
}
BOOKS = ("draftkings", "fanduel")


def posted_from_cons(cons: pd.DataFrame) -> set[tuple[str, str, str]]:
    """(game_id, player_id, stat) with a two-sided main line at DraftKings or FanDuel, from
    propmarket.consensus rows (stat already mapped)."""
    if cons is None or cons.empty or "stat" not in cons:
        return set()
    two = cons["books"].map(lambda bk: isinstance(bk, dict) and any(
        b in BOOKS and q and q[0] is not None and q[1] is not None for b, q in bk.items()))
    c = cons[~cons["market"].astype(str).str.endswith("_alternate") & two]
    return set(zip(c["game_id"], c["player_id"].astype(str), c["stat"]))


def posted_from_props(rows: list[dict]) -> set[tuple[str, str, str]]:
    """The same, from Props section rows (docs/props/<season>_w<WW>.json)."""
    out = set()
    for r in rows:
        if r.get("alt"):
            continue
        bk = r.get("bk") or {}
        if any(b in BOOKS and q and q[0] is not None and q[1] is not None for b, q in bk.items()):
            out.add((r.get("g"), str(r.get("id")), r.get("s")))
    return out


def apply(players: pd.DataFrame, posted: set[tuple[str, str, str]]) -> pd.DataFrame:
    """The players frame with the offsets added for posted player-games (a player counts as posted
    for a piece when either of its stats has a posted main line). A copy; floored at 0."""
    if players is None or players.empty or not posted:
        return players
    out = players.copy()
    gid, pid = out["game_id"].to_numpy(), out["player_id"].astype(str).to_numpy()
    for grp, offs in OFFSETS.values():
        stats = list(offs)
        hit = pd.Series([(g, p, s) in posted for g, p in zip(gid, pid) for s in stats]).to_numpy().reshape(len(out), len(stats)).any(axis=1)
        m = hit & (out["group"] == grp).to_numpy()
        if not m.any():
            continue
        for st, v in offs.items():
            col = st + "_proj"
            if col in out:
                out.loc[m, col] = (out.loc[m, col].astype(float) + v).clip(lower=0)
    return out
