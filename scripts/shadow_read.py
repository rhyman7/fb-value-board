"""Read the shadow columns (fix D1) for a recheck: live vs one column, one number per game/player/prop.

    python scripts/shadow_read.py --log ../shadow-log --league nfl --col nfl-friday-weight \
        --kind game --qty proj_margin --after 2026-12-04 --snap last --out friday.csv
    python scripts/shadow_read.py --log ../shadow-log --league nfl --list     # columns and runs on file

    from shadow_read import load; df = load(log, "nfl", "role-change-spread@2025-on", kind="prop")

--log is a checkout of the shadow-log branch (`git worktree add ../shadow-log shadow-log`).
Each output row: kind, key, qty, game, kickoff (UTC), built (the build used), live, shadow, drift.
`live` is the baseline built on the same runner as the column (runners can differ in the last
rounded digit), so live vs shadow is the row's effect alone.
`shadow` is the board's number under that column: the logged value where it differed from live,
otherwise live's own (the log stores only differences); empty where the column has no number (a
player the flip took off the board, say).
`drift` is True where that shard's control column (noop@<k>, from Dec 7, 2026) changed the same
number in the same build: an input moved between builds, so live vs shadow there is not the row's
effect. A recheck leaves drift rows out (--drop-drift) and reports how many there were. Builds
before the control existed have drift False (unknown): restrict those to rows the switch can touch.

Snapshots (--snap), per game, using only builds before its kickoff:
  last        the last build before kickoff (game-day). The command prints how old those builds were at
              kickoff: report it beside the verdict (second review F6, Dec 23, 2026; before that most were
              12 hours old or more, so they missed the inactives)
  friday      the last build on or before the Friday before kickoff, US Eastern (bet-time, NFL);
              for a Thursday or Friday game, the last build at least 24 hours before kickoff
  hours:N     the last build at least N hours before kickoff
  all         every build (for a look at how a number moved)
--kind corr returns the Parlays same-game links at every build (they belong to no one game).
College bowl games are left out (Dec 20, 2026: bowls never count toward a test); Playoff games stay.
Results are not joined here: the keys are the boards' own (game id; game|player id; game|player|
stat|line|main/alt; game|market|label), so a recheck joins them to its graded results itself.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import io
import sys
from pathlib import Path

import pandas as pd

ET = dt.timezone(dt.timedelta(hours=-5))


def read_league(log: Path, league: str) -> pd.DataFrame:
    files = sorted((log / league).glob("*.csv.gz"))
    if not files:
        return pd.DataFrame(columns=["built", "col", "kind", "key", "qty", "value"])
    frames = [pd.read_csv(io.BytesIO(gzip.decompress(f.read_bytes())), dtype={"key": str, "value": float},
                          keep_default_na=True) for f in files]
    d = pd.concat(frames, ignore_index=True)
    d["built"] = pd.to_datetime(d["built"], utc=True)
    return d


def _game(kind: str, key: str) -> str:
    return key if kind == "game" else key.split("|", 1)[0]


def load(log: Path, league: str, col: str, kind: str | None = None, qty: str | None = None,
         after: str | None = None, snap: str = "last") -> pd.DataFrame:
    d = read_league(Path(log), league)
    live = d[d["col"] == "live"]
    ko = live[(live["kind"] == "game") & (live["qty"] == "kickoff")].drop_duplicates("key", keep="last")
    ko = pd.to_datetime(ko.set_index("key")["value"], unit="s", utc=True)
    if kind:
        live = live[live["kind"] == kind]
    if qty:
        live = live[live["qty"] == qty]
    # each column is stored against the baseline of the shard that ran it (live@<k>, where it differs
    # from shard 1's `live`); runs before Dec 4, 2026, 7 PM UTC were re-based on shard 1 instead
    shard = d[(d["col"] == "shard") & (d["key"] == col)].set_index("built")["value"].to_dict()
    sh = d[d["col"] == col][["built", "kind", "key", "qty", "value"]].rename(columns={"value": "logged"})
    sh["has"] = True
    out = live.rename(columns={"value": "live"}).merge(sh, on=["built", "kind", "key", "qty"], how="left")
    ran = set(d.loc[d["col"] == col, "built"]) | set(_runs_with(log, league, col))
    out = out[out["built"].isin(ran)] if ran else out.iloc[0:0]
    base = out["live"].copy()
    for b, k in shard.items():
        if int(k) <= 1:
            continue
        own = d[(d["col"] == f"live@{int(k)}") & (d["built"] == b)][["built", "kind", "key", "qty", "value"]]
        if len(own):
            m = out[["built", "kind", "key", "qty"]].merge(own, on=["built", "kind", "key", "qty"], how="left",
                                                          indicator=True)
            hit = (m["_merge"] == "both").to_numpy()
            base = base.where(~hit, m["value"].to_numpy())
    out["live"] = base
    out["shadow"] = out["logged"].where(out["has"].fillna(False).astype(bool), out["live"])
    # drift: numbers the same shard's control (noop@<k>) changed in the same build
    noop = d[d["col"].str.startswith("noop@")][["built", "col", "kind", "key", "qty"]]
    if len(noop):
        want = out["built"].map(lambda b: f"noop@{int(shard.get(b, 1))}")
        flag = noop.assign(drift=True).rename(columns={"col": "ctl"})
        m = out[["built", "kind", "key", "qty"]].assign(ctl=want.to_numpy()).merge(
            flag, on=["built", "ctl", "kind", "key", "qty"], how="left")
        out["drift"] = m["drift"].fillna(False).astype(bool).to_numpy()
    else:
        out["drift"] = False
    out["game"] = [_game(k, x) for k, x in zip(out["kind"], out["key"])]
    out["kickoff"] = out["game"].map(ko)
    if kind == "corr":                                     # the same-game links: every build, no kickoff
        return out[["kind", "key", "qty", "game", "kickoff", "built", "live", "shadow", "drift"]].reset_index(drop=True)
    out = out[out["kickoff"].notna() & (out["built"] < out["kickoff"])]
    if league == "cfb":    # college bowls are never scored (Ryan, Dec 20, 2026; nflmodel/bowls.py)
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from nflmodel import bowls
        out = out[~out["game"].map(bowls.is_bowl_key)]
    if after:
        out = out[out["kickoff"] > pd.Timestamp(after, tz="UTC")]
    out = _snapshot(out, snap)
    return out[["kind", "key", "qty", "game", "kickoff", "built", "live", "shadow", "drift"]].reset_index(drop=True)


def _runs_with(log: Path, league: str, col: str) -> list:
    """Builds where the column ran, even if it changed nothing (from the shard files' runs.csv)."""
    f = Path(log) / "runs_columns.csv"
    if not f.exists():
        return []
    r = pd.read_csv(f)
    r = r[(r["board"] == league) & (r["col"] == col) & (r["result"] == "OK")]
    return list(pd.to_datetime(r["built"], utc=True))


def _snapshot(d: pd.DataFrame, snap: str) -> pd.DataFrame:
    if snap == "all" or d.empty:
        return d
    if snap == "last":
        cut = d["kickoff"]
    elif snap.startswith("hours:"):
        cut = d["kickoff"] - pd.Timedelta(hours=float(snap.split(":", 1)[1]))
    elif snap == "friday":
        k = d["kickoff"].dt.tz_convert(ET)
        fri_end = k.dt.normalize() - pd.to_timedelta((k.dt.weekday - 4) % 7, unit="D") + pd.Timedelta(days=1)
        cut = fri_end.dt.tz_convert("UTC").where(~k.dt.weekday.isin([3, 4]), d["kickoff"] - pd.Timedelta(hours=24))
    else:
        raise ValueError(f"unknown --snap {snap}")
    d = d[d["built"] <= cut]
    return d.sort_values("built").groupby(["kind", "key", "qty"], as_index=False).tail(1)


def age_line(df: pd.DataFrame) -> str:
    """How old the builds used were at kickoff, one figure per game."""
    if df.empty or df["kickoff"].isna().all():
        return "build age at kickoff: no games"
    g = df.groupby("game").agg(kickoff=("kickoff", "first"), built=("built", "max"))
    h = (g["kickoff"] - g["built"]).dt.total_seconds() / 3600
    return (f"build age at kickoff: median {h.median():.1f} h over {len(h)} games; "
            f"{int((h < 1.5).sum())} under 1.5 h, {int((h < 6).sum())} under 6 h, {int((h >= 12).sum())} 12 h or more")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--league", required=True)
    ap.add_argument("--col")
    ap.add_argument("--kind")
    ap.add_argument("--qty")
    ap.add_argument("--after")
    ap.add_argument("--snap", default="last")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--drop-drift", action="store_true", help="leave out numbers the shard's control changed")
    a = ap.parse_args()
    if a.list:
        d = read_league(a.log, a.league)
        print(d.groupby("col")["built"].agg(["nunique", "min", "max"]).rename(columns={"nunique": "builds"}).to_string())
        return 0
    df = load(a.log, a.league, a.col, a.kind, a.qty, a.after, a.snap)
    nd = int(df["drift"].sum()) if len(df) else 0
    print(f"drift: {nd} of {len(df)} rows changed by the shard's control column"
          + (" (left out)" if a.drop_drift and nd else ""))
    if a.drop_drift:
        df = df[~df["drift"]]
    if a.snap != "all" and a.kind != "corr":
        print(age_line(df))
    if a.out:
        df.to_csv(a.out, index=False)
        print(f"{len(df)} rows -> {a.out}")
    else:
        print(df.to_string(index=False, max_rows=40))
        if len(df):
            dd = (df["shadow"] - df["live"]).dropna()
            print(f"\n{len(df)} rows; {int((dd != 0).sum())} differ; mean shadow - live {dd.mean():+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
