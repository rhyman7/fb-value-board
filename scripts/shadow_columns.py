"""Shadow columns: each provisional change's board number with it switched (fix D1, Dec 4, 2026).

    python scripts/shadow_columns.py run --board nfl --shard 1/4 --out /tmp/sc   # one slice of one board
    python scripts/shadow_columns.py merge --parts /tmp/sc --log ../shadow-log   # into the weekly files
    python scripts/shadow_columns.py extract nfl OUT.json                          # (internal) read the built board

Why (Dec 3, 2026 model review; decisions 0.2 and 0.3): every row in data/whats_live.json is live but
provisional, or waiting with its switch off. Its January recheck needs the board's number with and
without it on games nobody had seen when it was decided. This logs, at each run, next to the live
number:
  <row id>   the board rebuilt with that row's `flip` applied: OFF for a live row, ON for a row with
             "status": "waiting" (the college stacked margin today)
  all_off    every live row the January recheck judges, flipped at once (waiting rows stay off). Since
             fix G2 (Dec 15, 2026) it leaves out the `fitted` values and data fixes (`kept: "fix"`), as
             `recheck.bar` does; runs before then also flipped those, so read it only from the G2 merge on.
  combo      the rows named in `recheck.combo.rows`, flipped at once (fix G2): the set the January run
             expects to switch off, scored as one combination beside the single verdicts. Only when named.
  noop@<k>   control, last in shard k: the baseline built again with nothing switched. Any number it
             changes is drift (an input that moved between builds in the run), not a row's effect;
             shadow_read.py flags those numbers in that shard's columns (Dec 7, 2026). The NFL
             weather forecast, the drift found Dec 5, is now fetched once per run (SHADOW_NET).
  <row id>@<variant>  a row's `shadow.variants`: extra versions, for a piece fitted through 2026,
             the same piece fitted through 2025 on and off, so the recheck can score a version that
             never saw 2026 (only role-change-spread today; nothing else provisional saw 2026)
Rows with `flip.skip` get no column; rows that need the private PFF data are skipped without it.

What is logged (only for games not yet kicked off, so a game's last row is its pre-kickoff number):
  game    raw model margin and total, the blend weight, the board's margin and total, win chances,
          the market line (live only), kickoff
  player  every projected stat and the anytime-TD chance
  prop    the model's chance over (p_over) and its mean (mu) at every line in this week's Props
          section, priced from the rebuilt board's projections and prop parameters. This is the
          model's chance at today's projection, not the frozen chance logged when the line appeared.
  leg     the Parlays page's model chance (pm) and blended chance (w) for each leg
  corr    the Parlays page's same-game links (`corr`: prop pairs, side/total, TD), every run

Builds are offline, from the same inputs (whats_live_reach.apply_flip and BOARDS): no Odds API
call, no credits. Nothing here writes docs/ or touches the board: the "Shadow columns" Action runs
it apart from the board builds and commits only to the shadow-log branch. CONVENTIONS.md,
"Shadow columns".

Storage (shadow-log branch): <league>/<season>_w<WW>.csv.gz, one file per league per board week,
long format `built, col, kind, key, qty, value`. The live column is stored in full; every other
column only where it differs from the baseline of the shard that ran it (after rounding to 4
decimals; a value the baseline has and the column lacks is stored as empty), with that shard's
baseline as `live@<k>` where it differs from shard 1's and a `shard` row naming the shard. runs.csv: one line per run and board (columns, notes, how well
the shadow's live build matches the published board). Read it with scripts/shadow_read.py.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import whats_live_reach as R  # noqa: E402  (apply_flip, restore, BOARDS, rows, ROOT)

ROOT = R.ROOT
PY = sys.executable
LEAGUE_DOCS = {"nfl": ("data.json", "props", "parlays/nfl.json"),
               "cfb": ("cfb/data.json", "cfb/props", "parlays/cfb.json")}
# The college build replays its live inputs (scripts/shadow_cfb_build.py) instead of the reach
# check's --offline build, so it matches the published board and every column sees the same lines.
BUILD = dict(R.BOARDS)
BUILD["cfb"] = [[PY, "scripts/shadow_cfb_build.py"], R.BOARDS["cfb"][1]]
NET = Path(os.environ.get("SHADOW_NET") or ROOT / "shadow-net")
FIELDS = ["built", "col", "kind", "key", "qty", "value"]
ROUND = 4


# ---------------------------------------------------------------- reading a built board

def _r(x):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, ROUND) if math.isfinite(x) else None


def _ko(s) -> float | None:
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def extract(league: str, now: float | None = None) -> dict[str, float]:
    """Every logged number of the board as built now under docs/: {"kind|key|qty": value}.
    Imports the model code, so run it in a fresh process after a flip (the flip edits the code)."""
    import numpy as np
    import pandas as pd
    from nflmodel import parlays, propmarket as PM, props as P

    now = time.time() if now is None else now
    data_f, props_dir, parlay_f = LEAGUE_DOCS[league]
    docs = ROOT / "docs"
    payload = json.loads((docs / data_f).read_text())
    out: dict[str, float] = {}

    def put(kind, key, qty, v):
        v = _r(v)
        if v is not None:
            out[f"{kind}|{key}|{qty}"] = v

    upcoming = {}
    for g in payload.get("slate", {}).get("games", []):
        ko = _ko(g.get("kickoff"))
        if ko is None or ko <= now:
            continue
        upcoming[g["id"]] = ko
        gid = g["id"]
        put("game", gid, "kickoff", ko)
        for part in ("model", "proj"):
            for q in ("margin", "total"):
                put("game", gid, f"{part}_{q}", (g.get(part) or {}).get(q))
        put("game", gid, "weight", g.get("weight"))
        for q in ("adj", "raw", "market"):
            put("game", gid, f"win_{q}", (g.get("win") or {}).get(q))
        for q in ("spread", "total"):
            put("game", gid, f"mkt_{q}", (g.get("market") or {}).get(q))

    plist = (payload.get("players") or {}).get("players", [])
    for p in plist:
        if p.get("game") not in upcoming:
            continue
        key = f"{p['game']}|{p['id']}"
        for st, v in (p.get("proj") or {}).items():
            put("player", key, st, v)
        put("player", key, "td_any", p.get("td_any"))
        # the NFL Questionable shade (qshade.py; whats_live row nfl-questionable-shade): the chance he
        # plays and the shaded line, on RB/WR/TE listed Questionable (fix H14, Dec 14, 2026)
        put("player", key, "play_chance", p.get("play_chance"))
        for st, v in (p.get("proj_ev") or {}).items():
            put("player", key, f"ev_{st}", v)

    # props: the model's chance at each line in this week's Props section, at today's projections
    path = parlays.prop_params_path(league)
    model = P.PropModel.load(path)
    lines = []
    weeks = payload.get("slate", {}).get("weeks", [])
    season = payload.get("meta", {}).get("season")
    for w in weeks:
        f = docs / props_dir / "pricing" / f"{season}_w{int(w):02d}.json"   # the pricing view (Dec 9, 2026)
        if not f.is_file():
            f = docs / props_dir / f"{season}_w{int(w):02d}.json"
        if f.is_file():
            lines += [r for r in json.loads(f.read_text()).get("props", []) if r.get("g") in upcoming]
    if model is not None and lines:
        priced = payload
        if league == "cfb":       # as the college Props page and Parlays price: reception share stands in for
            from nflmodel.cfbpropboard import with_target_share      # target share (Outstanding tracker L18)
            priced = with_target_share(payload)
        players = PM.board_players(priced)
        from nflmodel import config as NC
        if league == "nfl" and NC.POSTED_OFFSET:   # waiting row nfl-posted-offset: as propmarket.price does live
            from nflmodel import postedoffset
            players = postedoffset.apply(players, postedoffset.posted_from_props(lines))
        if len(players):
            pl = players.drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"])
            df = pd.DataFrame(lines)[["g", "id", "s", "L", "alt"]].drop_duplicates()
            df = df[df["s"].isin(list(P.SPECS))]
            df = df[pd.MultiIndex.from_frame(df[["g", "id"]]).isin(pl.index)]
            for stat, gs in df.groupby("s"):
                d = pl.loc[list(zip(gs["g"], gs["id"]))].reset_index()
                for grp in d["group"].unique():
                    if (stat, grp) not in model.counts and (stat, grp) not in model.yards:
                        continue
                    m = (d["group"] == grp).to_numpy()
                    gg, dd = gs[m], d[m].reset_index(drop=True)
                    over, _push, _under = model.probs(dd, stat, grp, gg["L"].to_numpy(float))
                    mu = P.line_mean(dd, stat, grp, model)
                    for i, r in enumerate(gg.itertuples(index=False)):
                        key = f"{r.g}|{r.id}|{stat}|{r.L:g}|{'alt' if r.alt else 'main'}"
                        put("prop", key, "p_over", over[i])
                        put("prop", key, "mu", mu[i])

    pf = docs / parlay_f
    if pf.is_file():
        par = json.loads(pf.read_text())
        for sec, tab in (par.get("corr") or {}).items():   # the same-game links (not tied to one game)
            for k, v in (tab or {}).items() if isinstance(tab, dict) else []:
                put("corr", f"{sec}:{k}", "rho", v)
        for lg in par.get("legs", []):
            if lg.get("g") not in upcoming:
                continue
            key = f"{lg['g']}|{lg.get('m')}|{lg.get('lab')}"
            put("leg", key, "pm", lg.get("pm"))
            put("leg", key, "w", lg.get("w"))
    return out


def board_week(league: str) -> tuple[int, int]:
    data_f = LEAGUE_DOCS[league][0]
    meta = json.loads((ROOT / "docs" / data_f).read_text()).get("meta", {})
    return int(meta.get("season", 0)), int(meta.get("week", 0))


# ---------------------------------------------------------------- columns

def _off(e: dict, board: str) -> dict:
    """How a row is switched for its own column and for all_off: `shadow.off` where the row has one
    (for a row whose flip doesn't give the true off; none since fix D4 moved role-change-spread to
    waiting, Dec 4, 2026), else its reach-check `flip`."""
    so = (e.get("shadow") or {}).get("off")
    if not so:
        return {"flips": [e["flip"]], "copy": {}}
    return {"flips": [so], "copy": so.get("copy", {}) if board in so.get("copy_boards", [board]) else {}}


def judged(e: dict) -> bool:
    """A live row the January recheck judges (fix G2, Dec 15, 2026): not a `fitted` value and not a data
    fix (`kept: "fix"`, the OL name match, decision 0.2). Same exclusions as whats_live.json `recheck.bar`."""
    return e.get("_sec") == "applied" and e.get("status") != "waiting" and e.get("kept") != "fix"


def combo_rows(data: dict) -> list[str]:
    """The row ids named in whats_live.json `recheck.combo.rows` (fix G2): logged together as one column."""
    return list(((data.get("recheck") or {}).get("combo") or {}).get("rows") or [])


def columns(data: dict, board: str, pff: bool) -> tuple[list[dict], list[str]]:
    """The columns this board gets: [{col, flips, copy, dir}], plus notes on rows left out."""
    cols, notes, alloff = [], [], {"flips": [], "copy": {}}
    named, combo, combo_has = set(combo_rows(data)), {"flips": [], "copy": {}}, False
    for e in R.rows(data):
        fl = e.get("flip") or {}
        if "skip" in fl:
            notes.append(f"{e['id']}: no column ({fl['skip']})")
            continue
        if board not in fl.get("boards", []):
            continue
        if "pff" in fl.get("needs", []) and not pff:
            notes.append(f"{e['id']}: skipped, needs the private PFF data")
            continue
        waiting = e.get("status") == "waiting"
        how = {"flips": [fl], "copy": {}} if waiting else _off(e, board)
        cols.append({"col": e["id"], **how, "dir": "on" if waiting else "off"})
        if not waiting and judged(e):                   # all_off: only the rows January judges (fix G2)
            ao = (e.get("shadow") or {}).get("all_off")    # where its flip can't stack with another row's
            alloff["flips"] += [ao] if ao else how["flips"]
            alloff["copy"].update(how["copy"])
            if e["id"] in named:                           # combo: the named set, stacked the same way
                combo["flips"] += [ao] if ao else how["flips"]
                combo["copy"].update(how["copy"])
                combo_has = True
        for v in (e.get("shadow") or {}).get("variants", []):
            if board not in v.get("boards", fl.get("boards", [])):
                continue
            cols.append({"col": f"{e['id']}@{v['name']}", "flips": [fl] if v.get("flip") else [],
                         "copy": v.get("copy", {}), "dir": v["name"]})
    cols.append({"col": "all_off", **alloff, "dir": "off"})
    if combo_has:
        cols.append({"col": "combo", **combo, "dir": "off"})
    return cols, notes


def _build(board: str, fresh: list[str], mode: str = "replay") -> str:
    for p in fresh:
        (ROOT / p).unlink(missing_ok=True)
    env = {**os.environ, "SHADOW_NET": str(NET), "SHADOW_NET_MODE": mode}
    env.pop("ODDS_API_KEY", None)
    for cmd in BUILD[board]:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
        if r.returncode:
            return f"{' '.join(cmd[-1:])} failed:\n{(r.stdout + r.stderr)[-1500:]}"
    return ""


def _extract_sub(board: str, now: float) -> tuple[dict, str]:
    tmp = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / f"shadow-extract-{os.getpid()}.json"
    r = subprocess.run([PY, str(Path(__file__).resolve()), "extract", board, str(tmp), "--now", str(now)],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        return {}, (r.stdout + r.stderr)[-1500:]
    d = json.loads(tmp.read_text())
    tmp.unlink(missing_ok=True)
    return d, ""


def _apply(col: dict, log_dir: Path | None) -> list[str]:
    bad = []
    for dest, src in col["copy"].items():          # copies first: their stamp is checked on the board's file
        s = (log_dir / src) if log_dir else None
        if s is None or not s.is_file():
            bad.append(f"{src} not on the shadow-log branch (run the Shadow columns Action with params on)")
            continue
        based = json.loads(s.read_text()).get("meta", {}).get("shadow", {}).get("based_on")
        if based and based != hashlib.sha1((ROOT / dest).read_bytes()).hexdigest():
            bad.append(f"{src} was made from an older {dest}; rerun the Shadow columns Action with params on")
            continue
        shutil.copy(s, ROOT / dest)
    if bad:
        return bad
    for fl in col["flips"]:                         # then the flips (one may edit a copied file too)
        bad += R.apply_flip({k: v for k, v in fl.items() if k in ("edits", "delete")})
    return bad


def run(board: str, shard: str | None, out: Path, log_dir: Path | None, only: str | None = None) -> int:
    data = json.loads(R.LIST.read_text())
    pff = (ROOT / ".pff-data").is_dir()
    cols, notes = columns(data, board, pff)
    if only:                                            # a test run: just these columns
        cols = [c for c in cols if c["col"] in set(only.split(","))]
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        k = -(-len(cols) // n)
        mine = cols[(i - 1) * k:i * k]
    else:
        i, n, mine = 1, 1, cols
    if not only:
        # Control (Dec 7, 2026): the baseline built again with nothing switched, last in the shard.
        # It should differ from the baseline nowhere; whatever it changes is drift (an input that
        # moved between builds), which shadow_read.py flags in the shard's other columns.
        mine = mine + [{"col": f"noop@{i}", "flips": [], "copy": {}, "dir": "control"}]
    fresh = sorted({p for e in R.rows(data) for p in (e.get("flip") or {}).get("fresh", [])
                    if board in (e.get("flip") or {}).get("boards", [])})
    if R._git("status", "--porcelain").strip():
        print("The git tree has changes. Commit or stash them first: the builds restore docs/ and data/ with git.")
        return 2
    built = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    now = built.timestamp()
    t0 = time.time()
    (NET / "nfl_weather.json").unlink(missing_ok=True)   # the baseline fetches this run's forecast; columns reuse it

    published, err = _extract_sub(board, now)          # the board as committed (published)
    if err:
        print("could not read the published board:", err)
    season, week = board_week(board)
    rec = board == "cfb" and not (NET / "cfb_live.pkl").exists()   # the Action's prep job records; locally the baseline does
    err = _build(board, fresh, "record" if rec else "replay")
    if err:
        R.restore()
        print("BASELINE build failed:", err)
        return 1
    live, err = _extract_sub(board, now)
    R.restore()
    if err:
        print("BASELINE extract failed:", err)
        return 1
    same = sum(1 for k, v in live.items() if published.get(k) == v)
    print(f"  live: {len(live)} numbers, {same / max(len(live), 1):.1%} equal to the published board "
          f"({time.time() - t0:.0f} s)", flush=True)

    rows_out = [("live", k, v) for k, v in live.items()]    # every shard: merge re-bases on shard 1's
    status = []
    for col in mine:
        t = time.time()
        bad = _apply(col, log_dir)
        if bad:
            R.restore()
            status.append((col["col"], "FAILED", "; ".join(bad)))
            print(f"  {col['col']}: FAILED ({bad[0]})", flush=True)
            continue
        err = _build(board, fresh)
        got, err2 = ({}, err) if err else _extract_sub(board, now)
        R.restore()
        if err2:
            status.append((col["col"], "FAILED", err2.splitlines()[-1] if err2.splitlines() else err2))
            print(f"  {col['col']}: FAILED", err2[-400:], flush=True)
            continue
        diff = [(k, v) for k, v in got.items() if live.get(k) != v]
        diff += [(k, None) for k in live if k not in got]
        rows_out += [(col["col"], k, v) for k, v in diff]
        status.append((col["col"], "OK", f"{len(diff)} numbers differ ({col['dir']})"))
        print(f"  {col['col']}: {len(diff)} differ ({time.time() - t:.0f} s)", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    stamp = built.isoformat().replace("+00:00", "Z")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(FIELDS)
    for col, k, v in rows_out:
        kind, rest = k.split("|", 1)
        key, qty = rest.rsplit("|", 1)
        w.writerow([stamp, col, kind, key, qty, "" if v is None else v])
    part = out / f"{board}_{i}of{n}.csv.gz"
    part.write_bytes(gzip.compress(buf.getvalue().encode()))
    meta = {"board": board, "season": season, "week": week, "built": stamp, "shard": f"{i}/{n}",
            "sha": R._git("rev-parse", "HEAD").strip(), "pff": pff, "columns": [c["col"] for c in mine],
            "status": status, "notes": notes if i == 1 else [],
            "live_numbers": len(live), "match_published": round(same / max(len(live), 1), 4),
            "seconds": round(time.time() - t0)}
    (out / f"{board}_{i}of{n}.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {part.name}: {len(rows_out)} rows, {part.stat().st_size / 1024:.0f} KB")
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a") as f:
            f.write(f"### {board} shard {i}/{n}: live matches published {meta['match_published']:.1%}\n\n"
                    "| Column | Result | Detail |\n|---|---|---|\n")
            f.writelines(f"| {c} | {s} | {d[:200]} |\n" for c, s, d in status)
            f.writelines(f"\n- {x}" for x in meta["notes"])
            f.write("\n")
    return 1 if any(s == "FAILED" for _, s, _ in status) else 0


# ---------------------------------------------------------------- merging into the weekly files

def _read_part(path: Path) -> dict[str, dict]:
    """{col: {"kind|key|qty": value or None}} from a shard's file."""
    out: dict[str, dict] = {}
    rows = csv.reader(io.StringIO(gzip.decompress(path.read_bytes()).decode()))
    next(rows, None)
    for _built, col, kind, key, qty, value in rows:
        out.setdefault(col, {})[f"{kind}|{key}|{qty}"] = float(value) if value != "" else None
    return out


def _kicked_off_during(ds: list[dict]) -> set[str]:
    """Games that kicked off before the last shard of this run finished (second review F6, Dec 23, 2026).
    A build drops a game's market line at its kickoff (market.quotes), so columns built after it would
    differ from live for that reason alone. The whole run leaves such a game out, and shadow_read.py then
    uses the last run that finished before the kickoff."""
    ends = [dt.datetime.fromisoformat(d["built"].replace("Z", "+00:00")).timestamp() + (d.get("seconds") or 0) for d in ds]
    live = _read_part(ds[0]["_csv"]).get("live", {})
    return {k.split("|")[1] for k, v in live.items()
            if k.startswith("game|") and k.endswith("|kickoff") and v is not None and v <= max(ends)}


def merge(parts: Path, log: Path) -> int:
    """Append each board's run to <league>/<season>_w<WW>.csv.gz and one line per board to runs.csv
    and per column to runs_columns.csv. `live` is shard 1's baseline; each other shard's baseline is
    stored as `live@<k>` where it differs, each column only where it differs from its own shard's
    baseline, and a `shard` row (kind meta) says which shard ran it. shadow_read.py puts them together."""
    by_board: dict[str, list[dict]] = {}
    for m in sorted(parts.glob("*.json")):
        d = json.loads(m.read_text())
        d["_csv"] = parts / (m.name[:-5] + ".csv.gz")
        by_board.setdefault(d["board"], []).append(d)
    runs, rcf = log / "runs.csv", log / "runs_columns.csv"
    new_runs, new_rc = not runs.exists(), not rcf.exists()
    with open(runs, "a", newline="") as rf, open(rcf, "a", newline="") as cf:
        w, cw = csv.writer(rf, lineterminator="\n"), csv.writer(cf, lineterminator="\n")
        if new_runs:
            w.writerow(["built", "board", "season", "week", "sha", "pff", "columns", "failed", "live_numbers",
                        "match_published", "shards_match", "rows", "kb", "notes"])
        if new_rc:
            cw.writerow(["built", "board", "col", "result", "detail"])
        for board, ds in sorted(by_board.items()):
            ds.sort(key=lambda d: int(d["shard"].split("/")[0]))
            if not ds[0]["shard"].startswith("1/") or not ds[0]["_csv"].is_file():
                print(f"{board}: shard 1 is missing; nothing merged for this board")
                continue
            stamp = ds[0]["built"]
            late = _kicked_off_during(ds)
            live = _read_part(ds[0]["_csv"]).get("live", {})
            lines = [("live", k, v) for k, v in live.items()]
            shard_eq = []
            for d in ds:
                if not d["_csv"].is_file():
                    continue
                k_ = int(d["shard"].split("/")[0])
                part = _read_part(d["_csv"])
                own = part.get("live", {})
                shard_eq.append(round(sum(own.get(k) == v for k, v in live.items()) / max(len(live), 1), 4))
                if k_ > 1:
                    # This shard's own baseline, where it differs from shard 1's. Runners differ in the last
                    # rounded digit (Dec 4: about 1 in 12 college numbers, by 0.01 pt), so each column is
                    # stored against the baseline built on its own runner, never re-based on shard 1's.
                    lines += [(f"live@{k_}", k, v) for k, v in own.items() if live.get(k) != v]
                    lines += [(f"live@{k_}", k, None) for k in live if k not in own]
                for c, st, _det in d["status"]:
                    if st != "OK":
                        continue
                    lines.append(("shard", f"meta|{c}|shard", float(k_)))
                    lines += [(c, k, v) for k, v in part.get(c, {}).items()]
            if late:
                lines = [x for x in lines if x[1].split("|", 2)[1] not in late]
                ds[0]["notes"] = ds[0]["notes"] + [f"left out (kicked off before the run ended): {', '.join(sorted(late))}"]
                print(f"{board}: {ds[0]['notes'][-1]}")
            buf = io.StringIO()
            bw = csv.writer(buf, lineterminator="\n")
            for c, k, v in lines:
                kind, rest = k.split("|", 1)
                key, qty = rest.rsplit("|", 1)
                bw.writerow([stamp, c, kind, key, qty, "" if v is None else v])
            dest = log / board / f"{ds[0]['season']}_w{int(ds[0]['week']):02d}.csv.gz"
            dest.parent.mkdir(parents=True, exist_ok=True)
            old = gzip.decompress(dest.read_bytes()) if dest.exists() else (",".join(FIELDS) + "\n").encode()
            dest.write_bytes(gzip.compress(old + buf.getvalue().encode()))
            failed = [c for d in ds for c, st, _ in d["status"] if st != "OK"]
            cols = [c for d in ds for c in d["columns"]]
            w.writerow([stamp, board, ds[0]["season"], ds[0]["week"], ds[0]["sha"][:10], ds[0]["pff"], len(cols),
                        " ".join(failed), ds[0]["live_numbers"], ds[0]["match_published"],
                        " ".join(f"{x:.4f}" for x in shard_eq), len(lines), dest.stat().st_size // 1024,
                        " / ".join(n for d in ds for n in d["notes"])])
            for d in ds:
                for c, st, det in d["status"]:
                    cw.writerow([stamp, board, c, st, det[:300]])
            print(f"{board}: {len(lines)} rows -> {dest.relative_to(log)} ({dest.stat().st_size / 1024:.0f} KB); "
                  f"{len(cols)} columns, {len(failed)} failed; shards' live vs shard 1: {shard_eq}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--board", required=True, choices=sorted(LEAGUE_DOCS))
    a.add_argument("--shard")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--log", type=Path, help="a checkout of the shadow-log branch (for shadow.variants files)")
    a.add_argument("--cols", help="only these columns (comma-separated; for a test)")
    m = sub.add_parser("merge")
    m.add_argument("--parts", type=Path, required=True)
    m.add_argument("--log", type=Path, required=True)
    x = sub.add_parser("extract")
    x.add_argument("board")
    x.add_argument("out", type=Path)
    x.add_argument("--now", type=float)
    a2 = ap.parse_args()
    if a2.cmd == "extract":
        a2.out.write_text(json.dumps(extract(a2.board, a2.now)))
        return 0
    if a2.cmd == "merge":
        return merge(a2.parts, a2.log)
    return run(a2.board, a2.shard, a2.out, a2.log, a2.cols)


if __name__ == "__main__":
    sys.exit(main())
