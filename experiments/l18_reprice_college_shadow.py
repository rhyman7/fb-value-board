"""One-time correction of the college shadow log's receiver props (Outstanding tracker L18, Jan 1, 2027).

    python experiments/l18_reprice_college_shadow.py --log ../shadow-log --out /tmp/l18            # check + before and after
    python experiments/l18_reprice_college_shadow.py --log ../shadow-log --out /tmp/l18 --apply    # also rewrite --log's files

What was wrong: scripts/shadow_columns.py `extract` priced college props without
cfbpropboard.with_target_share, so every receiver's target share was 0 and his range was squeezed to
almost nothing. The page and the Parlays legs were right. NFL is not affected.

What this does, per build and per column: takes the player's projections from the log itself (the
column's own, on its own shard's baseline), his reception share from the board committed at that run's
sha, and prices the same line with the same prop parameters (the receiving fits are identical in every
run's commit, and no college flip touches them; both checked here). Only `prop` rows of stats that read
the target share (receptions, receiving yards; anytime TD for WR and TE) are replaced. A column is then
stored again only where it differs from its own shard's baseline, as the log always is.

Builds made on the fixed code are left alone, and so are builds already corrected (--apply lists them in
the log's corrections.json), so it can be run again. --apply writes nothing unless check 1 is exact.

It reads no game result. Checks, all printed:
  1. with the share at 0 it must reproduce the logged numbers (the method is the log's own);
  2. with the share it is compared with the Parlays legs logged by the same build, which were priced
     with the share (an independent check of the share used).
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nflmodel import propmarket as PM, props as P  # noqa: E402

SHARE_STATS = {"receptions": ("WR", "TE", "RB"), "rec_yds": ("WR", "TE", "RB"), "anytime_td": ("WR", "TE")}


def git(repo, *a) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, check=True).stdout


def fixed(repo, sha) -> bool:
    return b"with_target_share" in git(repo, "show", f"{sha}:scripts/shadow_columns.py")


def read(f: Path) -> pd.DataFrame:
    """Values stay text as written, so untouched rows go back byte for byte."""
    return pd.read_csv(io.BytesIO(gzip.decompress(f.read_bytes())), dtype=str, keep_default_na=False)


def rkey(d):
    return d["kind"] + "|" + d["key"] + "|" + d["qty"]


def num(s):
    return None if s == "" else float(s)


def price(model, want: pd.DataFrame, proj: dict, info: dict, share: bool) -> dict:
    """{prop key: (p_over, mu)} for the wanted lines, from {(g|id, stat): value} projections."""
    out = {}
    for (stat, grp), x in want.groupby(["stat", "grp"]):
        x = x[[k in proj for k in x["pk"]]]
        if x.empty:
            continue
        d = pd.DataFrame([{f"{c}_proj": proj[k].get(c) or 0.0 for c in P_STATS} for k in x["pk"]])
        d["tgt_share"] = [info[k]["share"] if share else 0.0 for k in x["pk"]]
        d["car_share"] = [info[k]["car"] for k in x["pk"]]
        d["group"] = grp
        over, _p, _u = model.probs(d, stat, grp, x["L"].to_numpy(float))
        mu = P.line_mean(d, stat, grp, model)
        for k, o, m in zip(x["key"], np.ravel(over), np.ravel(mu)):
            out[k] = (round(float(o), 4), round(float(m), 4))
    return out


P_STATS = ["pass_att", "completions", "pass_yds", "pass_td", "ints", "carries", "rush_yds", "rush_td", "receptions", "rec_yds", "rec_td"]
LAB = [(re.compile(r"^(.*) anytime TD$"), "anytime_td"), (re.compile(r"^(.*) (\d+)\+ receptions$"), "receptions"),
       (re.compile(r"^(.*) (\d+)\+ rec yds$"), "rec_yds"), (re.compile(r"^(.*) under ([\d.]+) receptions$"), "receptions"),
       (re.compile(r"^(.*) under ([\d.]+) rec yds$"), "rec_yds")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", default=str(ROOT), help="a clone that has every run's commit")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(a.log / "runs.csv")
    sha = runs[runs["board"] == "cfb"].set_index("built")["sha"].astype(str).to_dict()
    model = P.PropModel.load(ROOT / "data" / "cfb" / "prop_params.json")
    now = json.loads((ROOT / "data" / "cfb" / "prop_params.json").read_text())
    fits = lambda d: {k: {n: v for n, v in d[k].items() if n.split("|")[0] in SHARE_STATS} for k in ("counts", "yards", "isotonic")}
    note = a.log / "corrections.json"
    done = json.loads(note.read_text()) if note.exists() else []
    had = {b for c in done for b in c["builds"]}
    zero_n = zero_bad = 0
    files = {}
    ba, legchk, skipped, seen, drop = [], [], [], [], []
    for f in sorted((a.log / "cfb").glob("*.csv.gz")):
        raw = read(f)
        new_parts = []
        for built, d in raw.groupby("built", sort=False):
            s = sha[built]
            if built in had or fixed(a.repo, s):
                skipped.append(built)
                new_parts.append(d)
                continue
            if fits(json.loads(git(a.repo, "show", f"{s}:data/cfb/prop_params.json"))) != fits(now):
                raise SystemExit(f"{built}: the receiving fits differ from today's")
            board = {f"{p['game']}|{p['id']}": p for p in json.loads(git(a.repo, "show", f"{s}:docs/cfb/data.json"))["players"]["players"]}
            info = {k: {"share": (p.get("why") or {}).get("rec_share") or 0.0, "car": (p.get("why") or {}).get("car_share") or 0.0,
                        "grp": PM.GROUP.get(p["pos"], p["pos"]), "name": p["name"], "played": p.get("proj_played")} for k, p in board.items()}
            vals = {c: dict(zip(rkey(x), x["value"])) for c, x in d.groupby("col", sort=False)}
            shard = {k: int(float(v)) for k, v in d.loc[d["col"] == "shard", ["key", "value"]].to_numpy()}
            live = vals["live"]

            def base(k):
                b = dict(live)
                for q, v in vals.get(f"live@{k}", {}).items():
                    if v == "":
                        b.pop(q, None)
                    else:
                        b[q] = v
                return b

            def merged(b, c):
                m = dict(b)
                for q, v in vals.get(c, {}).items():
                    if v == "":
                        m.pop(q, None)
                    else:
                        m[q] = v
                return m

            def reprice(m):
                """The column's prop numbers for target-share stats, priced again from its own projections."""
                nonlocal zero_n, zero_bad
                proj, wr = {}, []
                for q, v in m.items():
                    kind, rest = q.split("|", 1)
                    if kind == "player":
                        pk, st = rest.rsplit("|", 1)
                        if st in P_STATS:
                            proj.setdefault(pk, {})[st] = float(v)
                    elif kind == "prop" and q.endswith("|p_over"):
                        key = rest.rsplit("|", 1)[0]
                        g, i, stat, L, _ = key.split("|")
                        pk = f"{g}|{i}"
                        if stat in SHARE_STATS:
                            if pk not in info:
                                drop.append((built, key))
                                continue
                            if info[pk]["grp"] in SHARE_STATS[stat]:
                                wr.append({"key": key, "pk": pk, "stat": stat, "grp": info[pk]["grp"], "L": float(L)})
                if not wr:
                    return {}
                want = pd.DataFrame(wr)
                z = price(model, want, proj, info, False)
                for k, (o, mu) in z.items():
                    zero_n += 1
                    zero_bad += abs(o - float(m[f"prop|{k}|p_over"])) > 1.01e-4 or abs(mu - float(m[f"prop|{k}|mu"])) > 1.01e-4
                # a Questionable player is priced as the page does, on his projection given he plays. Columns that
                # remove the shade carry no play_chance and keep their own.
                pj = {k: ({**v, **{s_: float(x or 0) for s_, x in info[k]["played"].items()}}
                          if info.get(k, {}).get("played") and f"player|{k}|play_chance" in m else v) for k, v in proj.items()}
                r = price(model, want, pj, info, True)
                return {**{f"prop|{k}|p_over": f"{o}" for k, (o, _m) in r.items()}, **{f"prop|{k}|mu": f"{mu}" for k, (_o, mu) in r.items()}}

            nb = {k: base(k) for k in {1, *shard.values()}}
            fix = {k: {**nb[k], **reprice(nb[k])} for k in nb}
            want_cols = {"live": fix[1]}
            diffs = {}
            for k in nb:
                if k > 1:
                    diffs[f"live@{k}"] = (fix[1], fix[k])
            for c, k in shard.items():
                m = merged(nb[k], c)
                diffs[c] = (fix[k], {**m, **reprice(m)})
            # rebuild the build's rows: untouched ones as they were, prop rows of the share stats afresh
            def mine(q):
                p_ = q.split("|")
                return p_[0] == "prop" and p_[3] in SHARE_STATS and info.get(f"{p_[1]}|{p_[2]}", {}).get("grp") in SHARE_STATS[p_[3]]
            rows = []
            for c, x in d.groupby("col", sort=False):
                q = rkey(x)
                x = x.assign(_q=q)
                if c == "live":
                    x["value"] = [fix[1][k] if mine(k) else v for k, v in zip(x["_q"], x["value"])]
                    rows.append(x.drop(columns="_q"))
                elif c in diffs:
                    rows.append(x[[not mine(k) for k in x["_q"]]].drop(columns="_q"))
                else:
                    rows.append(x.drop(columns="_q"))
            for c, (b, m) in diffs.items():
                add = [(k, v) for k, v in m.items() if mine(k) and (k not in b or float(b[k]) != float(v))]
                add += [(k, "") for k in b if mine(k) and k not in m]
                if add:
                    rows.append(pd.DataFrame([(built, c, *(lambda z: (z[0], z[1].rsplit("|", 1)[0], z[1].rsplit("|", 1)[1]))(k.split("|", 1)), v)
                                              for k, v in add], columns=["built", "col", "kind", "key", "qty", "value"]))
            new_parts.append(pd.concat(rows, ignore_index=True))
            # before and after, live column
            for k in live:
                if mine(k) and k.endswith("|p_over"):
                    g, i, stat, L, alt = k.split("|")[1:6]
                    ba.append((f.name[:8], built, g, i, info[f"{g}|{i}"]["grp"], stat, float(L), alt, float(live[k]), float(fix[1][k]),
                               float(live[k[:-6] + "mu"]), float(fix[1][k[:-6] + "mu"])))
            seen.append((built, s, len(d), len(new_parts[-1])))
            # check 2: the Parlays legs of the same build were priced with the share
            byname = {}
            for k, v in info.items():
                byname.setdefault((k.split("|")[0], v["name"]), []).append(k)
            proj = {}
            for q, v in live.items():
                if q.startswith("player|"):
                    pk, st = q[7:].rsplit("|", 1)
                    if st in P_STATS:
                        proj.setdefault(pk, {})[st] = float(v)
            w = []
            for q, v in live.items():
                if not (q.startswith("leg|") and q.endswith("|pm") and "|prop|" in q):
                    continue
                g, _m, lab = q[4:-3].split("|", 2)
                for rx, stat in LAB:
                    mt = rx.match(lab)
                    if not mt:
                        continue
                    ks = byname.get((g, mt.group(1)), [])
                    if len(ks) == 1 and ks[0] in proj and info[ks[0]]["grp"] in SHARE_STATS[stat]:
                        und = " under " in lab
                        L = 0.5 if stat == "anytime_td" else float(mt.group(2)) - (0 if und else 0.5)
                        w.append({"key": q, "pk": ks[0], "stat": stat, "grp": info[ks[0]]["grp"], "L": L, "und": und, "pm": float(v)})
                    break
            if w:
                w = pd.DataFrame(w)
                hit, sq = price(model, w, proj, info, True), price(model, w, proj, info, False)
                for r in w.itertuples():
                    p1, p0 = hit[r.key][0], sq[r.key][0]
                    legchk.append((built, r.pk, r.stat, r.pm, 1 - p1 if r.und else p1, 1 - p0 if r.und else p0))
        new = pd.concat(new_parts, ignore_index=True)
        buf = new.to_csv(index=False, lineterminator="\n").encode()
        (a.out / f.name).write_bytes(gzip.compress(buf, mtime=0))
        if any(b in {x[0] for x in seen} for b in raw["built"].unique()):
            files[f] = a.out / f.name
        print(f"{f.name}: {len(raw)} rows -> {len(new)}")
    ba = pd.DataFrame(ba, columns=["file", "built", "game", "player", "grp", "stat", "line", "alt", "before", "after", "mu_before", "mu_after"])
    ba.to_csv(a.out / "before_after.csv", index=False)
    lc = pd.DataFrame(legchk, columns=["built", "pk", "stat", "pm", "fixed", "zero"])
    lc.to_csv(a.out / "legs_check.csv", index=False)
    print(f"builds corrected {len(seen)}, already right {len(skipped)}; lines with no player on the board {len(drop)}")
    print(f"check 1: share 0 reproduces the log on {zero_n - zero_bad} of {zero_n} numbers, every column")
    if len(lc):
        e1, e0 = (lc.fixed - lc.pm).abs(), (lc.zero - lc.pm).abs()
        print(f"check 2: {len(lc)} Parlays legs; within 0.002 of the leg: corrected {(e1 <= .002).mean():.1%}, as logged {(e0 <= .002).mean():.1%}; "
              f"mean gap {e1.mean():.4f} against {e0.mean():.4f}")
    if len(ba):
        print(ba.groupby(["stat", "grp"])[["before", "after"]].agg(["size", "mean"]).round(4).to_string())
    if a.apply:
        if zero_bad or drop:
            print("NOT applied: check 1 is not exact, or a line has no player")
            return 1
        for f, src in files.items():
            f.write_bytes(src.read_bytes())
        if seen:
            done.append({"what": "college receivers' prop chances priced again with their reception share (Outstanding tracker L18)",
                         "date": dt.date.today().isoformat(), "script": "experiments/l18_reprice_college_shadow.py on main",
                         "log_before": git(a.log, "rev-parse", "HEAD").decode().strip(), "builds": [x[0] for x in seen]})
            note.write_text(json.dumps(done, indent=1) + "\n")
        print(f"applied: {len(files)} files, {len(seen)} builds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
