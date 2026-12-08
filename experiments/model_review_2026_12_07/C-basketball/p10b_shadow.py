"""Parts 10 and 12: out-of-sample check of the provisional rows using the shadow log (bb-value-board branch
`shadow-log`, dumped to $REVIEW_WORK/C/shadow by `git show origin/shadow-log:<file>`; runs from Dec 4, 2026).
For each game, the last shadow run before its kickoff. `live` = what the board had; a row's column = the board
with that row switched off (stored only where it differs; missing = same as live).
NBA: matchup adjustment (points, rebounds) and threes-by-attempts (threes) vs hoopR box. College: the three-formula
blend (margin) vs the final margin and the frozen line in docs/archive/cbb.
"""
import os, glob, json, math
import numpy as np, pandas as pd
REPOS = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7"))
WORK = os.environ.get("REVIEW_WORK", os.path.expanduser("~/review/work"))
S = WORK + "/C/shadow"; H = WORK + "/C/hoopr"; R = REPOS + "/bb-value-board"


def cl(x, c):
    x = pd.Series(np.asarray(x, float)); c = pd.Series(np.asarray(c)); ok = x.notna(); x, c = x[ok], c[ok]
    n = len(x); m = x.mean(); r = (x - m).groupby(c.values).sum(); G = len(r)
    return m, (math.sqrt((r ** 2).sum() * G / (G - 1)) / n if G > 1 else np.nan), n, G


def last_before_tip(lg):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{S}/{lg}/*.csv.gz"))])
    d["built"] = pd.to_datetime(d.built, utc=True)
    d["gid"] = d.key.astype(str).str.split("|").str[0]
    ko = d[(d.col == "live") & (d.qty == "kickoff")].groupby("gid").value.last()
    d["ko"] = pd.to_datetime(d.gid.map(ko), unit="s", utc=True)
    d = d[d.built < d.ko]
    lastrun = d[d.col == "live"].groupby("gid").built.max()
    d = d[d.built == d.gid.map(lastrun)]
    return d


# ---------------- NBA players
d = last_before_tip("nba")
pl = d[d.kind == "player"].copy()
wide = pl.pivot_table(index=["key", "qty"], columns="col", values="value", aggfunc="last")
wide = wide.reset_index()
wide["gid"] = wide.key.str.split("|").str[0].astype(int); wide["aid"] = wide.key.str.split("|").str[1].astype(int)
pb = pd.read_parquet(f"{H}/nba_player_box_2027.parquet")
pb["threes"] = pb.three_point_field_goals_made
pb = pb[(~pb.did_not_play.fillna(False)) & (pb.minutes.fillna(0) > 0)]
box = pb.drop_duplicates(["game_id", "athlete_id"]).set_index(["game_id", "athlete_id"])
print(f"NBA shadow: games {wide.gid.nunique()}, player-stat rows {len(wide)}; box through {pb.game_date.max()}")
for col, stats in [("nba-matchup-adjustment", ["points", "rebounds"]), ("nba-threes-by-attempts", ["threes"])]:
    for s in stats:
        w = wide[wide.qty == s].copy()
        w["off"] = w[col].where(w[col].notna(), w["live"]) if col in w else w["live"]
        w["act"] = [box.loc[(g, a), s] if (g, a) in box.index else np.nan for g, a in zip(w.gid, w.aid)]
        w = w.dropna(subset=["act", "live"])
        ch = (w.off != w.live)
        dd = (w.live - w.act).abs() - (w.off - w.act).abs()
        m, se, n, G = cl(dd, w.gid)
        dch = dd[ch]; m2, se2, n2, G2 = cl(dch, w.gid[ch]) if ch.sum() > 1 else (np.nan, np.nan, int(ch.sum()), 0)
        sq = (w.live - w.act) ** 2 - (w.off - w.act) ** 2; m3, se3, _, _ = cl(sq[ch], w.gid[ch]) if ch.sum() > 1 else (np.nan,) * 4
        print(f"  {col} / {s}: played {n} (games {G}), changed {int(ch.sum())}; MAE live-off all {m:+.4f} +- {se:.4f}; on changed rows {m2:+.4f} +- {se2:.4f}; MSE on changed {m3:+.4f} +- {se3:.4f}; mean |live-off| {(w.live-w.off).abs()[ch].mean():.3f}")

# prop p_over at main line: live vs all_off (no prices graded here, just presence)
pr = d[d.kind == "prop"]
print("  prop rows (p_over) in last pre-tip runs:", len(pr), pr.col.value_counts().to_dict())

# ---------------- College blend
c = last_before_tip("cbb")
gm = c[(c.kind == "game") & (c.qty == "margin")].pivot_table(index="gid", columns="col", values="value", aggfunc="last")
gm["off"] = gm["cbb-three-formula-blend"].where(gm["cbb-three-formula-blend"].notna(), gm["live"])
rows = []
for f in glob.glob(f"{R}/docs/archive/cbb/2026-*.json"):
    rows += list(json.load(open(f))["games"].values())
a = pd.DataFrame(rows); a = a[a.final.notna()]
a["act"] = a.final.apply(lambda x: x["home"] - x["away"]); a["gid"] = a.id.astype(str)
j = gm.join(a.set_index("gid")[["act", "mkt_spread", "margin", "date"]], how="inner")
dd = (j.live - j.act).abs() - (j.off - j.act).abs()
m, se, n, _ = cl(dd, j.index)
print(f"\nCBB blend (live) vs ratings model alone (off): games {n} ({j.date.min()}..{j.date.max()}); MAE live-off {m:+.3f} +- {se:.3f}; "
      f"MAE live {(j.live-j.act).abs().mean():.2f} off {(j.off-j.act).abs().mean():.2f}; changed {(j.live!=j.off).sum()}")
jl = j.dropna(subset=["mkt_spread"])
for nm in ["live", "off"]:
    x = jl[jl[nm] != jl.mkt_spread]; s = np.sign(x[nm] - x.mkt_spread); r = np.sign(x.act - x.mkt_spread) * s
    print(f"   {nm}: vs frozen line {(r>0).sum()}-{(r<0).sum()}-{(r==0).sum()}; MAE minus line {((x[nm]-x.act).abs()-(x.mkt_spread-x.act).abs()).mean():+.3f}")
print("   shadow live == archived margin:", int((abs(j.live - j.margin) < 0.051).sum()), "of", len(j))
