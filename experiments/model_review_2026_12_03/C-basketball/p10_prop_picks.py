"""Part 10: NBA prop picks (docs/lines/nba_prop_picks.csv) graded against hoopR's 2026-27 player box
scores (public, raw.githubusercontent.com/sportsdataverse/hoopR-nba-data, saved under
$REVIEW_WORK/C-basketball/hoopr/). Also: player projection accuracy from
docs/players/nba_log.csv vs the logged prop line; CLV of picks against the last logged line.
"""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import math, json
import numpy as np, pandas as pd

R = REPOS+"/bb-value-board"
H = WORK+"/C-basketball/hoopr"
pb = pd.read_parquet(f"{H}/nba_player_box_2027.parquet")
pb = pb[pb.season_type == 2] if (pb.season_type == 2).any() else pb
pb["threes"] = pb.three_point_field_goals_made
pb["played"] = (~pb.did_not_play.fillna(False)) & (pb.minutes.fillna(0) > 0)
box = pb.set_index(["game_id", "athlete_id"])[["points", "rebounds", "assists", "threes", "played", "minutes"]]
box = box[~box.index.duplicated()]
last_box_date = str(pb.game_date.max())


def dec(a):
    a = float(a)
    if a == 0 or abs(a) < 100:
        return np.nan
    return 1 + (a / 100 if a > 0 else 100 / -a)


def imp(a):
    return 1 / dec(a)


pp = pd.read_csv(f"{R}/docs/lines/nba_prop_picks.csv")
print("picks logged by date:\n", pp.date.value_counts().sort_index().to_dict())
pp = pp.join(box, on=["game_id", "athlete_id"], how="left", rsuffix="_b")
pp["actual"] = [r[r.stat] if not pd.isna(r.played) else np.nan for _, r in pp.iterrows()]
g = pp[pp.played == True].copy()
print(f"\npicks {len(pp)}; in box {pp.played.notna().sum()}; played {len(g)}; DNP {(pp.played==False).sum()}; "
      f"not yet in box (after {last_box_date}) {pp.played.isna().sum()}")
diff = np.where(g.side == "over", g.actual - g.line, g.line - g.actual)
g["res"] = np.sign(diff)
g["dec"] = g.price.apply(dec)
g["profit"] = np.where(g.res > 0, g.dec - 1, np.where(g.res < 0, -1.0, 0.0))
g["win"] = (g.res > 0).astype(float)


def summ(d, label):
    n = len(d)
    if n == 0:
        print(f"{label}: none"); return
    m = d.profit.mean(); se = d.profit.std(ddof=1) / math.sqrt(n)
    nb = d[d.res != 0]
    print(f"{label}: n={n} {int((d.res>0).sum())}-{int((d.res<0).sum())}-{int((d.res==0).sum())}  ROI {m*100:+.1f}% +- {se*100:.1f}  "
          f"won {nb.win.mean()*100:.1f}%  blend said {nb.chance.mean()*100:.1f}%  model {nb.model_chance.mean()*100:.1f}%  "
          f"market no-vig {nb.market_chance.mean()*100:.1f}%  price-implied {nb.price.apply(imp).mean()*100:.1f}%")


summ(g, "ALL graded")
summ(g[g.book.isin(["DraftKings", "FanDuel", "Kalshi"])], "at DK/FD/Kalshi")
summ(g[~g.book.isin(["DraftKings", "FanDuel", "Kalshi"])], "other books")
for s in ["points", "rebounds", "assists", "threes"]:
    summ(g[g.stat == s], f"  {s}")
for sd in ["over", "under"]:
    summ(g[g.side == sd], f"  {sd}")
for lo, hi in [(0, .05), (.05, .1), (.1, .2), (.2, 1)]:
    summ(g[(g.edge >= lo) & (g.edge < hi)], f"  claimed edge {lo}-{hi}")

# Calibration: Brier of blend, model, market on the same picks (pushes out)
nb = g[g.res != 0]
y = nb.win.values
for c in ["chance", "model_chance", "market_chance"]:
    p = nb[c].values
    print(f"Brier {c:14s} {np.mean((p-y)**2):.4f}  logloss {np.mean(-(y*np.log(p)+(1-y)*np.log(1-p))):.4f}")
d1 = (nb.model_chance - y) ** 2 - (nb.market_chance - y) ** 2
d2 = (nb.chance - y) ** 2 - (nb.market_chance - y) ** 2
print(f"Brier model-market {d1.mean():+.4f} +- {d1.std(ddof=1)/math.sqrt(len(d1)):.4f}; blend-market {d2.mean():+.4f} +- {d2.std(ddof=1)/math.sqrt(len(d2)):.4f}  (n={len(nb)}; picks are selected where model disagrees)")

# ---- My books field (my_price etc. exist only from Dec 3)
print("rows with my_book:", pp.my_book.notna().sum(), pp[pp.my_book.notna()].date.unique())

# ---- player projections vs the logged line and the outcome, all logged player-games
lg = pd.read_csv(f"{R}/docs/players/nba_log.csv")
print("\nplayer log rows", len(lg), "dup (date,game,athlete):", lg.duplicated(["game_id", "athlete_id"]).sum())
lg = lg.join(box, on=["game_id", "athlete_id"], how="inner", rsuffix="_b")
lg = lg[lg.played == True]
print("player-games with box score and played:", len(lg), "dates", lg.date.min(), lg.date.max())
for s in ["points", "rebounds", "assists", "threes"]:
    d = lg.dropna(subset=[f"line_{s}", f"p_{s}"])
    em = (d[f"p_{s}"] - d[s]).abs(); el = (d[f"line_{s}"] - d[s]).abs(); ea = (d[f"avg_{s}"] - d[s]).abs()
    dd = em - el
    bias = (d[f"p_{s}"] - d[f"line_{s}"]).mean()
    # direction: when projection differs from line by >= 10% of line, does the result fall on the projection's side?
    side = np.sign(d[f"p_{s}"] - d[f"line_{s}"]); r = np.sign(d[s] - d[f"line_{s}"]) * side
    big = (d[f"p_{s}"] - d[f"line_{s}"]).abs() >= 0.1 * d[f"line_{s}"]
    print(f"{s:9s} n={len(d)} MAE proj {em.mean():.3f} line {el.mean():.3f} season-avg {ea.mean():.3f}; proj-line {dd.mean():+.3f} +- {dd.std(ddof=1)/math.sqrt(len(d)):.3f}; "
          f"proj minus line mean {bias:+.2f}; projection side hits {(r[big]>0).sum()}-{(r[big]<0).sum()} when 10%+ off line")

# ---- betting the projection's side at the logged consensus price, every player-game with a line
print("\nprojection side at the logged consensus over/under price (all logged lines, not picks):")
for s in ["points", "rebounds", "assists", "threes"]:
    d = lg.dropna(subset=[f"line_{s}", f"p_{s}", f"over_{s}", f"under_{s}"]).copy()
    gap = (d[f"p_{s}"] - d[f"line_{s}"]) / d[f"line_{s}"]
    for thr in [0.0, 0.1]:
        e = d[gap.abs() > thr]
        over = e[f"p_{s}"] > e[f"line_{s}"]
        pr = np.where(over, e[f"over_{s}"], e[f"under_{s}"])
        res = np.sign(np.where(over, e[s] - e[f"line_{s}"], e[f"line_{s}"] - e[s]))
        dd = np.array([dec(x) for x in pr])
        okp = ~np.isnan(dd)
        e, over, pr, res, dd = e[okp], over[okp], pr[okp], res[okp], dd[okp]
        prof = np.where(res > 0, dd - 1, np.where(res < 0, -1, 0))
        # no-vig market chance for that side (power method approximated by multiplicative here)
        po = np.array([imp(x) for x in e[f"over_{s}"]]); pu = np.array([imp(x) for x in e[f"under_{s}"]])
        mk = np.where(over, po / (po + pu), pu / (po + pu))
        print(f"  {s:9s} gap>{thr:.0%}: n={len(e)} ROI {prof.mean()*100:+.1f}% +- {prof.std(ddof=1)/math.sqrt(len(e))*100:.1f}; "
              f"won {np.mean(res[res!=0]>0)*100:.1f}% vs market no-vig {np.nanmean(mk[res!=0])*100:.1f}%; overs {over.mean()*100:.0f}%")
