"""Part 10 (Dec 7 rerun): NBA prop picks and player projections.
Inputs: bb-value-board docs/lines/nba_prop_picks.csv (every pick, as logged), docs/lines/nba_prop_closes.csv
(fix B6 closing reads, from Dec 5), docs/players/nba_log.csv (every projection with the logged consensus line),
hoopR 2026-27 player box ($REVIEW_WORK/C/hoopr, through Dec 6), hoopR schedule.
SEs clustered by game (picks in one game share minutes/pace/blowout shocks). $10 flat at the logged price.
"""
import os, math, json
import numpy as np, pandas as pd
REPOS = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7"))
WORK = os.environ.get("REVIEW_WORK", os.path.expanduser("~/review/work"))
R = REPOS + "/bb-value-board"; H = WORK + "/C/hoopr"
pb = pd.read_parquet(f"{H}/nba_player_box_2027.parquet")
pb["threes"] = pb.three_point_field_goals_made
pb["played"] = (~pb.did_not_play.fillna(False)) & (pb.minutes.fillna(0) > 0)
box = pb.drop_duplicates(["game_id", "athlete_id"]).set_index(["game_id", "athlete_id"])[["points", "rebounds", "assists", "threes", "played", "minutes"]]
LAST = str(pb.game_date.max())
MY = ["DraftKings", "FanDuel", "Kalshi"]


def dec(a):
    a = float(a)
    if abs(a) < 100: return np.nan
    return 1 + (a / 100 if a > 0 else 100 / -a)


def cl(x, c):
    x = pd.Series(np.asarray(x, float)).reset_index(drop=True); c = pd.Series(np.asarray(c)).reset_index(drop=True)
    ok = x.notna(); x = x[ok]; c = c[ok]
    n = len(x)
    if n < 2: return (x.mean() if n else np.nan), np.nan, n, c.nunique()
    m = x.mean(); r = (x - m).groupby(c.values).sum(); G = len(r)
    return m, (math.sqrt((r ** 2).sum() * G / (G - 1)) / n if G > 1 else np.nan), n, G


# ---------- nights with 0 picks
sch = pd.read_parquet(f"{H}/nba_nba_schedule_2027.parquet")
sch["d"] = pd.to_datetime(sch.game_date_time if "game_date_time" in sch else sch.game_date, utc=True).dt.tz_convert("America/New_York").dt.date.astype(str) if "game_date_time" in sch else sch.game_date.astype(str)
pp = pd.read_csv(f"{R}/docs/lines/nba_prop_picks.csv")
nights = sch[(sch.d >= "2026-11-17") & (sch.d <= "2026-12-07")].groupby("d").game_id.nunique()
pk = pp.groupby("date").agg(picks=("game_id", "size"), games=("game_id", "nunique"))
t = pd.DataFrame({"games_sched": nights}).join(pk).fillna(0).astype(int)
print("NBA nights: scheduled games, picks, games with picks\n" + t.T.to_string())
print("nights since Nov 29 with 0 picks:", list(t[(t.index >= "2026-11-29") & (t.picks == 0) & (t.games_sched > 0)].index))

# ---------- grade picks
pp = pp.join(box, on=["game_id", "athlete_id"], how="left")
pp["actual"] = [r[r.stat] if r.played == True else np.nan for _, r in pp.iterrows()]
g = pp[pp.played == True].copy()
print(f"\npicks {len(pp)}; graded (played, box through {LAST}) {len(g)}; DNP {int((pp.played==False).sum())}; not in box yet {int(pp.played.isna().sum())}")
diff = np.where(g.side == "over", g.actual - g.line, g.line - g.actual)
g["res"] = np.sign(diff)
g["profit"] = np.where(g.res > 0, g.price.apply(dec) - 1, np.where(g.res < 0, -1.0, 0.0))
g["imp"] = 1 / g.price.apply(dec)
# at Ryan's book where logged (from Dec 3): my_price
g["my_profit"] = np.where(g.my_price.notna(), np.where(g.res > 0, g.my_price.apply(lambda a: dec(a) if pd.notna(a) else np.nan) - 1, np.where(g.res < 0, -1.0, 0.0)), np.nan)


def summ(d, label, col="profit"):
    d = d[d[col].notna()]
    if not len(d): print(f"  {label}: none"); return
    m, se, n, G = cl(d[col], d.game_id)
    nb = d[d.res != 0]; y = (nb.res > 0).astype(float)
    bb = cl((nb.chance - y) ** 2 - (nb.market_chance - y) ** 2, nb.game_id)
    bm = cl((nb.model_chance - y) ** 2 - (nb.market_chance - y) ** 2, nb.game_id)
    print(f"  {label}: n={n} games={G} {int((d.res>0).sum())}-{int((d.res<0).sum())}-{int((d.res==0).sum())} ROI {m*100:+.1f}% +- {se*100:.1f}; "
          f"won {y.mean()*100:.1f}% | blend said {nb.chance.mean()*100:.1f} model {nb.model_chance.mean()*100:.1f} market no-vig {nb.market_chance.mean()*100:.1f} price {nb.imp.mean()*100:.1f}; "
          f"Brier blend-mkt {bb[0]:+.4f}+-{bb[1]:.4f}, model-mkt {bm[0]:+.4f}+-{bm[1]:.4f}")


print("\nPICKS (SE clustered by game):")
summ(g, "ALL")
summ(g[g.date < "2026-12-03"], "before Dec 3")
summ(g[g.date >= "2026-12-03"], "Dec 3+")
summ(g[g.book.isin(MY)], "pick's book is DK/FD/Kalshi")
for b in MY: summ(g[g.book == b], f"  book {b}")
summ(g[g.my_price.notna()], "Dec 3+ at Ryan's book price (my_price)", "my_profit")
for s in ["points", "rebounds", "assists", "threes"]: summ(g[g.stat == s], f"  {s}")
for sd in ["over", "under"]: summ(g[g.side == sd], f"  {sd}")

# ---------- CLV from closes (fix B6)
c = pd.read_csv(f"{R}/docs/lines/nba_prop_closes.csv")
print(f"\nCLOSES: rows {len(c)}, pick dates {sorted(c.date.unique())}, picks on those dates {int(pp.date.isin(c.date.unique()).sum())}, minutes_to_tip median {c.minutes_to_tip.median()}")
for col in ["clv_pin", "clv_books", "price_move", "clv_pin_my", "clv_books_my"]:
    m, se, n, G = cl(c[col], c.game_id)
    print(f"  {col:13s} mean {m*100:+.2f} pts +- {se*100:.2f} (n={n}, games={G}); beat {np.mean(c[col].dropna()>0)*100:.0f}%")
# recompute clv_books from fields as a check
cb = c.dropna(subset=["books_novig"]).copy()
cb["imp"] = 1 / cb.price.apply(dec)
cb["chk"] = cb.books_novig - cb.imp
print("  recomputed clv_books (books_novig - 1/dec(price)) max abs diff vs logged:", float((cb.chk - cb.clv_books).abs().max()))
# baseline: what a pick at the median book's own close would have
c2 = c.merge(pp[["date", "game_id", "athlete_id", "stat", "side", "line", "chance", "market_chance", "model_chance"]].drop_duplicates(["game_id", "athlete_id", "stat", "side", "line"]),
             on=["game_id", "athlete_id", "stat", "side", "line"], how="left", suffixes=("", "_p"))
x = c2.dropna(subset=["books_novig", "market_chance"])
m, se, n, G = cl(x.books_novig - x.market_chance, x.game_id)
print(f"  market no-vig at pick time -> books no-vig at close, picked side: {m*100:+.2f} pts +- {se*100:.2f} (n={n}) [does the market move toward the pick?]")
m, se, n, G = cl(x.chance - x.books_novig, x.game_id)
print(f"  blend chance minus closing no-vig: {m*100:+.2f} +- {se*100:.2f} (n={n})")

# ---------- projections vs line / actual
lg = pd.read_csv(f"{R}/docs/players/nba_log.csv")
lg = lg.join(box, on=["game_id", "athlete_id"], how="inner"); lg = lg[lg.played == True]
print(f"\nPROJECTIONS: logged player-games played {len(lg)} ({lg.date.min()}..{lg.date.max()})")
for per, sub in [("all", lg), ("Dec 3+", lg[lg.date >= "2026-12-03"])]:
    for s in ["points", "rebounds", "assists", "threes"]:
        d = sub.dropna(subset=[f"line_{s}", f"p_{s}"])
        if len(d) < 3: continue
        dd = (d[f"p_{s}"] - d[s]).abs() - (d[f"line_{s}"] - d[s]).abs()
        m, se, n, G = cl(dd, d.game_id)
        da = (d[f"p_{s}"] - d[s]).abs() - (d[f"avg_{s}"] - d[s]).abs()
        ma, sa, _, _ = cl(da, d.game_id)
        # calibration of over/under: model side at the consensus price
        print(f"  {per:6s} {s:9s} n={n}: MAE proj {(d[f'p_{s}']-d[s]).abs().mean():.3f} line {(d[f'line_{s}']-d[s]).abs().mean():.3f} proj-line {m:+.3f} +- {se:.3f}; "
              f"proj-season avg {ma:+.3f} +- {sa:.3f}; mean proj-line {(d[f'p_{s}']-d[f'line_{s}']).mean():+.2f}, actual-line {(d[s]-d[f'line_{s}']).mean():+.2f}")
