"""C1: NFL starting-QB input timing. Read-only.
Reads fb-value-board data/forecast_log/nfl_2026.csv (live rows, known-bad dropped), data/cache/qb_games_2026.csv
(actual QB by dropbacks), data/teasers/nfl_results.csv (final home margin).
For each NFL 2026 game with live log rows: QB shown at (a) first live row, (b) last row >= 44h before kickoff
(the Friday board), (c) last row before kickoff; compared with the QB who had the most dropbacks.
Prints mismatch counts, how late the board's QB changed, the market move before vs after the board's change,
and the board's margin miss on mismatched vs matched games (SE by game).
"""
import os, numpy as np, pandas as pd
R = os.environ.get("REVIEW_REPOS", "/home/claude") + "/fb-value-board/"
f = pd.read_csv(R + "data/forecast_log/nfl_2026.csv")
kb = pd.read_csv(R + "data/forecast_log/known_bad.csv")
f["at"] = pd.to_datetime(f["at"]); f["ko"] = pd.to_datetime(f.kickoff).dt.tz_localize(None)
f = f[~f["at"].isin(set(pd.to_datetime(kb[kb.league == "nfl"]["at"])))]
f = f[(f.source == "live") & (f["at"] < f.ko)].sort_values("at")
q = pd.read_csv(R + "data/cache/qb_games_2026.csv").sort_values("dropbacks").groupby(["game_id", "side"]).tail(1)
act = {(r.game_id, r.side): r.name for r in q.itertuples()}
res = pd.read_csv(R + "data/teasers/nfl_results.csv").drop_duplicates("game_id").set_index("game_id")
def key(n):  # "Jacoby Brissett" / "J.Brissett" -> ("j", "brissett")
    if not isinstance(n, str): return None
    n = n.replace(" Jr.", "").replace(" II", "").replace(" III", "").strip()
    if "." in n.split(" ")[0] and " " not in n: a, b = n.split(".", 1); return (a[:1].lower(), b.lower())
    p = n.split(" "); return (p[0][:1].lower(), p[-1].lower())
rows = []
for gid, g in f.groupby("game_id"):
    ko = g.ko.iloc[0]; fri = g[g["at"] <= ko - pd.Timedelta(hours=44)]
    for side in ["away", "home"]:
        a = act.get((gid, side))
        if a is None: continue
        col = side + "_qb"; seq = g[col].tolist()
        chg = g[g[col] != g[col].shift()]["at"].iloc[1:]  # times the board's QB changed
        last_chg_h = (ko - chg.iloc[-1]).total_seconds() / 3600 if len(chg) else np.nan
        rows.append(dict(game_id=gid, side=side, ko=ko, actual=a, first=seq[0], fri=fri[col].iloc[-1] if len(fri) else seq[0], last=seq[-1],
                         n_changes=len(chg), last_chg_h=last_chg_h, chg_at=chg.iloc[-1] if len(chg) else pd.NaT))
d = pd.DataFrame(rows)
for c in ["first", "fri", "last"]: d["ok_" + c] = [key(x) == key(y) for x, y in zip(d[c], d.actual)]
print(f"NFL 2026 team-games with live board rows and a known starter: {len(d)} ({d.game_id.nunique()} games), weeks {d.game_id.str[5:7].min()}-{d.game_id.str[5:7].max()}")
for c in ["first", "fri", "last"]:
    print(f"  board QB right at {c:5s} row: {d['ok_'+c].mean():.3f}  wrong {int((~d['ok_'+c]).sum())}")
print("  wrong at last pre-kickoff row:", d[~d.ok_last][["game_id", "side", "last", "actual"]].to_string(index=False))
c = d[d.n_changes > 0]
print(f"\nteam-games whose board QB changed during the week: {len(c)}; hours before kickoff of last change: median {c.last_chg_h.median():.1f}, "
      f"<24h: {(c.last_chg_h<24).sum()}, <6h: {(c.last_chg_h<6).sum()}")
# market move before vs after the board's QB change (board's own market_spread series)
mv = []
for r in c.itertuples():
    g = f[f.game_id == r.game_id]
    pre = g[g["at"] < r.chg_at]; post = g[g["at"] >= r.chg_at]
    if len(pre) == 0: continue
    first = g.market_spread.iloc[0]; at_chg = post.market_spread.iloc[0]; last = g.market_spread.iloc[-1]
    before_line = pre.market_spread.iloc[-1]
    mv.append(dict(game=r.game_id, side=r.side, h=r.last_chg_h, move_before=before_line - first, move_at_chg=at_chg - before_line, move_after=last - at_chg,
                   total=last - first))
m = pd.DataFrame(mv)
if len(m):
    m["share_before_or_at"] = (m.move_before + m.move_at_chg).abs() / m.total.abs().replace(0, np.nan)
    print("\nMarket spread move around the board's QB change (points, home terms):")
    print(m.round(2).to_string(index=False))
    big = m[m.total.abs() >= 1.5]
    print(f"games with |total move|>=1.5: {len(big)}; |move already in line by the build that switched QB| / |total|: mean {big.share_before_or_at.mean():.2f}")
# projection miss on games where the Friday board's QB was wrong
gm = d.groupby("game_id").agg(fri_wrong=("ok_fri", lambda s: (~s).any()), last_wrong=("ok_last", lambda s: (~s).any()))
fri = f[f["at"] <= f.ko - pd.Timedelta(hours=44)].groupby("game_id").tail(1).set_index("game_id")
last = f.groupby("game_id").tail(1).set_index("game_id")
gm = gm.join(res[["margin"]], how="inner")
for lab, src in [("friday", fri), ("last", last)]:
    gm[lab + "_miss"] = (src.proj_margin.reindex(gm.index) - gm.margin).abs()
    gm[lab + "_mkt_miss"] = (src.market_spread.reindex(gm.index) - gm.margin).abs()
print("\n(check sign: corr(proj_margin, margin) on last rows =", round(np.corrcoef(last.proj_margin.reindex(gm.index).fillna(0), gm.margin)[0, 1], 3), ")")
for flag in [True, False]:
    s = gm[gm.fri_wrong == flag].dropna(subset=["friday_miss"])
    dd = s.friday_miss - s.friday_mkt_miss
    print(f"Friday QB wrong={flag}: games {len(s)}; board miss {s.friday_miss.mean():.2f}; Friday-line miss {s.friday_mkt_miss.mean():.2f}; "
          f"board-minus-line {dd.mean():+.2f} ± {dd.std(ddof=1)/np.sqrt(max(len(dd),2)):.2f}")
d.to_csv(os.environ.get("REVIEW_WORK", "/home/claude/imprev/work") + "/C/c1_qb_rows.csv", index=False)
