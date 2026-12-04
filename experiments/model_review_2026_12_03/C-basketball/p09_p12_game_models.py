"""Parts 9 and 12: NBA and college game models on the 2026-27 live archive (out of sample: every
model piece was fitted on earlier seasons). Reads bb-value-board/docs/archive/<league>/*.json (games
frozen at the last build before tip, graded with finals) and docs/lines/<league>_lines.csv (every
ESPN line read, with the model's number at that moment) for line-movement CLV.
Run: python p09_p12_game_models.py
"""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, glob, math
import numpy as np, pandas as pd

R = REPOS+"/bb-value-board"
SCALE = {"nba": 7.0, "cbb": 6.5}


def ml_prob(a):
    a = float(a)
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def load(league):
    rows = []
    for f in sorted(glob.glob(f"{R}/docs/archive/{league}/2026-*.json")):
        for g in json.load(open(f))["games"].values():
            rows.append(g)
    df = pd.DataFrame(rows)
    df = df[df["final"].notna()].copy()
    df["act"] = df["final"].apply(lambda x: x["home"] - x["away"])
    df["act_tot"] = df["final"].apply(lambda x: x["home"] + x["away"])
    return df


def mean_se(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x)), len(x)


def ats(df, model_col, line_col, act_col):
    d = df.dropna(subset=[model_col, line_col]).copy()
    d = d[d[model_col] != d[line_col]]
    side = np.sign(d[model_col] - d[line_col])          # +1 = model says home covers
    res = np.sign(d[act_col] - d[line_col]) * side
    w, l, p = (res > 0).sum(), (res < 0).sum(), (res == 0).sum()
    u = np.where(res > 0, 100 / 110, np.where(res < 0, -1.0, 0.0))
    return w, l, p, u.mean(), u.std(ddof=1) / math.sqrt(len(u))


for lg in ["nba", "cbb"]:
    df = load(lg)
    print(f"\n===== {lg.upper()}  graded games {len(df)}  dates {df.date.min()}..{df.date.max()}")
    d = df.dropna(subset=["mkt_spread"])
    e_m = (d.margin - d.act).abs(); e_l = (d.mkt_spread - d.act).abs()
    print(f"games with a line {len(d)}: MAE model {e_m.mean():.2f}  line {e_l.mean():.2f}  diff (model-line) "
          "%.2f +- %.2f" % mean_se(e_m - e_l)[:2])
    if lg == "cbb":
        dn = d[d.neutral != True]
        e_m2 = (dn.margin - dn.act).abs(); e_l2 = (dn.mkt_spread - dn.act).abs()
        print(f"  non-neutral {len(dn)}: diff %.2f +- %.2f" % mean_se(e_m2 - e_l2)[:2])
    w, l, p, roi, se = ats(df, "margin", "mkt_spread", "act")
    print(f"model side vs frozen line: {w}-{l}-{p}  ROI/unit at -110 {roi*100:+.1f}% +- {se*100:.1f}")
    for gap in [2, 3, 5]:
        dd = df[(df.margin - df.mkt_spread).abs() >= gap]
        w, l, p, roi, se = ats(dd, "margin", "mkt_spread", "act")
        print(f"  gap>={gap}: {w}-{l}-{p} ROI {roi*100:+.1f}% +- {se*100:.1f}")
    dt = df.dropna(subset=["mkt_total"])
    et_m = (dt.total - dt.act_tot).abs(); et_l = (dt.mkt_total - dt.act_tot).abs()
    print(f"totals {len(dt)}: MAE model {et_m.mean():.2f} line {et_l.mean():.2f} diff %.2f +- %.2f" % mean_se(et_m - et_l)[:2])
    w, l, p, roi, se = ats(dt, "total", "mkt_total", "act_tot")
    print(f"  model over/under: {w}-{l}-{p} ROI {roi*100:+.1f}% +- {se*100:.1f}; model total - line mean "
          f"{(dt.total-dt.mkt_total).mean():+.2f}; actual - line mean {(dt.act_tot-dt.mkt_total).mean():+.2f}")
    # win chance
    y = (df.act > 0).astype(float)
    df["p_model"] = 1 / (1 + np.exp(-df.margin / SCALE[lg]))
    df["p_line"] = np.where(df.mkt_spread.notna(), 1 / (1 + np.exp(-df.mkt_spread.fillna(0) / SCALE[lg])), np.nan)
    ok = df.mkt_ml_home.notna() & df.mkt_ml_away.notna()
    ph = df.loc[ok, "mkt_ml_home"].apply(ml_prob); pa = df.loc[ok, "mkt_ml_away"].apply(ml_prob)
    df.loc[ok, "p_nv"] = ph / (ph + pa)
    m = ok & df.mkt_spread.notna()
    yy = y[m]
    def brier(p): return ((p - yy) ** 2)
    def ll(p): p = np.clip(p, 1e-4, 1 - 1e-4); return -(yy * np.log(p) + (1 - yy) * np.log(1 - p))
    print(f"win chance, {m.sum()} games with ML and spread:")
    for nm in ["p_model", "p_line", "p_nv", "win_prob"]:
        print(f"   {nm:9s} Brier {brier(df.loc[m, nm]).mean():.4f}  logloss {ll(df.loc[m, nm]).mean():.4f}")
    db = brier(df.loc[m, "p_model"]) - brier(df.loc[m, "p_nv"])
    dl = ll(df.loc[m, "p_model"]) - ll(df.loc[m, "p_nv"])
    print("   model - no-vig ML: Brier %.4f +- %.4f ; logloss %.4f +- %.4f" % (*mean_se(db)[:2], *mean_se(dl)[:2]))
    # the card's win_prob: check it equals win_chance(projection) where WIN_FROM_PROJECTION applies
    if lg == "nba":
        late = df[df.date >= "2026-12-03"]
        print(f"   archived games from Dec 3 graded: {len(late)}")

    # ---- line movement CLV from the line log
    L = pd.read_csv(f"{R}/docs/lines/{lg}_lines.csv", dtype={"game_id": str})
    L["fetched_at"] = pd.to_datetime(L.fetched_at, utc=True)
    tips = pd.concat([pd.DataFrame(json.load(open(f))["games"].values()) for f in glob.glob(f"{R}/docs/archive/{lg}/2026-*.json")])
    tips["tip"] = pd.to_datetime(tips.tip, utc=True)
    L = L.merge(tips[["id", "tip"]].drop_duplicates("id").rename(columns={"id": "game_id"}), on="game_id", how="inner")
    L = L[(L.fetched_at < L.tip) & L.close_spread.notna()].sort_values("fetched_at")
    first = L.groupby("game_id").first(); last = L.groupby("game_id").last()
    j = first.join(last[["close_spread", "close_total"]], rsuffix="_last")
    j = j[(j.index.isin(df.id.astype(str)))]
    side = np.sign(j.model_margin - j.close_spread)
    mv = (j.close_spread_last - j.close_spread) * side
    j2 = j[side != 0]; mv = mv[side != 0]
    a, b, _ = mean_se(mv)
    print(f"line move toward model side (first logged -> last before tip), {len(mv)} games, "
          f"two+ reads {(L.groupby('game_id').size()>1).sum()}: mean {a:.3f} +- {b:.3f} pts; toward {(mv>0).mean()*100:.1f}% away {(mv<0).mean()*100:.1f}% same {(mv==0).mean()*100:.1f}%")
    sidet = np.sign(j.model_total - j.close_total)
    mvt = ((j.close_total_last - j.close_total) * sidet)[sidet != 0]
    print("totals move toward model: mean %.3f +- %.3f n=%d" % mean_se(mvt))

    # ---- record of the model's side at the FIRST logged line (model number at that moment)
    fin = df.set_index(df.id.astype(str))[["act", "act_tot"]]
    jj = j.join(fin, how="inner")
    s1 = np.sign(jj.model_margin - jj.close_spread)
    r1 = np.sign(jj.act - jj.close_spread) * s1
    r1 = r1[s1 != 0]
    u = np.where(r1 > 0, 100/110, np.where(r1 < 0, -1.0, 0.0))
    print(f"model side at first logged line: {(r1>0).sum()}-{(r1<0).sum()}-{(r1==0).sum()} ROI {u.mean()*100:+.1f}% +- {u.std(ddof=1)/math.sqrt(len(u))*100:.1f}")
    for gap in [3, 5]:
        g = (jj.model_margin - jj.close_spread).abs() >= gap
        mvg = ((jj.close_spread_last - jj.close_spread) * s1)[g]
        rg = r1.reindex(jj.index[g]).dropna()
        ug = np.where(rg > 0, 100/110, np.where(rg < 0, -1.0, 0.0))
        print(f"   gap>={gap} at first line: n={g.sum()} move toward model {mvg.mean():.3f} +- {mvg.std(ddof=1)/math.sqrt(g.sum()):.3f}; record {(rg>0).sum()}-{(rg<0).sum()} ROI {ug.mean()*100:+.1f}%")
    hrs = (L.groupby('game_id').tip.first() - L.groupby('game_id').fetched_at.first()).dt.total_seconds()/3600
    print(f"   hours before tip of first logged line: median {hrs.median():.1f}, last logged median "
          f"{((L.groupby('game_id').tip.first() - L.groupby('game_id').fetched_at.last()).dt.total_seconds()/3600).median():.1f}")
