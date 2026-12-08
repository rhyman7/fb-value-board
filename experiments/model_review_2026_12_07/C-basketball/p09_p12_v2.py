"""Parts 9 and 12 (Dec 7 rerun): NBA and college game models on the 2026-27 live archive, with slices.
Reads bb-value-board/docs/archive/<league>/2026-*.json (board frozen before tip, graded with finals) and
docs/lines/<league>_lines.csv (every ESPN line read with the model's number then).
Slices: all; before Dec 3; Dec 3+ (NBA live spread weight 0 + win chance from projection); NBA Dec 5+
(market ratings switched on, first build with marketRatingsGames have>=150 was 2026-12-05 15:08 UTC; we
slice on game date >= Dec 6 to be safe, and >= Dec 5 by frozen time).
Paired SEs (per game). Out of sample: all model pieces fitted on earlier seasons.
"""
import os, json, glob, math
import numpy as np, pandas as pd
REPOS = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7"))
R = REPOS + "/bb-value-board"
SCALE = {"nba": 7.0, "cbb": 6.5}


def ml_prob(a):
    a = float(a); return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def mse(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return (float(x.mean()) if len(x) else np.nan), np.nan, len(x)
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x)), len(x)


def load(lg):
    rows = []
    for f in sorted(glob.glob(f"{R}/docs/archive/{lg}/2026-*.json")):
        rows += list(json.load(open(f))["games"].values())
    df = pd.DataFrame(rows)
    df = df[df.final.notna()].copy()
    df["act"] = df.final.apply(lambda x: x["home"] - x["away"])
    df["act_tot"] = df.final.apply(lambda x: x["home"] + x["away"])
    if "model_win_prob" not in df: df["model_win_prob"] = np.nan
    df["p_model"] = df.model_win_prob.where(df.model_win_prob.notna(), 1 / (1 + np.exp(-df.margin / SCALE[lg])))
    ok = df.mkt_ml_home.notna() & df.mkt_ml_away.notna()
    ph = df.loc[ok, "mkt_ml_home"].apply(ml_prob); pa = df.loc[ok, "mkt_ml_away"].apply(ml_prob)
    df.loc[ok, "p_nv"] = ph / (ph + pa)
    return df


def block(df, lg, label):
    print(f"\n--- {lg.upper()} {label}: graded games {len(df)} ({df.date.min()}..{df.date.max()})")
    if not len(df): return
    d = df.dropna(subset=["mkt_spread"])
    e = (d.margin - d.act).abs() - (d.mkt_spread - d.act).abs()
    print(f"  margin MAE model {(d.margin-d.act).abs().mean():.2f} line {(d.mkt_spread-d.act).abs().mean():.2f}  model-line %+.2f +- %.2f (n=%d)" % mse(e))
    dd = d[d.margin != d.mkt_spread]
    s = np.sign(dd.margin - dd.mkt_spread); r = np.sign(dd.act - dd.mkt_spread) * s
    u = np.where(r > 0, 100 / 110, np.where(r < 0, -1.0, 0.0))
    print(f"  model side vs frozen line: {(r>0).sum()}-{(r<0).sum()}-{(r==0).sum()} ROI at -110 %+.1f%% +- %.1f" % (u.mean()*100, u.std(ddof=1)/math.sqrt(len(u))*100))
    if "projection" in d:
        print(f"  board projection == line: {(abs(d.projection-d.mkt_spread)<0.051).sum()} of {len(d)}")
    t = df.dropna(subset=["mkt_total"])
    et = (t.total - t.act_tot).abs() - (t.mkt_total - t.act_tot).abs()
    print(f"  totals MAE model {(t.total-t.act_tot).abs().mean():.2f} line {(t.mkt_total-t.act_tot).abs().mean():.2f} diff %+.2f +- %.2f (n=%d); model-line mean %+.2f; actual-line mean %+.2f"
          % (*mse(et), (t.total - t.mkt_total).mean(), (t.act_tot - t.mkt_total).mean()))
    m = df.p_nv.notna()
    x = df[m]; y = (x.act > 0).astype(float)
    def br(p): return (p - y) ** 2
    def ll(p): p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    out = []
    for c in ["p_model", "win_prob", "p_nv"]:
        out.append(f"{c} B {br(x[c]).mean():.4f} LL {ll(x[c]).mean():.4f}")
    print(f"  win chance n={len(x)}: " + "; ".join(out))
    for c in ["p_model", "win_prob"]:
        b = mse(br(x[c]) - br(x.p_nv)); l = mse(ll(x[c]) - ll(x.p_nv))
        print(f"    {c} - no-vig: Brier {b[0]:+.4f} +- {b[1]:.4f}; logloss {l[0]:+.4f} +- {l[1]:.4f}")


def clv(lg, df, label, since=None):
    L = pd.read_csv(f"{R}/docs/lines/{lg}_lines.csv", dtype={"game_id": str})
    L["fetched_at"] = pd.to_datetime(L.fetched_at, utc=True, format="mixed")
    tips = df[["id", "tip", "act", "date"]].copy(); tips["id"] = tips.id.astype(str)
    tips["tip"] = pd.to_datetime(tips.tip, utc=True)
    L = L.merge(tips.rename(columns={"id": "game_id"}), on="game_id")
    L = L[(L.fetched_at < L.tip) & L.close_spread.notna() & L.model_margin.notna()].sort_values("fetched_at")
    if since: L = L[L.date >= since]
    f = L.groupby("game_id").first(); l = L.groupby("game_id").last()
    s = np.sign(f.model_margin - f.close_spread)
    mv = ((l.close_spread - f.close_spread) * s)[s != 0]
    a = mse(mv)
    r = (np.sign(f.act - f.close_spread) * s)[s != 0]
    u = np.where(r > 0, 100 / 110, np.where(r < 0, -1.0, 0.0))
    print(f"  CLV {label}: line move toward model side, first logged -> last pre-tip: {a[0]:+.3f} +- {a[1]:.3f} pts (n={a[2]}); "
          f"model side at first line {(r>0).sum()}-{(r<0).sum()}-{(r==0).sum()} ROI {u.mean()*100:+.1f}% +- {u.std(ddof=1)/math.sqrt(max(len(u),2))*100:.1f}")
    # also with the model number at the LAST read (what the board said nearest tip) vs close? no: that is the close itself.


for lg in ["nba", "cbb"]:
    df = load(lg)
    block(df, lg, "ALL 2026-27 archived")
    block(df[df.date < "2026-12-03"], lg, "before Dec 3")
    block(df[df.date >= "2026-12-03"], lg, "Dec 3+")
    if lg == "nba":
        block(df[df.date >= "2026-12-06"], lg, "Dec 6+ (market ratings on all day)")
        x = df[df.date >= "2026-12-03"]
        print("  win_prob_from Dec 3+:", x.win_prob_from.value_counts(dropna=False).to_dict() if "win_prob_from" in x else None)
    clv(lg, df, "all")
    clv(lg, df, "Dec 3+", "2026-12-03")
