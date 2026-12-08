"""Part 13 (Dec 7 rerun): Prop Ladder, Odds API era (games from Nov 29, 2026). Logs: prop-ladder data/plays_log.json
(9-book, main pages), fixed_plays_log.json (Fixed), pin_plays_log.json (Pinnacle). Graded plays; $10 flat at the first
price, no boost (as track.py). Each ROI with SEs clustered three ways: by game, by prop (game|player|stat), and by
player. Calibration of the model chance by band (all graded plays; plays are selected where the chance beats the
price, so a selection bias toward overstatement is expected) and Brier/log loss of the model chance against
(a) the price's implied chance and (b) Pinnacle's no-vig number for the same rung at first sighting (from the Pinnacle
log, same key) on the same plays. CLV vs Pinnacle's close: recomputed from pin_l/pin_p (Pinnacle's last main line
and no-vig P(over) before kickoff), only where the play's line == pin_l. Slices: all; basketball (NBA+NCAAB); NBA;
since Dec 3 (first_seen); DK/FD/Kalshi; the sweet spot.
"""
import os, json, math
import numpy as np, pandas as pd
REPOS = os.environ.get("REVIEW_REPOS", os.path.expanduser("~/rhyman7"))
P = REPOS + "/prop-ladder/data"


def imp(a):
    a = float(a); return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def cl(x, c):
    x = pd.Series(np.asarray(x, float)); c = pd.Series(np.asarray(c)); ok = x.notna(); x, c = x[ok], c[ok]
    n = len(x)
    if n < 2: return (x.mean() if n else np.nan), np.nan, n, c.nunique()
    m = x.mean(); r = (x - m).groupby(c.values).sum(); G = len(r)
    return m, (math.sqrt((r ** 2).sum() * G / (G - 1)) / n if G > 1 else np.nan), n, G


def load(f):
    d = pd.DataFrame(json.load(open(f"{P}/{f}")).values())
    d["first_imp"] = d.first_odds.apply(imp)
    d["prop"] = d.game + "|" + d.pid + "|" + d.stat
    d["k5"] = d.key.str.rsplit("|", n=1).str[0]
    return d


pin_all = load("pin_plays_log.json")
pin_first = pin_all.sort_values("first_seen").drop_duplicates("k5").set_index("k5").first_true


def summ(d, label):
    if not len(d): print(f"  {label}: none"); return
    r = d.profit / 10
    m, s_game, n, Gg = cl(r, d.game); _, s_prop, _, Gp = cl(r, d.prop); _, s_pl, _, Gpl = cl(r, d.pid)
    nb = d[d.result.isin(["win", "loss"])]; y = (nb.result == "win").astype(float)
    bm = cl((nb.first_true - y) ** 2 - (nb.first_imp - y) ** 2, nb.game)
    # Pinnacle's number at first sighting for the same rung
    pz = nb.k5.map(pin_first); okp = pz.notna()
    bp = cl(((nb.first_true - y) ** 2 - (pz - y) ** 2)[okp], nb.game[okp])
    def ll(p): p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    lp = cl((ll(nb.first_true) - ll(pz))[okp], nb.game[okp])
    # CLV vs Pinnacle close
    has = d.pin_l.notna() & (d.pin_l == d.line) if "pin_l" in d else pd.Series(False, index=d.index)
    pc = np.where(d.side == "o", d.pin_p, 1 - d.pin_p)
    clv = pd.Series(pc - d.first_imp, index=d.index)[has]
    c = cl(clv, d.game[has])
    print(f"  {label}: plays {n} (games {Gg}, props {Gp}, players {Gpl}) ROI {m*100:+.1f}% SE game {s_game*100:.1f} / prop {s_prop*100:.1f} / player {s_pl*100:.1f}; "
          f"won {y.mean()*100:.1f}% vs model {nb.first_true.mean()*100:.1f}% vs price {nb.first_imp.mean()*100:.1f}%")
    print(f"      Brier model-price {bm[0]:+.4f} +- {bm[1]:.4f}; model-Pinnacle(same rung, first) Brier {bp[0]:+.4f} +- {bp[1]:.4f}, logloss {lp[0]:+.4f} +- {lp[1]:.4f} (n={bp[2]}); "
          f"CLV vs Pinnacle close {c[0]*100:+.2f} +- {c[1]*100:.2f} pts (n={c[2]}, games {c[3]}, beat {np.mean(clv>0)*100 if len(clv) else float('nan'):.0f}%)")
    return dict(label=label, n=n, roi=m, se_game=s_game, se_prop=s_prop, se_player=s_pl, clv=c[0], clv_se=c[1], clv_n=c[2])


for f, name in [("plays_log.json", "9-book (main pages)"), ("fixed_plays_log.json", "Fixed"), ("pin_plays_log.json", "Pinnacle")]:
    d = load(f) if f != "pin_plays_log.json" else pin_all
    g = d[d.status == "graded"].copy()
    print(f"\n===== {name}: logged {len(d)}, graded {len(g)}, void {int((d.status=='void').sum())}, pending {int((d.status=='pending').sum())}, await {int((d.status=='await').sum())}; starts {g.start.min()}..{g.start.max()}")
    summ(g, "ALL sports")
    bb = g[g.sport.isin(["NBA", "NCAAB"])]
    summ(bb, "basketball (NBA+NCAAB)")
    summ(g[g.sport == "NBA"], "NBA"); summ(g[g.sport == "NCAAB"], "NCAAB")
    summ(bb[bb.first_seen >= "2026-12-03"], "basketball, first seen Dec 3+")
    for b in ["dk", "fd", "ka"]: summ(bb[bb.book == b], f"basketball book {b}")
    ss = g[(g.first_edge >= .03) & (g.first_edge <= .05) & (g.first_odds <= -100) & (g.first_odds >= -499)]
    summ(ss, "SWEET SPOT all sports (edge 3-5%, -100..-499)")
    summ(ss[ss.sport.isin(["NBA", "NCAAB"])], "SWEET SPOT basketball")
    summ(ss[ss.first_seen >= "2026-12-03"], "SWEET SPOT all sports, first seen Dec 3+")
    # calibration bands, basketball and all
    for lab, x in [("all", g), ("basketball", bb)]:
        nb = x[x.result.isin(["win", "loss"])].copy(); nb["y"] = (nb.result == "win").astype(float)
        nb["band"] = (nb.first_true * 10).clip(0, 9.999).astype(int)
        rows = []
        for b, z in nb.groupby("band"):
            m, se, n, G = cl(z.y - z.first_true, z.game)
            rows.append(f"{b*10:>2}-{b*10+10}%: n={n} said {z.first_true.mean()*100:.1f} won {z.y.mean()*100:.1f} gap {m*100:+.1f}+-{se*100:.1f}")
        print(f"  calibration by band ({lab}; gap = won - said, SE by game):\n    " + "\n    ".join(rows))
