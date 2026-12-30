"""Blind replay: sample accounting, the price track's split, the teaser at -130, and the chart. BACKTEST."""
import json
import blind_replay_lib as B
from blind_replay_lib import WORK, SEASONS, np, pd
import blind_replay_grade as G
from nflmodel import bowls, marketbackfill as MB

D = pd.read_csv(WORK / "out" / "graded.csv", dtype={"game_id": str}, parse_dates=["kickoff"])
x = D[(D.pff == "on") & (D["filter"] == "on") & (D.variant == "rule")]
p = x[x.track == "nfl_price_agree"]
for n, z in (("2020-22", p[p.season <= 2022]), ("2023-25", p[p.season >= 2023])):
    s = G.summary(z); print("price", n, s["n"], s["w"], s["l"], s["p"], "ret %.1f%% ± %.1f" % (100 * s["ret"], 100 * s["ret_se"]), "clv %.2f%% ± %.2f" % (100 * s["clv"], 100 * s["clv_se"]))
t = x[x.track == "nfl_wong_teaser"]
v = t.p_win * (100 / 130) - (1 - t.p_win); print("teaser CLV at -130 %.2f%% ± %.2f" % (100 * v.mean(), 100 * G.se(v, t.game_id, t["at"])), "leg close chance", float((t.p_win ** .5).mean()))
for lg in SEASONS:
    L = G.League(lg); g = L.g
    if lg == "cfb":
        g = g[(g.fbs_game == 1) & ~g.index.isin(bowls.bowl_ids())]
    for s in SEASONS[lg]:
        q = g[g.season == s]; q = q[q.result.notna()]; i = q.index
        num = set(pd.read_csv(WORK / "picks" / f"{lg}_{s}_real_numbers.csv", dtype={"game_id": str}).query("pff=='on'").dropna(subset=["model_margin"]).game_id)
        o = np.array([any(b in L.open.get(k, {}) for b in B.RETAIL) for k in i]); po = np.array(["pinnacle" in L.open.get(k, {}) for k in i]); pc = np.array(["pinnacle" in L.close.get(k, {}) for k in i])
        a = q.spread_line.abs(); m = x[(x.league == lg) & (x.season == s)]
        early = (q.week <= 3).to_numpy()
        print(lg, s, "games", len(q), "DK/FD", o.sum(), f"{o.mean():.0%}", "Pin Mon", po.sum(), f"{po.mean():.0%}", "Pin close", pc.sum(), "number", sum(k in num for k in i), "picks", len(m),
              "| avg |close spread| priced %.1f unpriced %.1f" % (a[o].mean(), a[~o].mean() if (~o).any() else np.nan), "home covers, pct: priced %.0f unpriced %.0f" % tuple(100 * np.nanmean(np.where(q.result[k] == q.spread_line[k], np.nan, q.result[k] > q.spread_line[k])) if k.any() else np.nan for k in (o, ~o)),
              "unpriced in weeks 1-3", int((~o & early).sum()), "of", int((~o).sum()))
c = pd.read_csv(WORK / "out" / "combined.csv", parse_dates=["kickoff"]).sort_values(["kickoff", "game_id"], kind="stable").reset_index(drop=True)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
NAMES = {"cfb_total_open": "College totals at the opener", "cfb_spread_open": "College spreads at the opener", "nfl_spread_open": "NFL spreads at the opener", "nfl_wong_teaser": "NFL Wong teasers", "nfl_price_agree": "NFL price, model agrees"}
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#e8ecf6", "axes.labelcolor": "#9ba3b8", "xtick.color": "#9ba3b8", "ytick.color": "#9ba3b8"})
fig = plt.figure(figsize=(12, 7.6), facecolor="#14182e", dpi=150); gs = fig.add_gridspec(2, 5, height_ratios=[2.5, 1], hspace=.42, wspace=.32, left=.075, right=.98, top=.84, bottom=.04)
ax = fig.add_subplot(gs[0, :]); run = np.r_[0, 10 * c.profit.cumsum()]; ex = np.r_[0, 10 * c.clv.fillna(0).cumsum()]
ax.plot(run, color="#81f393", lw=1.6, label=f"What the picks did ({run[-1]:+,.0f})".replace("+", "+$")); ax.fill_between(range(len(run)), run, 0, color="#81f393", alpha=.12)
ax.plot(ex, color="#8fb4ff", lw=1.6, ls="--", label=f"What Pinnacle's closing prices say they were worth (−${abs(ex[-1]):,.0f})"); ax.axhline(0, color="#7b849c", lw=.8, ls=":")
for s, k in c.groupby("season").head(1).season.items():
    ax.axvline(s, color="#28324f", lw=1, ls="--"); ax.text(s + 6, 1.01, f"’{str(k)[2:]}", transform=ax.get_xaxis_transform(), color="#9ba3b8", fontsize=10)
ax.yaxis.set_major_formatter(lambda v, _: f"{'−' if v < 0 else '+' if v > 0 else ''}${abs(v):,.0f}"); ax.set_xticks([]); ax.set_xlim(0, len(run)); ax.legend(frameon=False, loc="upper left", fontsize=11, labelcolor="#e8ecf6")
for a_, (k, n) in zip([fig.add_subplot(gs[1, i]) for i in range(5)], NAMES.items()):
    z = x[x.track == k].sort_values(["kickoff", "game_id"]); r = np.r_[0, 10 * z.profit.cumsum()]; e = np.r_[0, 10 * z.clv.fillna(0).cumsum()]
    a_.plot(r, color="#81f393", lw=1.2); a_.plot(e, color="#8fb4ff", lw=1.1, ls="--"); a_.axhline(0, color="#7b849c", lw=.6, ls=":"); a_.set_xticks([]); a_.tick_params(labelsize=8)
    a_.yaxis.set_major_formatter(lambda v, _: f"{'−' if v < 0 else ''}${abs(v):,.0f}"); a_.set_title(f"{n}\n{len(z)} picks, {'+' if r[-1] >= 0 else '−'}${abs(r[-1]):,.0f}", fontsize=9, color="#e8ecf6", loc="left"); 
for a_ in fig.axes:
    a_.set_facecolor("#14182e"); a_.grid(axis="y", color="#1f2945", lw=.7); a_.set_axisbelow(True); [sp.set_visible(False) for sp in a_.spines.values()]; a_.tick_params(length=0)
fig.text(.075, .945, "Backtest: not live picks", fontsize=19, weight="bold"); fig.text(.075, .905, f"Blind replay of the Picks record rules, 2020-25: {len(c):,} picks at $10 each, in kickoff order (a bet on two tracks counts once)", fontsize=11.5, color="#9ba3b8")
fig.savefig(WORK / "out" / "blind-replay-running-total.png", facecolor=fig.get_facecolor()); print("chart", run[-1], ex[-1], len(c))
