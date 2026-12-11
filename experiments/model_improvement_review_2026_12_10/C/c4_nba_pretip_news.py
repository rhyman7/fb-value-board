"""C4: NBA late injury news vs the market, from the pre-tip loop's log. Read-only.
bb-value-board docs/lines/nba_pretip.csv (each 30-min pre-tip read: out list hash, model margin, model move, line read)
and docs/lines/nba_lines.csv (close_spread, home terms as stored). For each game where the out list changed between
two pre-tip reads: the model's move at the change, the line at the read before the change, at the change read, and the
last line before tip. 'Already priced' = share of the line's (change-read -> close) + (before -> change-read) move done by
the change read. Sign: model_margin and line are compared on the file's own convention (checked below)."""
import os, numpy as np, pandas as pd
B = os.environ.get("REVIEW_REPOS", "/home/claude") + "/bb-value-board/docs/lines/"
p = pd.read_csv(B + "nba_pretip.csv").sort_values(["game_id", "fetched_at"])
L = pd.read_csv(B + "nba_lines.csv").sort_values("fetched_at").groupby("game_id").tail(1).set_index("game_id")
print("sign check: corr(model_margin, -line) on pretip rows with a line:",
      round(np.corrcoef(p.dropna(subset=["line"]).model_margin, -p.dropna(subset=["line"]).line)[0, 1], 3),
      " corr(model_margin, line):", round(np.corrcoef(p.dropna(subset=["line"]).model_margin, p.dropna(subset=["line"]).line)[0, 1], 3))
rows = []
for gid, g in p.groupby("game_id"):
    g = g.reset_index(drop=True)
    ch = g.index[(g.out_hash != g.out_hash.shift()) & (g.index > 0)]
    for i in ch:
        prev, cur = g.loc[i - 1], g.loc[i]
        last_line = g.line.dropna().iloc[-1] if g.line.notna().any() else np.nan
        rows.append(dict(game=gid, min_to_tip=cur.minutes_to_tip, model_move=cur.model_margin - prev.model_margin,
                         line_before=prev.line, line_at=cur.line, line_last_pretip=last_line,
                         close=L.close_spread.get(gid, np.nan)))
d = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(f"out-list changes between pre-tip reads: {len(d)} in {d.game.nunique()} games (of {p.game_id.nunique()} games logged, {p.fetched_at.min()[:10]} to {p.fetched_at.max()[:10]})")
big = d[d.model_move.abs() >= 1.0].copy()
print(f"changes that moved the model >= 1 pt: {len(big)}")
print(big.round(2).to_string(index=False))
