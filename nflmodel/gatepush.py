"""Phone push when a football release gate opens or shuts, and one status line per gate for the
Weekly digest (second review F21, Dec 30, 2026). Information only: it reads the state each build
already writes into data.json and decides nothing. The rules themselves are in sheet.py.

  price_rule   college price bets (H-D3)                  meta.price_rule
  opener_rule  NFL opener spreads and totals (I1)         meta.opener_rule, judged per market
  deriv_rule   team totals and first halves, both boards  meta.deriv_rule
  muted_tiers  the 2-SE guard that takes the stake off a kind of bet losing to the close (sheet.clv_guard)

    python -m nflmodel.gatepush --league nfl --before OLD.json --push FILE
        writes the message (first line is its title); writes nothing when no gate changed
    python -m nflmodel.gatepush --status
        prints one line per gate, both boards, from the built data.json files

Standard library only, except `staked_since` (pandas), which says so when it can't run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
PATHS = {"nfl": _ROOT / "docs" / "data.json", "cfb": _ROOT / "docs" / "cfb" / "data.json"}
NAMES = {"nfl": "NFL", "cfb": "College"}
TIERS = {"price": "price bets", "price_cons": "price bets against the consensus", "opener": "opener bets", "wind": "wind bets", "model": "model bets"}
# A released opener total has no stake size yet (CONVENTIONS.md, I1): opening its gate stakes nothing.
NO_SIZE = "opener totals"
# Ryan's reversal condition for the gates (F22, Dec 30, 2026): the bets staked after a gate opens average a
# CLV below zero over REVIEW_N graded bets. Held bets are logged at stake 0, so a staked one means an open gate.
REVIEW_FROM, REVIEW_N = "2026-12-31", 50


def gates(data: dict) -> dict[str, dict]:
    """{gate name: {state, n, clv, se, z, n_min}} for every release rule this board carries."""
    m = data.get("meta") or {}
    out = {}
    if m.get("price_rule"):
        out["price bets"] = m["price_rule"]
    o = m.get("opener_rule") or {}
    for mk, name in (("Spread", "opener spreads"), ("Total", NO_SIZE)):
        if o.get(mk):
            out[name] = {"z": o.get("z"), "n_min": o.get("n_min"), **o[mk]}
    if m.get("deriv_rule"):
        out["team totals and first halves"] = m["deriv_rule"]
    return {k: v for k, v in out.items() if v.get("state") in ("staked", "tracked")}


def _pct(v: float) -> str:
    return f"{100 * v:+.1f}%"


def _figure(s: dict) -> str:
    n = int(s.get("n") or 0)
    if not n or s.get("clv") is None:
        return "no graded bets with a closing line value"
    se = f" ± {100 * s['se']:.1f}%" if s.get("se") is not None else ""
    return f"closing line value {_pct(s['clv'])}{se} on {n} graded bet{'' if n == 1 else 's'}"


def _to_go(s: dict) -> str:
    """What a held gate still needs. The average it needs moves with the error, so it is today's figure."""
    n, need = int(s.get("n") or 0), int(s.get("n_min") or 0)
    parts = []
    if n < need:
        parts.append(f"{need - n} more graded bets")
    if s.get("se") is not None:
        parts.append(f"an average above {_pct((s.get('z') or 1) * s['se'])}")
    return "needs " + " and ".join(parts) if parts else "needs a readable record"


def _rule(s: dict) -> str:
    z = s.get("z") or 1
    return f"above zero by more than {z:g} standard error{'' if z == 1 else 's'} on {int(s.get('n_min') or 0)}+ graded bets"


def changes(before: dict, after: dict) -> list[tuple[str, str]]:
    """(headline, detail) per gate whose state differs between two boards. A gate only one of the
    boards carries (a rule just added or retired) is not a change of state."""
    old, new, out = gates(before), gates(after), []
    for name, s in new.items():
        if name not in old or old[name]["state"] == s["state"]:
            continue
        if s["state"] == "staked":
            nxt = ("They still carry no stake: no stake size has been approved for them. Ask for a sizing plan if you want one."
                   if name == NO_SIZE else "They can carry a stake again from this build.")
            out.append((f"{name} gate opened", f"{_figure(s)}. The rule: {_rule(s)}. {nxt} It can shut again at any build."))
        elif not int(s.get("n") or 0) and int(old[name].get("n") or 0):
            out.append((f"{name} gate shut", "The bet record couldn't be read, so they are held at no stake until it can. This is a fault, not a result."))
        else:
            out.append((f"{name} gate shut", f"{_figure(s)}. The rule: {_rule(s)}. They are tracked at no stake from this build."))
    a, b = ((d.get("meta") or {}).get("muted_tiers") for d in (before, after))
    if a is not None and b is not None:
        for t in sorted(set(b) - set(a)):
            out.append((f"{TIERS.get(t, t)} stake turned off", f"They are losing to the close by more than 2 standard errors: {b[t]}."))
        for t in sorted(set(a) - set(b)):
            out.append((f"{TIERS.get(t, t)} stake guard lifted", "They are no longer losing to the close by more than 2 standard errors. A release gate can still hold them."))
    return out


def message(ch: list[tuple[str, str]], league: str) -> str:
    """The push: its title on the first line, or "" when no gate changed."""
    if not ch:
        return ""
    title = f"{NAMES[league]}: {ch[0][0]}" if len(ch) == 1 else f"{NAMES[league]}: {len(ch)} stake gates changed"
    lines = [title, ""]
    for head, detail in ch:
        lines += ([head[0].upper() + head[1:]] if len(ch) > 1 else []) + [detail[0].upper() + detail[1:], ""]
    return "\n".join(lines + ["Bets you've already placed aren't affected."]) + "\n"


def status(data: dict, league: str) -> list[str]:
    out = []
    for name, s in gates(data).items():
        state = "open" if s["state"] == "staked" else "held at no stake"
        out.append(f"{NAMES[league]} {name}: {state}, {_figure(s)}" + ("" if s["state"] == "staked" else f"; {_to_go(s)}"))
    out += [f"{NAMES[league]} {TIERS.get(t, t)}: stake turned off, {why}" for t, why in sorted(((data.get("meta") or {}).get("muted_tiers") or {}).items())]
    return out


def staked_since(league: str, data_dir: Path | None = None) -> dict[str, dict]:
    """{gate: {n, clv, se}} for the graded bets each gate has let carry a stake since REVIEW_FROM."""
    import pandas as pd
    from . import bowls, ledger as LG, sheet as S
    d = data_dir or (_ROOT / "data" if league == "nfl" else _ROOT / "data" / "cfb")
    led, res = LG.one_bet(pd.read_csv(d / "ledger.csv", dtype=str)), pd.read_csv(d / "ledger_results.csv", dtype=str)
    x = bowls.drop_bowls(led.merge(res[["row_id", "clv"]], on="row_id"))
    x = x[LG.mine_mask(x) & (x["flagged_at"] >= REVIEW_FROM) & (pd.to_numeric(x["stake"], errors="coerce") > 0)]
    x = x.assign(clv=pd.to_numeric(x["clv"], errors="coerce")).dropna(subset=["clv"])
    price = (x["tier"] == "price") & (x["anchor"].astype(str).str.lower() == "pinnacle")
    deriv, op = x["market"].isin(S.DERIV_MARKETS), x["tier"] == "opener"
    masks = {"team totals and first halves": price & deriv}
    masks.update({"opener spreads": op & (x["market"] == "Spread"), NO_SIZE: op & (x["market"] == "Total")} if league == "nfl"
                 else {"price bets": price})       # the college price gate reads every market, as H-D3 does
    return {k: s for k, m in masks.items() if (s := S._clv_stat(x[m]))["n"]}


def review(league: str, data_dir: Path | None = None) -> list[str]:
    """One line per gate that has staked bets since F22, saying when the rule goes back to Ryan."""
    try:
        got = staked_since(league, data_dir)
    except Exception as exc:
        return [f"{NAMES[league]}: the bets staked since a gate opened couldn't be counted ({type(exc).__name__}: {exc})"]
    return [f"{NAMES[league]} {k}, staked since the gate opened: {_figure(s)}"
            + (". NEEDS RYAN: below zero on 50 or more, his condition for looking at the rule again (F22)" if s["n"] >= REVIEW_N and s["clv"] < 0 else "")
            for k, s in got.items()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--league", choices=("nfl", "cfb"))
    ap.add_argument("--before", type=Path)
    ap.add_argument("--after", type=Path)
    ap.add_argument("--push", type=Path)
    a = ap.parse_args(argv)
    if a.status:
        for lg, p in PATHS.items():
            print("\n".join(status(json.loads(p.read_text()), lg) + review(lg)))
        return 0
    if not (a.league and a.before and a.push):
        ap.error("--league, --before and --push are needed without --status")
    if not a.before.exists():
        print("no earlier board to compare with")
        return 0
    text = message(changes(json.loads(a.before.read_text()), json.loads((a.after or PATHS[a.league]).read_text())), a.league)
    if text:
        a.push.write_text(text)
    print(text or "no release gate changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
