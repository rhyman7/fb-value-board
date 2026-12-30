"""Blind replay: the leak tests. Compares pick files only; reads no result."""
import hashlib, sys
import blind_replay_lib as B  # noqa: F401
from blind_replay_lib import WORK, SEASONS, pd
D = WORK / "picks"; h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
bad = 0
for lg, ss in SEASONS.items():
    for s in ss:
        r = [h(D / f"{lg}_{s}_real{x}") == h(D / f"{lg}_{s}_{m}{x}") for m in ("scramble", "delete") for x in (".csv", "_numbers.csv")]
        two = [h(D / f"{lg}_{s}_real{x}") == h(D / f"{lg}_{s}_real_run2{x}") for x in (".csv", "_numbers.csv")] if (D / f"{lg}_{s}_real_run2.csv").exists() else ["-", "-"]
        bad += sum(not v for v in r + two)
        print(lg, s, "scramble picks/numbers same", r[:2], "delete same", r[2:], "second run same", two)
for lg in SEASONS:
    a, b, c = (pd.read_csv(D / f"{lg}_2023_{m}.csv") for m in ("real", "leak", "leakscramble"))
    k = ["pff", "filter", "variant", "track", "game_id", "market", "side"]
    n = lambda x, y: len(set(map(tuple, x[k].values)) ^ set(map(tuple, y[k].values)))
    print("control", lg, "2023: picks that change with the leak", n(a, b), "of", len(a), "| scramble test under the leak, picks changed", n(b, c))
    bad += n(a, b) == 0 or n(b, c) == 0
print("ALL PASS" if not bad else f"FAIL {bad}")
