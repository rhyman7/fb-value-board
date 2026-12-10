"""Before-and-after for the NFL backup-carries fix (Dec 10, 2026): build this week's NFL board offline with
or without the car_share floor and save the player rows. Read-only; run from a scratch git worktree,
never the live checkout (pipeline.run writes docs/). Refresh the nflverse caches first.

    PFF_DATA_DIR=<pff-data> python experiments/backup_carries_board_arm.py current|A

Results: Project doc claude/apply-plan-nfl-carries-no-floor-2026-12-10.md.
"""
import inspect
import json
import sys
from pathlib import Path

arm = sys.argv[1]
sys.path.insert(0, ".")
from nflmodel import pipeline, players as PL  # noqa: E402

if arm == "A":
    src = inspect.getsource(PL.raw_projection)
    old = 'floor = 0.0 if (c == "tgt_share" and C.TGT_SHARE_NO_FLOOR) else 0.85'
    assert src.count(old) == 1
    exec(compile(src.replace(old, 'floor = 0.0 if ((c == "tgt_share" and C.TGT_SHARE_NO_FLOOR) or c == "car_share") else 0.85'),
                 PL.__file__, "exec"), PL.__dict__)
out = pipeline.run(refresh=False, with_backtest=False, verbose=False)
Path(f"experiments/out/backup_carries_board_{arm}.json").write_text(json.dumps(out.get("players", {}), default=float))
props = Path("docs/props")
print("saved", arm, len((out.get("players") or {}).get("players", [])))
