"""Retry a download, and stop the board build if a source that has worked this season still fails.

Why (Dec 1, 2026): a passing HTTP 500 on the NFL player box scores let a build carry on. It published
an empty Players table and game numbers without the player-role inputs (raw margins up to 2.7 points
off). Ryan's rule: a stale but correct board beats a fresh one built without an input, so a failed
download now stops the build; nothing is committed, the last board stays live and the Action shows red.

The rule, the same for every guarded source on both football boards:
  - try the download `tries` times, `wait` seconds apart;
  - if every try fails and the source has loaded before this season (its saved copy for the current
    season exists), raise BuildStop;
  - if it has never loaded this season (before the first games, or a source that publishes late), the
    original error goes back to the caller, which carries on without it as it always has.
"""
from __future__ import annotations

import time

TRIES = 3
WAIT = 60       # seconds between tries


class BuildStop(RuntimeError):
    """A source that has worked this season could not be downloaded: stop, keep the last board."""


def guarded(load, what: str, worked_before: bool = True, tries: int | None = None, wait: float | None = None, sleep=None, say=print):
    tries, wait, sleep = tries or TRIES, WAIT if wait is None else wait, sleep or time.sleep
    last = None
    for i in range(1, tries + 1):
        try:
            return load()
        except BuildStop:
            raise
        except Exception as exc:  # noqa: BLE001
            last = exc
            say(f"  {what} download failed, try {i} of {tries} ({exc})")
            if i < tries:
                sleep(wait)
    if worked_before:
        raise BuildStop(f"{what} could not be downloaded after {tries} tries ({last})") from last
    raise last
