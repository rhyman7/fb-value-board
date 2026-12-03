"""Fetch The Prediction Tracker's outside computer predictions (college football; the NFL too).

Used for the pre-set test in the Project doc claude/plan-cfb-outside-ratings-test-2026-11-20.md (step 0: the data)
and for grading public systems against our own closing lines
(claude/public-model-records-vs-close-evidence-2026-12-03.md).

Source: The Prediction Tracker (thepredictiontracker.com). Its season archive has one file per
season with every tracked system's predicted margin for every game, recorded before kickoff,
plus the opening and midweek lines. It is the only free point-in-time source found; season-final
ratings from the college data feed would leak the future. The site says its predictions are for
research and informational use: fine for a test, on the January data-rights list before any
product uses them.

What this writes, all under data/<league>/outside/ (data/cfb/outside/ or data/nfl/outside/):
  ncaa<season>.csv        college: the season file exactly as served (2015 on by default)
  nfl<season>.csv         NFL: the season file exactly as served (1999 on by default). The NFL
                          archive page also lists a separate totals archive below the spreads one;
                          only the spreads files are fetched.
  live/<YYYY-MM-DD>.csv   this week's predictions file as served today. Saved so the archive can
                          later be checked against it: were predictions revised after the games?
  manifest.json           per file: where it came from, when, size, sha256, rows, column names

Nothing here touches the model, the boards or any scheduled task. Run by hand through the
"Outside ratings" Action (it needs the open internet). Polite: robots.txt is honoured, one
request at a time with a pause, about 15 requests in all.

    python experiments/fetch_outside_ratings.py              # college, 2015 on, plus the live file
    python experiments/fetch_outside_ratings.py --from 2019  # fewer seasons
    python experiments/fetch_outside_ratings.py --no-live
    python experiments/fetch_outside_ratings.py --league nfl # NFL, 1999 on, plus the live file
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
import urllib.robotparser
from pathlib import Path
from urllib.parse import urljoin

BASE = "https://www.thepredictiontracker.com/"
DATA = Path(__file__).resolve().parents[1] / "data"
# per league: archive page, this week's pages, output folder, file prefix, default first season, and
# the heading after which the archive page lists something other than the spreads files (or None)
LEAGUES = {
    "cfb": {"archive": BASE + "ncaaarchive.html", "live": [BASE + "predncaa.html", BASE + "predncaa.php"],
            "out": DATA / "cfb" / "outside", "prefix": "ncaa", "first": 2015, "stop": None},
    "nfl": {"archive": BASE + "nflarchive.html", "live": [BASE + "prednfl.html", BASE + "prednfl.php"],
            "out": DATA / "nfl" / "outside", "prefix": "nfl", "first": 1999, "stop": "Totals Archive"},
}
ARCHIVE = LEAGUES["cfb"]["archive"]
LIVE_PAGES = LEAGUES["cfb"]["live"]
OUT = LEAGUES["cfb"]["out"]
UA = "fb-value-board research fetch (github.com/rhyman7/fb-value-board)"
PAUSE = 2.0
FIRST_SEASON = LEAGUES["cfb"]["first"]   # kept for older callers

_HREF = re.compile(r"""href\s*=\s*["']?([^"'\s>]+\.csv)""", re.I)
_SEASON_LINK = re.compile(r"""(20\d\d|19\d\d)\s*Season\s*:?\s*(?:<[^>]*>\s*)*?<a\b[^>]*?href\s*=\s*["']?([^"'\s>]+)""", re.I)


def parse_archive(html: str, base: str = ARCHIVE, stop: str | None = None) -> dict[int, str]:
    """{season: absolute file URL} from the archive page. The page lists '<year> Season: <link>';
    if that wording changes, fall back to any .csv link with a four-digit year in its name.
    `stop`: ignore everything from this heading on (the NFL page lists a totals archive after the
    spreads one, with the same '<year> Season' wording)."""
    if stop:
        i = html.lower().find(stop.lower())
        if i >= 0:
            html = html[:i]
    out: dict[int, str] = {}
    for year, href in _SEASON_LINK.findall(html):
        if href.lower().endswith(".csv"):
            out.setdefault(int(year), urljoin(base, href))
    if not out:
        for href in _HREF.findall(html):
            m = re.search(r"(19|20)\d\d", href.rsplit("/", 1)[-1])
            if m:
                out.setdefault(int(m.group(0)), urljoin(base, href))
    return out


def parse_live(html: str, base: str) -> str | None:
    """The 'comma separated file' link on this week's predictions page."""
    for href in _HREF.findall(html):
        return urljoin(base, href)
    return None


def looks_like_csv(text: str) -> bool:
    """A real predictions file: a comma-separated header naming the home team, and data rows.
    Guards against saving an error page."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 5 or "<html" in text[:2000].lower():
        return False
    head = lines[0].lower()
    return head.count(",") >= 5 and "home" in head


def describe(text: str) -> dict:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return {"rows": max(len(lines) - 1, 0),
            "columns": [c.strip().strip('"') for c in lines[0].split(",")] if lines else []}


class Fetcher:
    """Standard library only (like the repo's other fetch scripts), so the Action needs no
    package beyond requirements.txt."""

    def __init__(self):
        self.robots = urllib.robotparser.RobotFileParser()
        self.robots_ok = False
        self._last = 0.0

    def load_robots(self) -> None:
        status, body = self._open(BASE + "robots.txt", 30)
        if status == 200:
            self.robots.parse(body.decode("latin-1").splitlines())
            self.robots_ok = True
        elif status in (401, 403):      # a refusal is treated as "not allowed", as robots.txt rules say
            print(f"robots.txt answered HTTP {status}; stopping", file=sys.stderr)
        elif status is not None and 400 <= status < 500:   # no robots.txt: nothing is disallowed
            self.robots.parse([])
            self.robots_ok = True
        else:
            print(f"robots.txt could not be read ({body.decode('latin-1', 'replace') or status}); stopping", file=sys.stderr)

    @staticmethod
    def _open(url: str, timeout: int) -> tuple[int | None, bytes]:
        """(HTTP status, body); (None, the error text) when the site could not be reached."""
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, b""
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return None, str(e).encode("latin-1", "replace")

    def get(self, url: str) -> str | None:
        if not self.robots_ok or not self.robots.can_fetch(UA, url):
            print(f"  not allowed by robots.txt: {url}")
            return None
        wait = PAUSE - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        status, body = self._open(url, 60)
        if status is None:
            print(f"  failed: {url} ({body.decode('latin-1', 'replace')})")
            return None
        if status != 200:
            print(f"  HTTP {status}: {url}")
            return None
        return body.decode("latin-1")   # one byte per character, so save() writes the same bytes back


def save(path: Path, text: str, url: str, manifest: dict, key: str, out: Path = OUT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = text.encode("latin-1")
    path.write_bytes(raw)
    manifest[key] = {"url": url, "file": str(path.relative_to(out)), "bytes": len(raw),
                     "sha256": hashlib.sha256(raw).hexdigest(),
                     "fetched_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     **describe(text)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--league", choices=sorted(LEAGUES), default="cfb", help="which archive (default cfb)")
    ap.add_argument("--from", dest="first", type=int, default=None, help="first season to fetch (default: per league)")
    ap.add_argument("--no-live", action="store_true", help="skip this week's live file")
    a = ap.parse_args(argv)
    L = LEAGUES[a.league]
    first = a.first if a.first else L["first"]
    out_dir = L["out"]

    mpath = out_dir / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    f = Fetcher()
    f.load_robots()
    if not f.robots_ok:
        return 2

    got, missed = [], []
    html = f.get(L["archive"])
    links = parse_archive(html, L["archive"], L["stop"]) if html else {}
    if not links:
        print("No season files found on the archive page (page unreachable or its layout changed).")
    for season in sorted(s for s in links if s >= first):
        text = f.get(links[season])
        if text and looks_like_csv(text):
            save(out_dir / f"{L['prefix']}{season}.csv", text, links[season], manifest, f"season_{season}", out_dir)
            got.append(season)
            print(f"  {season}: {manifest[f'season_{season}']['rows']} rows, "
                  f"{len(manifest[f'season_{season}']['columns'])} columns")
        else:
            missed.append(season)
            print(f"  {season}: not saved (missing or not a predictions file)")

    live = None
    if not a.no_live:
        for page in L["live"]:
            html = f.get(page)
            url = parse_live(html, page) if html else None
            if not url:
                continue
            text = f.get(url)
            if text and looks_like_csv(text):
                today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
                save(out_dir / "live" / f"{today}.csv", text, url, manifest, f"live_{today}", out_dir)
                live = today
                print(f"  live file saved for {today}: {manifest[f'live_{today}']['rows']} rows")
                break
        if live is None:
            print("  live file: not saved")

    if got or live:
        out_dir.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"Seasons saved: {got or 'none'}. Not saved: {missed or 'none'}. Live file: {live or 'no'}.")
    return 0 if got else 1


if __name__ == "__main__":
    sys.exit(main())
