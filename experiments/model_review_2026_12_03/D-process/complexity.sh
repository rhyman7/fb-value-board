#!/bin/bash
# Complexity counts for the review (read-only).
R=${REVIEW_REPOS:-$HOME/rhyman7}
echo "== Model code (python lines, non-blank)"
for d in fb-value-board/nflmodel fb-value-board/cfbmodel bb-value-board/nbamodel bb-value-board/cbbmodel bb-value-board/oddsapi; do
  n=$(find $R/$d -name '*.py' | wc -l); l=$(find $R/$d -name '*.py' -exec cat {} + | grep -cv '^\s*$'); echo "$d: $n files, $l lines"; done
echo "== Experiments"
for d in fb-value-board/experiments bb-value-board/experiments; do
  n=$(find $R/$d -name '*.py' | wc -l); l=$(find $R/$d -name '*.py' -exec cat {} + | grep -cv '^\s*$'); o=$(find $R/$d/out -type f 2>/dev/null | wc -l); echo "$d: $n scripts, $l lines, $o output files"; done
echo "== Tests"
for d in fb-value-board/tests bb-value-board/tests; do n=$(find $R/$d -name 'test_*.py' | wc -l); t=$(grep -h "^def test_\|^    def test_" -r $R/$d | wc -l); echo "$d: $n files, $t test functions"; done
echo "== GitHub Actions workflows (cron-scheduled)"
for r in $R/*/; do n=$(ls $r/.github/workflows/*.yml 2>/dev/null | wc -l); c=$(grep -l "cron:" $r/.github/workflows/*.yml 2>/dev/null | wc -l); cr=$(grep -h "cron:" $r/.github/workflows/*.yml 2>/dev/null | wc -l); echo "$(basename $r): $n workflows, $c with a schedule, $cr cron lines"; done
echo "== Claude scheduled-task instruction files"
ls $R/fb-value-board/scripts/tasks/ 2>/dev/null; ls $R/*/scripts/tasks 2>/dev/null | head
echo "== Module-level UPPER_CASE settings in config files"
for f in fb-value-board/nflmodel/config.py fb-value-board/cfbmodel/config.py bb-value-board/nbamodel/config.py bb-value-board/cbbmodel/config.py; do [ -f $R/$f ] && echo "$f: $(grep -cE '^[A-Z][A-Z0-9_]+ *=' $R/$f) settings, $(grep -cE '^[A-Z][A-Z0-9_]+ *= *(True|False)' $R/$f) on/off flags"; done
echo "== UPPER_CASE module settings across all model packages"
for d in fb-value-board/nflmodel fb-value-board/cfbmodel bb-value-board/nbamodel bb-value-board/cbbmodel; do echo "$d: $(cat $R/$d/*.py | grep -cE '^[A-Z][A-Z0-9_]+ *(:[^=]*)?= ') settings, $(cat $R/$d/*.py | grep -cE '^[A-Z][A-Z0-9_]+ *= *(True|False)\b') True/False flags"; done
echo "== Docs (lines)"
wc -l $R/fb-value-board/*.md $R/bb-value-board/*.md | tail -1
wc -l $R/fb-value-board/*.md $R/bb-value-board/*.md
echo "== data json/param files with fitted constants"
ls $R/fb-value-board/data/*.json $R/fb-value-board/data/cfb/*.json
