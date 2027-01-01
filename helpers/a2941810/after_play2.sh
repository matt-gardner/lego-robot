#!/bin/bash
# R2: waits for the play and both correctors, builds with the winner's draw (build_swap.sh) without the "held up" corrections, waits for the coordinator's yes to the diff (file R2-OK), trains with the closing check and tests. usage: after_play2.sh LATEST-HH:MM
set -euo pipefail
cd "$(dirname "$0")"; . ./env.sh; P="$LEGO_PLANNER"; O=other-commands; END=$(date -j -u -f "%Y-%m-%d %H:%M" "2026-12-27 $1" +%s)
until [ -e "$P/$O/dagger-2/attempts/CLOSED" ]; do sleep 3; done; say "attempts closed: $(cat "$P/$O/dagger-2/attempts/CLOSED")"
F=("$O/dagger-1/before-lift" "$O/dagger-1/places-after-pick" "$O/dagger-1/before-lift-rest"); U="$PWD/use-dagger-1-no-held-up.txt|$P/$O/dagger-1/places-after-pick/use.txt|$PWD/use-dagger-1-rest-no-held-up.txt"; S="$P/results/dagger-1/frames.json|$P/results/dagger-1-rest/frames.json"
until [ -e "$P/results/dagger-2/CLOSED" ] && [ -e "$P/$O/dagger-2/places-after-pick/CLOSED" ] && [ -e "$P/$O/dagger-2/pushes-views/CLOSED" ]; do [ $(date +%s) -ge $END ] && { say "NOT WAITING ANY LONGER"; break; }; sleep 3; done
if [ -e "$P/results/dagger-2/CLOSED" ]; then
  "$PY" - "$P/results/dagger-2" use-dagger-2-no-held-up.txt <<'E'
import json,sys
from collections import Counter
from pathlib import Path
b=Path(sys.argv[1]); k=json.loads((b/'kinds.json').read_text()); use=[l.split()[0] for l in (b/'use.txt').read_text().splitlines() if l.strip()]
keep=[x for x in use if 'held up' not in k[x]]; Path(sys.argv[2]).write_text('\n'.join(keep)+'\n'); print('before the lift',len(use),'held up, left out',len(use)-len(keep),dict(Counter(k[x] for x in keep)))
E
  F+=("$O/dagger-2/before-lift"); U="$U|$PWD/use-dagger-2-no-held-up.txt"; S="$S|$P/results/dagger-2/frames.json"; else say "MISSING: before the lift"; fi
for part in places-after-pick pushes-views; do if [ -e "$P/$O/dagger-2/$part/CLOSED" ]; then [ -s "$P/$O/dagger-2/$part/use.txt" ] && { F+=("$O/dagger-2/$part"); U="$U|$( [ $part = pushes-views ] && echo "$PWD/use-dagger-2-pushes.txt" || echo "$P/$O/dagger-2/$part/use.txt" )"; }; else say "MISSING: $part"; fi; done
IFS='|' read -ra files <<< "$U"; wc -l "${files[@]}"
bash build_swap.sh dagger-2 clean-corrections round-4-B-without-faulty dagger-1-2 "${F[*]}" "$U" "$S"
say "WAITS FOR R2-OK"; until [ -e R2-OK ]; do sleep 2; done
say "TRAINING BEGINS"; export CODE_NAME=code-closing CLOSING=1
bash closing_watch.sh dagger-2 14533 14683 > closing-watch-dagger-2.log 2>&1 & 
bash slot.sh dagger-2 dagger2
