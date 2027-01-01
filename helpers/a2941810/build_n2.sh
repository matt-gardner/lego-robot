#!/bin/bash
# The sets of N2: look-first, plus the old recordings from first sight on, without those that take the larger turn. Step by step; stops at the first error. Begins no step after LAST (UTC, HHMM).
set -euo pipefail
cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
L="$LEGO_PLANNER/results/look-first"; O=ordinary-look-first-and-stay-20261227; C=round-4-B-look-first-one-side; D="$LEGO_ROOT/data/corrections"
step() { if [ "$(date -u +%H%M)" -ge "${LAST:-1048}" ]; then echo "TOO LATE for: $1"; exit 3; fi; date -u +"%T $1"; shift; nice -n 19 "$@"; }
if [ ! -e "$D/$C" ]; then
  mkdir "$D/$C"; cp -RP "$D/round-4-B-look-first/trajectories" "$D/$C/trajectories"; mkdir -p "$D/$C/sft/revisions"; cp "$D/round-4-B-look-first/sft/CURRENT.json" "$D/$C/sft/"; cp -R "$D/round-4-B-look-first/sft/revisions/." "$D/$C/sft/revisions/"
  "$PY" - "$D/$C/sft" "$L/side-rule/breaks-from-seen-corrections.txt" > side-breaks.txt <<'E'
import json, sys
from pathlib import Path
s = Path(sys.argv[1]); rows = json.loads((s / 'revisions' / json.loads((s / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())['recordings']
print('\n'.join(rows[i]['trajectory'].split('/')[1] for i in (l.split()[0] for l in open(sys.argv[2]) if l.strip()) if i in rows))
E
  step "corrections without the larger turns" "$PY" drop_from_set.py $C side-breaks.txt
fi
[ -e "blind-$O/corrections.json" ] || step "ordinary set and table" "$PY" build_look_mixed.py "$L/remake" $O
step "table of the corrections" "$PY" -c "
import os, sys
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
from pathlib import Path
from so101.sft_view import SftView, current
from so101.control_model.view_rows import view_table
s = Path(os.environ['LEGO_ROOT']) / 'data/corrections/$C/sft'
print(len(view_table(SftView(s / 'revisions' / current(s)))['segments']), 'segments')"
date -u +"%T N2 SETS BUILT"
