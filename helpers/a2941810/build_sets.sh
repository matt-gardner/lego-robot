#!/bin/bash
# The final look-first sets, step by step; stops at the first error, and begins no step after LAST (UTC, HHMM).
set -euo pipefail
cd "$(dirname "$0")"; . ./env.sh
L="$LEGO_PLANNER/results/look-first"; O=ordinary-look-first-20261227; C=round-4-B-look-first
step() { if [ "$(date -u +%H%M)" -ge "${LAST:-0509}" ]; then echo "TOO LATE for: $1"; exit 3; fi; date -u +"%T $1"; shift; nice -n 19 "$@"; }
[ -e "blind-$O/ordinary.json" ] || step "ordinary set and table" "$PY" build_look_first.py "$L/remake" $O
[ -e "blind-$C.json" ] || step "corrections" "$PY" build_look_corrections.py "$L/remake-corrections" round-4-B-without-faulty $C "$L/remake-corrections/same-as-ordinary.json"
step "table of the corrections" "$PY" -c "
import os, sys
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
from pathlib import Path
from so101.sft_view import SftView, current
from so101.control_model.view_rows import view_table
s = Path(os.environ['LEGO_ROOT']) / 'data/corrections/$C/sft'
print(len(view_table(SftView(s / 'revisions' / current(s)))['segments']), 'segments')"
date -u +"%T ALL SETS BUILT"
