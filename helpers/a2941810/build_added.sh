#!/bin/bash
# The winner's corrections plus new sets, checked, with no-roll lists and table; then stages the run. Stops at the first error.
# usage: build_added.sh RUN SET "NEW-SET ..." "SEEN.json ..." [SET=WEIGHT ...]      new sets as paths below the planner's folder. For N3: CODE_NAME=code-endings RESERVED=<name of the endings set>
set -euo pipefail
cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=$1; N=$2; read -ra NEW <<< "$3"; read -ra SEEN <<< "$4"; shift 4; D="$LEGO_ROOT/data/corrections"
for s in "${NEW[@]}"; do [ -d "$LEGO_PLANNER/$s/trajectories" ] || { echo "missing: $s"; exit 1; }; done
[ -e "$D/$N/sft/CURRENT.json" ] || nice -n 19 "$PY" -W ignore extend_set5.py "$N" round-4-B-without-faulty "${NEW[@]}" ${KINDS:+--kinds "$KINDS"} ${DROP:+--drop "$DROP"} --weights "$@"
[ -e "blind-$N/heldout.json" ] || "$PY" merge_seen.py "$N" ${SEEN[@]+"${SEEN[@]}"}
date -u +"%T table"; nice -n 19 "$PY" -W ignore -c "
import os, sys
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
from pathlib import Path
from so101.sft_view import SftView, current
from so101.control_model.view_rows import view_table
s = Path(os.environ['LEGO_ROOT']) / 'data/corrections/$N/sft'
print(len(view_table(SftView(s / 'revisions' / current(s)))['segments']), 'segments')"
PARENT=clean-corrections bash run_next.sh stage "$R" "$LEGO_ROOT/data/sft-audited-20261226" "blind-$N" "$N" | cut -c1-330
date -u +"%T STAGED $R"
