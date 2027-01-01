#!/bin/bash
# The base of the DAgger rounds: the winner's corrections plus 21f1f7ff's heap hands (A displaced, D straight above and right already, C blocked), each a newest set of its own.
# Only after 21f1f7ff's "final". Files only, one process, ~4 min. Starts nothing. usage: build_base.sh
set -euo pipefail
cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
N=dagger-base; B=round-4-B-without-faulty; D="$LEGO_ROOT/data/corrections"; R="$LEGO_PLANNER/results/displaced-20261227"; H=grasp-heap-hands-20261227
for f in frames.json kinds.json leave-out.txt; do [ -e "$R/$f" ] || { echo "missing: $f"; exit 1; }; done
[ -d "$LEGO_PLANNER/corrections/$H/trajectories" ] || { echo "missing: $H"; exit 1; }
say "set $N"; [ -e "$D/$N/sft/CURRENT.json" ] || "$PY" -W ignore extend_set5.py "$N" "$B" "corrections/$H" --kinds "$R/kinds.json" --drop "$R/leave-out.txt" --weights "$H-A=1.5" "$H-D=0.9" "$H-C=0.6"
[ -e "blind-$N/heldout.json" ] || "$PY" merge_seen.py "$N" "$R/frames.json"
say "table"; ls "$D/$N"/sft/indexes/*-v1.json > /dev/null 2>&1 || "$PY" -W ignore extend_table.py "$N" "$B"
say "BASE READY"
