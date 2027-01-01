#!/bin/bash
# The same base with 05e6eddd's 406 endings (same picture, goal elsewhere), for R1 in case the probe says that the plan follows the goal too little. Files only. usage: build_base_endings.sh
set -euo pipefail
cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
N=dagger-base-endings; B=dagger-base; D="$LEGO_ROOT/data/corrections"
say "set $N"; [ -e "$D/$N/sft/CURRENT.json" ] || "$PY" -W ignore extend_set5.py "$N" "$B" other-commands/round-3-addition-place-endings
[ -e "blind-$N/heldout.json" ] || BEFORE="blind-$B/corrections.json" "$PY" merge_seen.py "$N"
say "table"; ls "$D/$N"/sft/indexes/*-v1.json > /dev/null 2>&1 || "$PY" -W ignore extend_table.py "$N" "$B"
say "ENDINGS BASE READY"
