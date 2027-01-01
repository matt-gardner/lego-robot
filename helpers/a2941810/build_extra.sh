#!/bin/bash
# Corrections of 21f1f7ff that lie in results/NAME (use.txt, frames.json, CLOSED) with their recordings elsewhere, as a set of their own. CPU, ~1.4 GB, ~3 minutes. usage: build_extra.sh SET RESULTS-NAME FOLDER-BELOW-THE-PLANNER'S      e.g. early7 dagger-7-early other-commands/dagger-7/before-lift-early      -> round-SET
set -euo pipefail; cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P="$LEGO_PLANNER"; S=$1; [ -e "$P/results/$2/CLOSED" ] || { say "not closed: $2"; exit 1; }
nice -n 19 "$PY" -W ignore extend_set5.py "round-$S" round-4-B-without-faulty "$3" --only "$P/results/$2/use.txt" --name "$S"
nice -n 19 "$PY" -W ignore merge_seen_winner.py "round-$S" "$P/results/$2/frames.json"
nice -n 19 "$PY" -W ignore extend_table.py "round-$S" round-4-B-without-faulty; say "SET READY $S"
