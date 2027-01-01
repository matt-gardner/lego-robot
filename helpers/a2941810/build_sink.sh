#!/bin/bash
# The new answers to hovering moments of dagger-3, 5, 6, 7 (21f1f7ff) as one set. CPU, ~1.4 GB, ~3 minutes.      -> round-sink, blind-round-sink
set -euo pipefail; cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P="$LEGO_PLANNER"; F=(); U=(); J=()
for n in 3 5 6 7; do [ -e "$P/results/dagger-$n-sink/CLOSED" ] || { say "not closed: $n"; exit 1; }; F+=("other-commands/dagger-$n/before-lift-sink"); U+=("$P/results/dagger-$n-sink/use.txt"); J+=("$P/results/dagger-$n-sink/frames.json"); done
nice -n 19 "$PY" -W ignore extend_set5.py round-sink round-4-B-without-faulty "${F[@]}" --only "${U[@]}" --name sink
nice -n 19 "$PY" -W ignore merge_seen_winner.py round-sink "${J[@]}"
nice -n 19 "$PY" -W ignore extend_table.py round-sink round-4-B-without-faulty; say "SET READY sink"
