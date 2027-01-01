#!/bin/bash
# The fast trainer once in small, on the processor only, within 3d8652f0's limits: 1 process, 2 threads, 5 GB, 15 minutes, 25% free, +300 MB swap, mix_stop.
cd "$(dirname "$0")"; . ./env.sh; rm -f mix_stop; export DRY=1 DEV=cpu THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 STEPS=2 EVERY=5 SCENES=1 WITH_STAY=1 ORDINARY=2 MICRO=2 SCORED=3
swap() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/'; }; FIRST=$(swap); BEGIN=$(date +%s); MOST=0; rm -rf "$LEGO_ROOT/outputs/mix-dry"; rm -f mix-dry.jsonl
for WORK in "features mix-dry cpu" "train mix-dry mix-dry"; do
  say "begins: $WORK"; nice -n 19 "$PY" -W ignore fast_mix2.py $WORK 2>&1 & JOB=$!
  while kill -0 $JOB 2>/dev/null; do sleep 1; GB=$(ps -o rss= -p $JOB | awk '{printf "%d",$1/1e5}'); GB=${GB:-0}; [ "$GB" -gt "$MOST" ] && MOST=$GB; FREE=$(memory_pressure | tail -1 | sed -E 's/.*: ([0-9]+)%.*/\1/'); WHY=
    [ "$GB" -ge ${MOST_GB:-50} ] && WHY="own memory $GB"; [ "$FREE" -lt 25 ] && WHY="free $FREE"; [ "$(swap)" -ge $((FIRST + 300)) ] && WHY=swap; [ $(($(date +%s) - BEGIN)) -gt 420 ] && WHY="15 minutes over"; [ -e mix_stop ] && WHY="stop asked"
    [ -n "$WHY" ] && { say "STOPPED: $WHY"; kill -9 $JOB; exit; }; done; wait $JOB || { say "failed, most memory $MOST tenths of a GB"; exit 1; }
done; say "DRY RUN DONE, most memory $MOST tenths of a GB"
