#!/bin/bash
# The rest of the build of push-2, as soon as the frames of seeing of its grasps are there (until 08:40Z). The set itself stands since 08:05Z. CPU.
cd "$(dirname "$0")"; . ./env.sh; F="$LEGO_PLANNER/results/push-goal/frames-push-2.json"; N=round-push-2; LAST=$(date -j -u -f "%Y-%m-%d %H:%M:%S" "$(date -u +%F) 09:15:00" +%s)
until [ -s "$F" ] && jq -e . "$F" > /dev/null 2>&1; do [ $(date +%s) -ge $LAST ] && { say "NO FRAMES: the grasps stay out"; exit 1; }; sleep 3; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; set -e
{ nice -n 19 $PY -W ignore merge_seen_winner.py $N "$F"; nice -n 19 $PY -W ignore extend_table.py $N round-4-B-without-faulty; jq -cn --arg f "$LEGO_PLANNER/other-commands/push-goals-2/groups.json" '[$f]' > push-groups-push-2.json; say "PUSH SET READY push-2"; } 2>&1 | grep -v -e objc -e jitc | tee -a build-push-2.log
