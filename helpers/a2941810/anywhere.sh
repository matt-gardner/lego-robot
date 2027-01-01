#!/bin/bash
# After a night: the 60 grasps of ways-a with other weights, first from rest (rest-TAG), then from poses like Matt's (any-TAG), carried out 0.5 s at a time as on the page. The starts are prepared already on rl-15-train.
# For any-TAG the player moves the arm to its pose first, then the model begins (rollouts.py, moves). The first try (Dec 31 09:20Z) put the pose into the start itself; the server refused all 60, as an offset needs 0.5 s of recording before it.
# usage, with a free GPU: anywhere.sh SERVER WEIGHTS TAG     e.g. anywhere.sh rl-15-train night-3/weights-3300-mean n3
cd "$(dirname "$0")"; . ./env.sh; P="$LEGO_PLANNER/other-commands"
unset ROWS THROUGH SEED STARTS NAME AHEAD KEEP EACH HEAD
export RECORDINGS="$P/rl-starts-1/data" SLOTS=24 WORKERS=4 MOST=16 LIMIT=34
for K in ${KINDS:-rest any}; do
  R=$K-$3; mkdir -p "$P/$R"; F=ways-a; [ $K = any ] && F=ways-d; [ -e "$P/$R/STARTS.json" ] || cp "$P/$F/STARTS.json" "$P/$R/STARTS.json"
  rm -f rollouts_over; bash play_round.sh $R $1 $2 20 2>&1 | grep -v -e objc -e jitc; $PY -W ignore ways_result.py ways-a $R
done; say "REST AND ANYWHERE OVER"
