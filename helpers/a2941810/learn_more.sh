#!/bin/bash
# The long test: can it be learnt at all, with training settings only (coordinator, 08:52Z)? Stored picture features, one noise and noise level a scene, mostly near pure noise, the roll five times. usage: learn_long.sh UNTIL-HH:MM(UTC) RATE
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh
gpu_busy && { say "GPU busy"; exit 1; }; pgrep -f "learn_lie.py" > /dev/null && { say "the other one still runs"; exit 1; }; [ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }; rm -f lie_stop
$PY cool.py heat-learn.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT; say "LONG RUN BEGINS"
PYTHONUNBUFFERED=1 MORE=1 HARD=1 CACHE=1 KEEP=$W/learn-lie-more.pt UNTIL=$1 STEPS=100000 EVERY=500 MICRO=${MICRO:-8} $PY -W ignore learn_lie.py learn-lie.jsonl more=$2,path 2>&1
say "LONG RUN DONE"
