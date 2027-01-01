#!/bin/bash
# By-heart test, second leg, as soon as the play of the first is over. usage: byheart2.sh
cd "$(dirname "$0")"; . ./env.sh; export PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:."
while pgrep -f "bash anywhere.sh|play_round.sh rest-bh1" > /dev/null || gpu_busy > /dev/null; do sleep 2; done
$PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
export LESSONS=byheart-all.json STEPS=600 EVERY=50 RATE=5e-5
$PY -W ignore byheart.py train byheart-2 night-3/weights-3280-mean 2>&1 | grep --line-buffered -v -e objc -e jitc > byheart-2.log
say "SECOND LEG OVER"
