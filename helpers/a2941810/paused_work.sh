#!/bin/bash
# While loop-1 is paused: tests of the parallel plays, round 2's tasks once more with C-1, the reader check. usage: paused_work.sh SERVER
cd "$(dirname "$0")"; . ./env.sh; w=c-1/weights-492-mean
say "TEST OF THE PARALLEL PLAYS"; bash test_steady.sh "$1" $w "$(basename "$(ls -Sd loop-live-*.json | tail -1)" .json)" 2>&1 | tee test-steady.log
say "ROUND 2 AGAIN WITH C-1"
( . ./rl-options.sh; export LEGO_ROOT LEGO_PLANNER CODES PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:." WEIGHTS=$w RECORDINGS="$LEGO_PLANNER/other-commands/rl-starts-1/data" OPEN_TABLE_PLAY=1 ENGINE_SHA256=f6164ab7edd425a379d917fa009eeccc39532d7e05b83bc8e81cb709847baf9e
  "$PY" -W ignore replay_round.py "$1" 2 "$PWD/replay-round-2" 2>&1 | grep --line-buffered -v -e objc -e jitc )
say "READER CHECK"; bash why_c1.sh $w probe; say "PROBE OVER"
