#!/bin/bash
# After the reader check: round 2's tasks twice more, the loop's own weights in a clean process and C-1 again: chance, the trainer's way of playing, or the weights? usage: replay_more.sh SERVER
cd "$(dirname "$0")"; . ./env.sh; . ./rl-options.sh
until grep -q "PROBE OVER" paused-work.log; do sleep 5; [ -e THERMAL-STOP ] && exit 1; done
export LEGO_ROOT LEGO_PLANNER CODES PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:." RECORDINGS="$LEGO_PLANNER/other-commands/rl-starts-1/data" OPEN_TABLE_PLAY=1 ENGINE_SHA256=f6164ab7edd425a379d917fa009eeccc39532d7e05b83bc8e81cb709847baf9e
for pair in "loop-1-step41-mean loop41" "c-1/weights-492-mean c1-b"; do set -- "$1" $pair
  say "ROUND 2 AGAIN WITH $2"; WEIGHTS=$2 "$PY" -W ignore replay_round.py "$1" 2 "$PWD/replay-round-2-$3" 2>&1 | grep --line-buffered -v -e objc -e jitc
done; say "ALL REPLAYS OVER"
