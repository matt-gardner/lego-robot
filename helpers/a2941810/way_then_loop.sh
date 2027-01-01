#!/bin/bash
# After drain_restart.sh stopped the trainer: the GPU test of the way down, then the loop again in this same job. usage: way_then_loop.sh SERVER ENGINE_SHA256
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/loop-1"
export LEGO_ROOT LEGO_PLANNER CODES PYTORCH_ENABLE_MPS_FALLBACK=0; quiet() { grep --line-buffered -v -e objc -e jitc -e WARN -e Reduc -e "Loading w"; }
pgrep -f "/venv/bin/python (-W ignore )?loop.py " > /dev/null && { say "still running, nothing done"; exit 1; }
( export PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:."; for w in night-3/weights-3280-mean c-1/weights-492-mean; do "$PY" -W ignore way_down.py ask $w 2>&1 | quiet; done; "$PY" way_down.py compare night-3/weights-3280-mean c-1/weights-492-mean 2>&1 | quiet )
rm -f "$O/DRAIN" "$O/END" "$O/STOP"; say "LOOP AGAIN"
exec bash loop_c.sh loop-1 c-1/weights-492-mean "2027-01-01 05:30" "$1" "$2"
