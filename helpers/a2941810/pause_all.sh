#!/bin/bash
# One pause of loop-1 (saves, ends), everything that needs the GPU for itself, then the loop again. usage: pause_all.sh SERVER ENGINE_SHA256     then start loop_c.sh as its own job when it says PAUSE OVER
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/loop-1"; w=c-1/weights-492-mean
export LEGO_ROOT LEGO_PLANNER CODES PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:."; quiet() { grep --line-buffered -v -e objc -e jitc -e WARN -e Reduc -e "Loading w"; }
say "PAUSE asked"; touch "$O/END" "$O/STOP"
for i in $(seq 120); do pgrep -f "^[^ ]*/venv/bin/python .*loop.py " > /dev/null || break; sleep 5; done
pgrep -f "^[^ ]*/venv/bin/python .*loop.py " > /dev/null && { say "still running, nothing done"; exit 1; }
say "SPLIT OF A DECISION"; "$PY" -W ignore split_decide.py $w "$(ls -S mine-mine-stand-mass-*.pkl | head -1)" 2>&1 | quiet
say "PLANS OUT"; "$PY" -W ignore plans_out.py $w plans-c1.jsonl mine-mine-fresh-stand-[12].pkl mine-mine-stand-mass-[78].pkl 2>&1 | quiet
ls probe-where/visible-*.npz > /dev/null 2>&1 && { say "VISIBLE MASK"; "$PY" -W ignore probe_mask.py visible $w 20 2>&1 | quiet; }
say "PAUSE OVER"
