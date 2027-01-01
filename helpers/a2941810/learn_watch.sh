#!/bin/bash
# While the loop runs: every 150 steps the corrected learning check on the newest mean (262ce8a1, Jan 1 11:36Z), every 50 minutes the lists for the draw (distance from the robot, hands after an empty closing). Ends with learn-watch-stop. usage: learn_watch.sh FIRST-STEP [EVERY=150]
cd "$(dirname "$0")"; . ./env.sh; . ./rl-options.sh; export LEGO_ROOT LEGO_PLANNER CODES CORRECTIONS OMP_NUM_THREADS=1 PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:."
O="$LEGO_ROOT/outputs"; F="$O/loop-1-fork-390"; AT=$1; EVERY=${2:-150}; LISTS=$(date +%s); rm -f learn-watch-stop; ASKED=921
while [ ! -e learn-watch-stop ]; do sleep 20
  if [ $(($(date +%s) - LISTS)) -gt 3000 ]; then LISTS=$(date +%s); for s in lesson_reach retry_kinds; do nice -n 10 "$PY" -W ignore $s.py 2>&1 | grep "REACH\|RETRY"; done; fi
  N=$(ls -d "$O"/loop-1-live/step-*-mean 2>/dev/null | sed 's/.*step-\([0-9]*\)-mean/\1/' | sort -n | tail -1); [ -n "$N" ] && [ "$N" -ge "$AT" ] && grep -q "step-$N-mean made" follow-loop.log || continue
  cp -Rc "$O/loop-1-live/step-$N-mean" "$F/weights-$N-mean" || continue
  say "LEARNING CHECK of step $N"; "$PY" -W ignore learn_check.py ask "$N" 2>&1 | grep ASKED; ASKED="$ASKED $N"; if [ -n "$RAW" ]; then cp -c "$O/loop-1/state.pt" "$F/state-look.pt"; "$PY" -W ignore learn_check.py ask 921 "$F/state-look.pt" 2>&1 | grep ASKED; M=$("$PY" -c "import torch,sys;print(torch.load(sys.argv[1],map_location='cpu',weights_only=False,mmap=True)['step'])" "$F/state-look.pt"); ASKED="$ASKED $M-raw"; rm "$F/state-look.pt"; fi; "$PY" learn_by_way.py $ASKED; say "CHECK $N OVER"; AT=$((AT + EVERY))
done; say "learn watch off"
