#!/bin/bash
# After drain_only.sh: the fork point kept, the newest mean as a checkpoint, then the distance check on the GPU. usage: after_drain.sh
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/loop-1"; export LEGO_ROOT LEGO_PLANNER CODES PYTORCH_ENABLE_MPS_FALLBACK=0
while ! grep -q "LOOP STOPPED\|still running" drain-2.log; do sleep 3; done
grep -q "LOOP STOPPED" drain-2.log || { say "the loop did not stop"; exit 1; }
S=$(tail -1 "$O/log.jsonl" | jq .step); F="$LEGO_ROOT/outputs/loop-1-fork-$S"
mkdir -p "$F" && cp -c "$O/state.pt" "$O/log.jsonl" "$O/fresh.json" "$O/began.json" "$F/" && say "FORK POINT $F"
for i in $(seq 40); do [ -s "$LEGO_ROOT/outputs/loop-1-live/step-$S-mean/mask_head.pt" ] && grep -q "step-$S-mean made" follow-loop.log && break; sleep 3; done
[ -s "$LEGO_ROOT/outputs/loop-1-live/step-$S-mean/model.pt" ] || { say "no mean of step $S"; exit 1; }
cp -Rc "$LEGO_ROOT/outputs/loop-1-live/step-$S-mean" "$F/weights-$S-mean"; say "MEAN $F/weights-$S-mean"
export PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:."; quiet() { grep --line-buffered -v -e objc -e jitc -e WARN -e Reduc -e "Loading w"; }
"$PY" -W ignore probe_far.py features "loop-1-fork-$S/weights-$S-mean" 2>&1 | quiet; "$PY" -W ignore probe_far.py fit "loop-1-fork-$S/weights-$S-mean" 20 2>&1 | quiet; say "CHECK OVER"
