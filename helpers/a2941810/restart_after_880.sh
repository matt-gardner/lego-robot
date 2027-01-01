#!/bin/bash
# After the distance check at 880 is through, never beside it: keep the state, then the short restart with 2 + 2 windows after an empty closing (262ce8a1, Jan 1 08:20Z).
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/loop-1"; F="$LEGO_ROOT/outputs/loop-1-fork-390"; export LEGO_ROOT LEGO_PLANNER CODES
while ! grep -q "step-880-mean made" follow-loop.log; do sleep 3; done
cp -c "$O/state.pt" "$F/state-880.pt"; cp -c "$O/log.jsonl" "$F/log-880.jsonl"; cp -c "$O/fresh.json" "$F/fresh-880.json"; say "STATE OF 880 KEPT"
for i in $(seq 400); do grep -q "CHECK 880 OVER" held-880.log && break; sleep 3; done; say "check over or 20 min waited"
PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:." "$PY" -W ignore retry_kinds.py 2>/dev/null | tail -1
C=$(bash commit_code.sh "Code at the restart after step 880" 2>/dev/null | tail -1); [ ${#C} = 40 ] || say "NOT PUSHED, restarts all the same? no: stays as it runs"; [ ${#C} = 40 ] || exit 1
say "CODE helper/training-loop $C" | tee -a loop-1.log; touch "$O/STOP"; say "SHORT RESTART ASKED"
