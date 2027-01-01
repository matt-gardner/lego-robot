#!/bin/bash
# Ends the night run now and goes on: the 106 with the chosen weights, then the RL test (coordinator, Dec 30 12:33Z). usage: end_now.sh STEP SET      Waits until the 40 tasks are ready and the set is built.
cd "$(dirname "$0")"; . ./env.sh; N=$1; O="$LEGO_ROOT/outputs/night-1"
until [ -e tasks-40-ready ] && grep -q -e "IN OPTIONS ${2#round-}" -e "BUILD FAILED" "build-next-${2#round-rl}.log"; do sleep 2; done
S=$2; [ -d "blind-$S" ] && grep -q "refused {}" "build-next-${2#round-rl}.log" || { S=round-rl33; say "$2 not used"; }
B=$(grep -c "NIGHT RUN OVER" night-1.log); touch "$O/END" "$O/STOP"
until [ "$(grep -c "NIGHT RUN OVER" night-1.log)" -gt "$B" ]; do sleep 2; done
while pgrep -f "^[^ ]*/venv/bin/python .*lessons.py " > /dev/null; do sleep 2; done; say "the night has ended: $(tail -1 "$O/log.jsonl" | jq -c '{step,closing:.panel_mean.closes_on_time,turning:.panel_mean.turn_share}')"
bash lessons_test.sh night-1 "$N" sft-eval-27 2>&1 | grep -v jitc > night-106-end.log; grep -e "THE 106" -e "grasp" -e "all  " night-106-end.log | cut -c1-220 | head -14
"$PY" -W ignore stuck.py "night-1-s$N-exact" 2>/dev/null
exec bash rl_test.sh "night-1/weights-$N-mean" "$S"
