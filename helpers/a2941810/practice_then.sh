#!/bin/bash
# After the 106 of lessons-1 at step 500: takes the better weights (180 or 500, by the 106; on a tie by the whole grasps) and plays the practice list for an hour, alone on the GPU. Writes chosen-weights.txt.
cd "$(dirname "$0")"; . ./env.sh; V="$LEGO_ROOT/outputs/lessons-1/evaluations.jsonl"
until grep -q "TEST DONE" lessons-test-500.log 2>/dev/null; do sleep 2; done
until grep -v render_worker lessons-1.log | tail -1 | grep -q "LESSONS RUN OVER"; do sleep 2; done
[ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }
"$PY" - "$V" > chosen-weights.txt <<'P' || exit 1
import json, sys
best = max((json.loads(line) for line in open(sys.argv[1])), key=lambda r: (sum(k['successes'] for k in r['counts'].values()), r['counts']['grasp whole']['successes'], r['step']))
print(f"lessons-1/weights-{best['step']}-mean")
P
say "chosen: $(cat chosen-weights.txt)"
pgrep -f "[a]dd_starts.py rl-12-train" > /dev/null && { say "ends the preparing"; pkill_pid=$(pgrep -f "[p]ython.*add_starts.py rl-12-train"); kill $pkill_pid; sleep 3; }  # My own job; what is ready stays ready.
for i in $(seq 1 60); do gpu_busy > /dev/null || break; sleep 1; done
export RECORDINGS="$LEGO_PLANNER/other-commands/rl-starts-1/data" SLOTS=24 WORKERS=4 MOST=16 LIMIT=34
bash play_round.sh practice-1 rl-12-train "$(cat chosen-weights.txt)" 60
