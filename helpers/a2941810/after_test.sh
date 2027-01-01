#!/bin/bash
# After the 106 of update N: goes on by itself if the coordinator's rule holds (at least 80 of 106 and 15 whole grasps), else leaves the hold. usage: after_test.sh N
cd "$(dirname "$0")"; . ./env.sh; A="validation/rl2-u$1-exact/attempts.jsonl"
until grep -q "TEST DONE" "rl-test-$1.log"; do sleep 1; done
ALL=$(jq -s '[.[]|select(.success)]|length' "$A"); OF=$(grep -c . "$A"); WHOLE=$(jq -s '[.[]|select(.success and .kind=="grasp whole")]|length' "$A")
say "106 of update $1: $ALL of $OF, whole grasps $WHOLE" | tee -a rl-forever.log
[ "$OF" -eq 106 ] && [ "$ALL" -ge 80 ] && [ "$WHOLE" -ge 15 ] || { say "THE HOLD STAYS after the 106 of update $1" | tee -a rl-forever.log; exit 1; }
rm -f rl-HOLD "$LEGO_ROOT/outputs/rl-sft-2/STOP"
exec bash rl_forever.sh
