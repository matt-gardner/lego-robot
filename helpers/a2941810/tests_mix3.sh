#!/bin/bash
# After the training: the 106, and the 148 straight on unless the 106 is below LEAST. Nothing beside. usage: tests_mix3.sh SHORT WEIGHTS-BELOW-OUTPUTS LEAST LAST(HH:MM UTC)
cd "$(dirname "$0")"; . ./env.sh; K=$1; M=$2; LEAST=$3; END=$(date -j -u -f "%Y-%m-%d %H:%M" "$(date -u +%F) $4" +%s)
while pgrep -f "then_train.sh|mix_train.sh|fast_mix" > /dev/null; do sleep 1; done
[ -e "$LEGO_ROOT/outputs/$M/model.pt" ] || { say "no weights"; exit 1; }; [ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }; gpu_busy && { say "GPU busy"; exit 1; }
. ./test-servers.sh; for S in $EVAL_SERVER $TEST_SERVER; do for i in $(seq 1 120); do [ -d "$E/$S" ] && break; sleep 1; done; [ -d "$E/$S" ] || say "no server $S yet"; done
export SLOTS=$TEST_SLOTS; rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
say "=== the 106 on $EVAL_SERVER"; WEIGHTS=$M CODE="$CODES/code-seen" WORKERS=1 MOST=8 LIMIT=11 TOLD='{}' nice -n 5 $PY -W ignore validate.py play "$W/validation/$K-exact" "$E/$EVAL_SERVER" > "play-$K-exact.log" 2>&1 & V=$!
while kill -0 $V 2>/dev/null; do [ $(date +%s) -ge $END ] && { say "OUT OF TIME"; kill $V; sleep 5; }; sleep 1; done
A="$W/validation/$K-exact/attempts.jsonl"; N=$(grep -c . "$A"); GOOD=$(jq -s '[.[]|select(.success)]|length' "$A"); say "THE 106: $GOOD of $N"
for o in clean-exact clean-control clean-seeds2; do $PY -W ignore validate.py compare validation/$K-exact validation/$o 2>/dev/null; done; kill $H
[ "$N" -ge 95 ] || { say "too few attempts to go by"; exit 1; }
[ "$GOOD" -ge "$LEAST" ] || { say "below $LEAST: no 148"; exit 0; }
say "=== the 29 piles, whole and beside, on $TEST_SERVER"; COMMANDS=grasp TEST_KINDS="whole beside" UNTIL="$(date -u +%F) $4" bash test29.sh $TEST_SERVER $K=$M; $PY -W ignore kinds29.py $K clean; say "TESTS DONE"; gpu_busy
