#!/bin/bash
# Block part 3: the 106, the 148, then the 106 with new seeds if there is time. usage: mix_tests.sh SHORT WEIGHTS-BELOW-OUTPUTS LAST(HH:MM UTC)
cd "$(dirname "$0")"; . ./env.sh; K=$1; WEIGHTS_=$2; END=$(date -j -u -f "%Y-%m-%d %H:%M" "$(date -u +%F) $3" +%s); X="$LEGO_ROOT/outputs"
[ -e "$X/$WEIGHTS_/model.pt" ] || { say "no weights"; exit 1; }; gpu_busy && { say "GPU busy"; exit 1; }
. ./test-servers.sh; export SLOTS=$TEST_SLOTS; rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
play106() { SEED_SHIFT=$2 WEIGHTS=$WEIGHTS_ CODE="$CODES/code-seen" WORKERS=1 MOST=8 LIMIT=11 TOLD='{}' nice -n 5 $PY -W ignore validate.py play "$W/validation/$1" "$E/$EVAL_SERVER" > "play-$1.log" 2>&1 & V=$!
  while kill -0 $V 2>/dev/null; do [ $(date +%s) -ge $END ] && { say "OUT OF TIME"; kill $V; sleep 5; }; sleep 1; done; grep -E "106 of|error:|Error|refused" "play-$1.log" | tail -3; }
kill $H; say "=== the 29 piles, whole and beside"; COMMANDS=grasp TEST_KINDS="whole beside" UNTIL="$(date -u +%F) $3" bash test29.sh $TEST_SERVER $K=$WEIGHTS_; $PY -W ignore kinds29.py $K clean
$PY cool.py heat-play.jsonl & H=$!; say "=== the 106"; play106 "$K-exact" 0; for o in clean-exact clean-control clean-seeds2; do $PY -W ignore validate.py compare validation/$K-exact validation/$o 2>/dev/null; done; kill $H
if [ $(date +%s) -lt $((END - 330)) ]; then $PY cool.py heat-play.jsonl & H=$!; say "=== the 106, new seeds"; play106 "$K-seeds2" 2; $PY -W ignore validate.py compare validation/$K-seeds2 validation/clean-seeds2 2>/dev/null; else say "no time for new seeds"; fi
say "TESTS DONE"; gpu_busy
