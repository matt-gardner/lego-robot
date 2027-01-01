#!/bin/bash
# After block_mix6.sh: the 106 once, then the 8 noises on the 157 states. Nothing beside. usage: tests_mix6.sh LAST-IN-SECONDS-SINCE-1970
cd "$(dirname "$0")"; . ./env.sh; END=$1; K=turnmix6
while pgrep -f "block_mix6.sh|mix_train.sh|fast_mix2.py" > /dev/null; do sleep 1; done
M=; for n in turn-mix-6c turn-mix-6b turn-mix-6; do [ -e "$LEGO_ROOT/outputs/$n/training/averaged/model.pt" ] && { M=$n/training/averaged; break; }; done
[ -n "$M" ] || { say "no weights"; exit 1; }; [ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }; gpu_busy && { say "GPU busy"; exit 1; }
. ./test-servers.sh; export SLOTS=$TEST_SLOTS; rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
say "=== the 106 on $EVAL_SERVER with $M"; WEIGHTS=$M CODE="$CODES/code-seen" WORKERS=1 MOST=8 LIMIT=11 TOLD='{}' nice -n 5 $PY -W ignore validate.py play "$W/validation/$K-exact" "$E/$EVAL_SERVER" > "play-$K-exact.log" 2>&1 & V=$!
while kill -0 $V 2>/dev/null; do [ $(date +%s) -ge $END ] && { say "OUT OF TIME"; kill $V; sleep 5; }; sleep 1; done
A="validation/$K-exact/attempts.jsonl"; say "THE 106: $(jq -s '[.[]|select(.success)]|length' "$A") of $(grep -c . "$A")"
for o in turnmix3-exact turnmix5-exact; do $PY -W ignore validate.py compare validation/$K-exact validation/$o 2>/dev/null; done
LEFT=$((END - $(date +%s))); [ $LEFT -gt 45 ] && timeout $LEFT $PY -W ignore many_noise.py mix6=$M 2>&1 | grep -v -e objc -e jitc -e WARN -e Reducing -e Loading | tail -12 | cut -c1-600
say "TESTS DONE"; gpu_busy
