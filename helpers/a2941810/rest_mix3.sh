#!/bin/bash
# The rest of the block after the 148: the 106 with new seeds, then the two short checks. All off by LAST. usage: rest_mix3.sh LAST(HH:MM UTC)
cd "$(dirname "$0")"; . ./env.sh; END=$(date -j -u -f "%Y-%m-%d %H:%M" "$(date -u +%F) $1" +%s); M=turn-mix-3/training/averaged; . ./test-servers.sh; export SLOTS=$TEST_SLOTS
gpu_busy && exit 1; rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
SEED_SHIFT=2 WEIGHTS=$M CODE="$CODES/code-seen" WORKERS=1 MOST=8 LIMIT=11 TOLD='{}' nice -n 5 $PY -W ignore validate.py play "$W/validation/turnmix3-seeds2" "$E/$EVAL_SERVER" > play-turnmix3-seeds2.log 2>&1 & V=$!
while kill -0 $V 2>/dev/null; do [ $(date +%s) -ge $END ] && { say "OUT OF TIME"; kill $V; sleep 5; }; sleep 1; done
A=validation/turnmix3-seeds2/attempts.jsonl; say "NEW SEEDS: $(jq -s '[.[]|select(.success)]|length' $A) of $(grep -c . $A)"; $PY -W ignore validate.py compare validation/turnmix3-seeds2 validation/clean-seeds2 2>/dev/null
for JOB in "signed_of.py clean=clean-corrections/training/averaged mix3=$M" "many_noise.py mix3=$M"; do
  LEFT=$((END - $(date +%s))); [ $LEFT -gt 40 ] && timeout $LEFT $PY -W ignore $JOB 2>&1 | grep -v -e objc -e jitc -e WARN -e Reducing -e Loading | tail -8; done
say "REST DONE"; gpu_busy
