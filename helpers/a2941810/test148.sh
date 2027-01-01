#!/bin/bash
# The 148 (EVALUATION ONLY, 29 piles) once, told exactly, as turn-mix-3 played it; then the comparison. No analysis of its failures. usage: test148.sh SERVER NAME WEIGHTS HH:MM(UTC, latest end)
cd "$(dirname "$0")"; . ./env.sh; S="$E/$1"; N=$2; T="$LEGO_PLANNER/other-commands/EVALUATION-ONLY-test-29-piles"; END=$(date -j -u -f "%Y-%m-%d %H:%M:%S" "$(date -u +%F) $4:00" +%s); O="$W/validation/test29-$N"
[ -d "$S" ] && [ ! -e "$S/STOPPED" ] || { say "no server $S"; exit 1; }; [ "$(shasum -a 256 "$T/TEST.json" | cut -c1-8)" = 8beb226c ] || { say "another test list"; exit 1; }
[ -e "$O/attempts.jsonl" ] && { say "played already: once only"; exit 1; }; [ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }; gpu_busy && { say "GPU busy"; exit 1; }
rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT; say "THE 148 with $3"
STARTS="$W/test148.json" RECORDINGS="$T/data" CODE="$CODES/$(grep -q told_distance "$LEGO_ROOT/outputs/$3/entity_config.json" && echo code-closing || echo code-seen)" SLOTS=${SLOTS:-24} WORKERS=1 MOST=8 LIMIT=11 TOLD='{}' WEIGHTS=$3 nice -n 5 $PY -W ignore validate.py play "$O" "$S" > "test29-$N.log" 2>&1 & V=$!
while kill -0 $V 2>/dev/null; do [ $(date +%s) -ge $END ] && { say "OUT OF TIME"; kill $V; sleep 5; }; sleep 1; done
say "THE 148: $(jq -s '[.[]|select(.success)]|length' "$O/attempts.jsonl") of $(grep -c . "$O/attempts.jsonl")"; jq -s 'group_by(.test_kind)|map([.[0].test_kind,length,(map(select(.success))|length)])' -c "$O/attempts.jsonl"
for o in test29-turnmix3 test29-clean; do $PY -W ignore validate.py compare "$O" "validation/$o" 2>/dev/null; done; say "TEST148 OVER"; gpu_busy
