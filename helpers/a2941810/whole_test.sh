#!/bin/bash
# The 22 whole grasps of the 106 alone, same starts and seeds: a diagnosis, never a score. usage: whole_test.sh SERVER NAME WEIGHTS [NAME WEIGHTS ...]
cd "$(dirname "$0")"; . ./env.sh; S=$1; shift; export SLOTS=${SLOTS:-22}
rm -f rollouts_off rollouts_finish rollouts_over; touch rollouts_go; date -v+25M "+%-I:%M %p" | tr A-Z a-z > PLAY-OFF
$PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null; rm -f PLAY-OFF' EXIT
while [ $# -gt 1 ]; do
  say "=== whole grasps, $1 = $2"
  WEIGHTS=$2 CODE="$CODES/code-seen" WORKERS=2 MOST=8 LIMIT=14 TOLD='{}' FINISH=1 ONLY_KIND='grasp whole' $PY -W ignore validate.py play "$W/validation/$1" "$E/$S" > "play-$1.log" 2>&1
  A="validation/$1/attempts.jsonl"; say "WHOLE $1: $(jq -s '[.[]|select(.success)]|length' "$A") of $(grep -c . "$A")"; shift 2
done
say "WHOLE DONE"
