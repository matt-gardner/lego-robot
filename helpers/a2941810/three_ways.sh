#!/bin/bash
# Three ways to carry out a plan, the same 60 grasps from rest of practice-4 (coordinator, Dec 31 08:5xZ; Matt sees the hand hover): A 0.5 s, B 1.0 s, C 0.5 s but a plan that shuts the jaws low goes on to the end of the closing.
# night-3 pauses for it: ended before, begun again after. usage: three_ways.sh SERVER WEIGHTS
cd "$(dirname "$0")"; . ./env.sh; P="$LEGO_PLANNER/other-commands"; O="$LEGO_ROOT/outputs/night-3"; S=$1; M=$2
for A in a b c; do D="$P/ways-$A"; mkdir -p "$D"; [ -e "$D/STARTS.json" ] || jq '[.[]|select(.number==0)]' "$P/practice-4/STARTS.json" > "$D/STARTS.json"; done
say "preparing the starts"; $PY -W ignore add_starts.py $S "$P/ways-a/STARTS.json" training 09:30 2>&1 | grep -v -e objc -e jitc > add-ways.log & A=$!
touch "$O/END" "$O/STOP"; while kill -0 98044 2>/dev/null; do sleep 2; done; say "night-3 pauses after step $(tail -1 "$O/log.jsonl" | jq .step)"
wait $A; tail -1 add-ways.log | cut -c1-300
export RECORDINGS="$P/rl-starts-1/data" SLOTS=24 WORKERS=4 MOST=16 LIMIT=34; unset SEED STARTS NAME AHEAD KEEP EACH HEAD
for A in a b c; do
  rm -f rollouts_over; unset ROWS THROUGH; case $A in b) export ROWS=31;; c) export THROUGH=1;; esac
  bash play_round.sh ways-$A $S $M 20 2>&1 | grep -v -e objc -e jitc; $PY -W ignore ways_result.py ways-a ways-b ways-c 2>&1 | tail -6
done; say "THREE WAYS OVER"
