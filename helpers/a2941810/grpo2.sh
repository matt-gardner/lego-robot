#!/bin/bash
# GRPO without an end, on from grpo-1's state after cycle 5. Every 25 updates the fixed tasks (39 count) x 4 with the raw weights, seeds of grpo-measure-1 and -2 in turn. Ends after a measurement of 94 of 156 or less, when a guard holds it, by heat, or with STOP in the run folder (after the update). Goes on where it broke off.
# usage: grpo2.sh SERVER ENGINE-SHA256
cd "$(dirname "$0")"; unset DRY; . ./env.sh; export NAME=grpo-2 SERVER=$1 ENGINE_SHA256=$2 WEIGHTS=grpo-1/weights-5 HEAD=grpo-1/weights-5/mask_head.pt; P="$LEGO_PLANNER/other-commands"; O="$LEGO_ROOT/outputs/$NAME"
CODE=$(bash commit_code.sh "Code of the GRPO run $NAME" 2>/dev/null | tail -1); [ ${#CODE} = 40 ] || { say "the code is not on origin: no start (Matt, Jan 1)"; exit 1; }; say "CODE helper/training-loop $CODE"
mkdir -p "$O"; [ -s "$O/state.pt" ] || { cp -c "$LEGO_ROOT/outputs/grpo-1/state.pt" "$O/state.pt"; cp "$LEGO_ROOT/outputs/grpo-1/log.jsonl" "$O/log.jsonl"; }
updates() { tail -1 "$O/log.jsonl" | jq .update; }
measure() {  # FOLDER WEIGHTS STARTS-OF, as in grpo.sh
  [ -e "$P/$1/attempts/CLOSED" ] && return 0; mkdir -p "$P/$1"; [ -e "$P/$1/STARTS.json" ] || cp "$P/$3/STARTS.json" "$P/$1/STARTS.json"
  ( unset SEED STARTS NAME AHEAD KEEP EACH WEIGHTS HEAD NOISE LISTED KEEP_STATES; export RECORDINGS="$P/rl-starts-1/data"; rm -f rollouts_over rollouts_finish; $PY -W ignore add_starts.py "$SERVER" "$P/$1/STARTS.json" training > "add-$1.log" 2>&1
    SLOTS=32 WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh "$1" "$SERVER" "$2" 40 ) >> "$NAME-measures.log" 2>&1; [ -e "$P/$1/attempts/CLOSED" ] || { say "MEASUREMENT $1 FAILED"; exit 1; }
  $PY grpo_measure.py "$3" "$1"; }
tries=0
while :; do N=$(updates); NEXT=$(( ((N - 5) / 25 + 1) * 25 + 5 ))
  if [ "$N" -gt 5 ] && [ $(( (N - 5) % 25 )) = 0 ]; then K=$(( (N - 5) / 25 )); M="grpo2-measure-$N"
    measure "$M" "$NAME/weights-$N" "grpo-measure-$(( (K - 1) % 2 + 1 ))"
    WON=$(jq -s '[.[]|select(.success==true)]|length' "$P/$M/attempts/attempts.jsonl"); [ "$WON" -le 94 ] && { say "GRPO ENDS: $WON of 156 after update $N"; exit 0; }; fi
  [ -e THERMAL-STOP ] && { say heat; exit 1; }
  ( . ./grpo-options.sh; . ./grpo2-options.sh; bash rl_run.sh "$NEXT" 0 )
  [ -e "$O/STOP" ] && { say "GRPO HELD after update $(updates)"; exit 1; }
  [ "$(updates)" -gt "$N" ] && tries=0 || { tries=$((tries + 1)); say "no finished update ($tries): $(grep -v render_worker "$NAME.log" | tail -3 | cut -c1-300)"; [ $tries -ge 3 ] && { say "GRPO GIVES UP"; exit 1; }; sleep 20; }
done
