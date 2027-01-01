#!/bin/bash
# The RL test in one go (rl-plan.md): 40 tasks x 4 before, 5 cycles, the same tasks after cycles 3 and 5. After cycle 1 the lessons' rate is changed once if they move the tries more than 3 times as far as the RL step, or less than a third.
# usage: rl_test.sh WEIGHTS-BELOW-OUTPUTS SET      e.g. rl_test.sh night-1/weights-2600-mean round-rl33       Goes on where it broke off.
cd "$(dirname "$0")"; . ./env.sh; . ./rl-test-options.sh; O="$LEGO_ROOT/outputs/$NAME"; P="$LEGO_PLANNER/other-commands"
export WEIGHTS=$1 HEAD=$1/mask_head.pt CORRECTIONS=$2 SERVER=${SERVER:-rl-13-train}
[ -s "$LEGO_ROOT/outputs/$1/model.pt" ] && [ -s "$LEGO_ROOT/outputs/$1/mask_head.pt" ] && [ -d "blind-$2" ] || { say "missing: $1 or $2"; exit 1; }
cycles() { [ -s "$O/log.jsonl" ] && tail -1 "$O/log.jsonl" | jq .update || echo 0; }
measure() {  # FOLDER WEIGHTS
  [ -e "$P/$1/attempts/CLOSED" ] && return 0; mkdir -p "$P/$1"; [ -e "$P/$1/STARTS.json" ] || cp "$P/rl-measure-1/STARTS.json" "$P/$1/STARTS.json"
  ( unset SEED STARTS NAME AHEAD KEEP EACH WEIGHTS HEAD; export RECORDINGS="$P/rl-starts-1/data"; rm -f "$W/rollouts_over"; SLOTS=24 WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh "$1" "$SERVER" "$2" 40 ) >> rl-test-measures.log 2>&1; [ -e "$P/$1/attempts/CLOSED" ] || { say "MEASUREMENT $1 FAILED"; tail -3 rl-test-measures.log | cut -c1-300; exit 1; }
  $PY rl_measure.py rl-measure-1 $([ "$1" = rl-measure-1 ] || echo "$1"); }
learn() {  # UNTIL CYCLE
  local tries=0; while [ "$(cycles)" -lt "$1" ]; do [ -e THERMAL-STOP ] && { say "heat"; exit 1; };
    B=$(cycles); bash rl_run.sh "$1" 5; [ -e "$O/STOP" ] && { say "RL TEST HELD after cycle $(cycles): $(grep HELD: "$NAME.log" | tail -1 | cut -c1-200)"; exit 1; }; [ "$(cycles)" -gt "$B" ] && tries=0 || { tries=$((tries + 1)); say "no finished cycle ($tries): $(grep -v render_worker "$NAME.log" | tail -3 | cut -c1-300)"; [ $tries -ge 3 ] && { say "RL TEST GIVES UP"; exit 1; }; sleep 20; }; done
  tail -"$1" "$O/log.jsonl" | jq -c '{cycle:.update,success,kinds,applied,rate:.learning_rate,next:.next_learning_rate,passes:[.passes[]|[.change_mean,.ratio_outside_clip,.taken_back]],same_weights:.stored_outside_clip,rl:.change_mean,lessons:.lessons_moved,mean:[.panel_mean.closes_on_time,.panel_mean.turn_share],minutes:(.update_s/60|round),footprint_gb}'; }
practice() {  # Pushes and places on training piles for the helpers, always with the weights the test began with; no part of it. As soon as another server has its starts ready (its name in practice-2-ready).
  [ -s practice-2-ready ] && [ ! -e "$P/practice-2/attempts/CLOSED" ] || return 0
  ( unset SEED STARTS NAME AHEAD KEEP EACH WEIGHTS HEAD; rm -f "$W/rollouts_over"; SLOTS=24 WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh practice-2 "$(cat practice-2-ready)" "$1" 30 ) > practice-2.log 2>&1; grep -v jitc practice-2.log | tail -4 | cut -c1-300; [ -e "$P/practice-2/attempts/CLOSED" ] || mv practice-2-ready practice-2-failed; }
practice "$1"
say "RL TEST begins from $1 with $2"; measure rl-measure-1 "$1"; practice "$1"
learn 1; practice "$1"
[ -s rl-test-lessons.sh ] || $PY - "$O/log.jsonl" > rl-test-lessons.sh <<'E'
import json, os, sys
row = json.loads(open(sys.argv[1]).readline())
rl, lessons, rate, image = row.get('change_mean') or 0, (row.get('lessons_moved') or {}).get('change_mean') or 0, float(os.environ['SFT_RATE']), float(os.environ['IMAGE_RATE'])
times = min(10, max(.1, rl / lessons)) if rl and lessons and not 1 / 3 <= lessons / rl <= 3 else 1
print(f'export SFT_RATE={rate * times:.3g} IMAGE_RATE={image * times:.3g}  # after cycle 1: RL moved the tries by {rl:.3f}, the lessons by {lessons:.3f}')
E
cat rl-test-lessons.sh; . ./rl-test-lessons.sh
learn 3; measure rl-measure-2 "$NAME/weights-3"; practice "$1"
learn 5; measure rl-measure-3 "$NAME/weights-5"
$PY rl_measure.py rl-measure-1 rl-measure-2 rl-measure-3; say "RL TEST OVER"
