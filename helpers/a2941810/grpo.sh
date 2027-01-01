#!/bin/bash
# The GRPO trial: 40 fixed tasks x 4 before, RL cycles, the same tasks after cycles 3 and 5. Goes on where it broke off; STOP in the run folder ends it after the cycle.
# usage: grpo.sh NAME SERVER ENGINE-SHA256 WEIGHTS-BELOW-OUTPUTS      DRY=1: one small cycle (4 starts x 8), no measurement, nothing for the planners.
cd "$(dirname "$0")"; SMALL=$DRY; unset DRY  # fast_mix2.py has a DRY of its own.
. ./env.sh; export NAME=$1 SERVER=$2 ENGINE_SHA256=$3 WEIGHTS=$4 HEAD=$4/mask_head.pt; P="$LEGO_PLANNER/other-commands"; O="$LEGO_ROOT/outputs/$NAME"
[ "$SMALL" = 1 ] && export STARTS_EACH=4 STARTS="$W/rl-starts-dry.json"; . ./grpo-options.sh; [ "$SMALL" = 1 ] && export LOOP_LESSONS=0
CODE=$(bash commit_code.sh "Code of the GRPO run $NAME" 2>/dev/null | tail -1); [ ${#CODE} = 40 ] || { say "the code is not on origin: no start (Matt, Jan 1)"; exit 1; }; say "CODE helper/training-loop $CODE"
[ -s "$LEGO_ROOT/outputs/$4/model.pt" ] && [ -s "$LEGO_ROOT/outputs/$4/mask_head.pt" ] || { say "no weights $4"; exit 1; }
cycles() { [ -s "$O/log.jsonl" ] && tail -1 "$O/log.jsonl" | jq .update || echo 0; }
measure() {  # FOLDER WEIGHTS
  [ -e "$P/$1/attempts/CLOSED" ] && return 0; mkdir -p "$P/$1"; [ -e "$P/$1/STARTS.json" ] || cp "$P/grpo-measure-1/STARTS.json" "$P/$1/STARTS.json"
  ( unset SEED STARTS NAME AHEAD KEEP EACH WEIGHTS HEAD NOISE LISTED KEEP_STATES; export RECORDINGS="$P/rl-starts-1/data"; rm -f rollouts_over rollouts_finish; $PY -W ignore add_starts.py "$SERVER" "$P/$1/STARTS.json" training > "add-$1.log" 2>&1
    SLOTS=32 WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh "$1" "$SERVER" "$2" 40 ) >> "$NAME-measures.log" 2>&1; [ -e "$P/$1/attempts/CLOSED" ] || { say "MEASUREMENT $1 FAILED"; exit 1; }
  $PY grpo_measure.py grpo-measure-1 $([ "$1" = grpo-measure-1 ] || echo "$1"); }
learn() {  # UNTIL CYCLE
  local tries=0; while [ "$(cycles)" -lt "$1" ]; do [ -e THERMAL-STOP ] && { say heat; exit 1; }
    B=$(cycles); bash rl_run.sh "$1" "$SFT_STEPS_GRPO"; [ -e "$O/STOP" ] && { say "GRPO HELD after cycle $(cycles)"; exit 1; }
    [ "$(cycles)" -gt "$B" ] && tries=0 || { tries=$((tries + 1)); say "no finished cycle ($tries): $(grep -v render_worker "$NAME.log" | tail -3 | cut -c1-300)"; [ $tries -ge 3 ] && { say "GRPO GIVES UP"; exit 1; }; sleep 20; }; done; }
if [ "$SMALL" = 1 ]; then learn 1; say "DRY RUN OVER"; exit 0; fi
measure grpo-measure-1 "$4"
mkdir -p "$P/grpo-measure-2"; [ -e "$P/grpo-measure-2/STARTS.json" ] || jq -c '[.[]|.seed+=5]' "$P/grpo-measure-1/STARTS.json" > "$P/grpo-measure-2/STARTS.json"
measure grpo-measure-2 "$4"; say "GRPO begins from $4"  # The control (262ce8a1, Jan 1 17:1xZ): the start weights again, other seeds. Gain, fixed beforehand: +13 over the mean of the two.
learn 3; measure grpo-measure-3 "$NAME/weights-3"
learn 5; measure grpo-measure-5 "$NAME/weights-5"
say "GRPO OVER"
