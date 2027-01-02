#!/bin/bash
# The damage check after update 47 (262ce8a1, Jan 2 09:55Z): the fixed test, pushes and views, with the raw weights after 47, same seeds as at the start and after 25. Above 94 of 156 and at least 31 of 52 pushes and views (after 25: 37, at the start 42): the run goes on by itself.
# Otherwise the same with the weights after 40, the last before all decisions were learned from; then it stops here and someone decides. usage: damage_check.sh
cd "$(dirname "$0")"; unset DRY OPEN_TABLE_PLAY; . ./env.sh; R=grpo-2; O="$LEGO_ROOT/outputs/$R"; P="$LEGO_PLANNER/other-commands"; SERVER=rl-24-rc6; export CODE="$CODES/run-main"; export PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:."
updates() { tail -1 "$O/log.jsonl" | jq .update; }
measure() { [ -e "$P/$1/attempts/CLOSED" ] && return 0; mkdir -p "$P/$1"; [ -e "$P/$1/STARTS.json" ] || cp "$P/$3/STARTS.json" "$P/$1/STARTS.json"; say "measures $1 with $2"
  ( export RECORDINGS="$P/rl-starts-1/data" OPEN_TABLE_PLAY=1; rm -f rollouts_over rollouts_finish; $PY -W ignore add_starts.py "$SERVER" "$P/$1/STARTS.json" training > "add-$1.log" 2>&1
    SLOTS=32 WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh "$1" "$SERVER" "$2" 40 ) >> "$R-measures.log" 2>&1
  [ -e "$P/$1/attempts/CLOSED" ] || { say "MEASUREMENT $1 FAILED"; return 1; }; say "MEASURED $1 with $2"; $PY grpo_measure.py "$3" "$1"; }
won() { jq -s '[.[]|select(.success==true)]|length' "$P/$1/attempts/attempts.jsonl"; }
K="$O/split-half"; until [ "$(updates)" -ge 47 ]; do [ -e "$O/played.pt" ] && [ ! -e "$K/played-47.pt" ] && [ "$(updates)" = 46 ] && ln "$O/played.pt" "$K/played-47.pt"; sleep 3; done
while pgrep -f "^bash rl_loop.sh" > /dev/null; do sleep 2; done; [ "$(updates)" = 47 ] || { say "not at 47"; exit 1; }
ln "$O/state.pt" "$O/states/state-47-link.pt"; [ -e "$O/weights-47/model.pt" ] || $PY -W ignore export_weights.py "$O" "$O/state.pt" 47 2>&1 | grep saved
measure grpo2-measure-47 $R/weights-47 grpo-measure-1 || exit 1; measure grpo2-more-47 $R/weights-47 grpo-more-start || exit 1
A=$(won grpo2-measure-47); B=$(won grpo2-more-47); say "AFTER 47: $A of 156, pushes and views $B of 52"
[ "$A" -gt 94 ] && [ "$B" -ge 31 ] && { say "THE RUN GOES ON"; exec bash rl_loop.sh $R >> grpo2-run.log 2>&1; }
measure grpo2-measure-40 $R/weights-40 grpo-measure-1 || exit 1; measure grpo2-more-40 $R/weights-40 grpo-more-start || exit 1
say "AFTER 40: $(won grpo2-measure-40) of 156, pushes and views $(won grpo2-more-40) of 52"; $PY grpo_measure.py grpo2-measure-40 grpo2-measure-47; say "DECIDE"
