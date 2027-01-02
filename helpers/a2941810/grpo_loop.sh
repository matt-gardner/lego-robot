#!/bin/bash
# THE loop of an RL run with the one trainer (so101.grpo). After updates 25, 50, 75 ... the raw weights play the fixed tasks: first the old 39 x 4 (seeds of grpo-measure-1 and -2 in turn), then, counted apart, the pushes and views of grpo-more-start x 4, which the weights before RL play once at the beginning.
# Ends after 94 of 156 or less on the old tasks, when a guard holds it, by heat, or with STOP in the run folder (after the update). Goes on where it broke off. Everything about the training is in the settings file.
# usage: grpo_loop.sh RUN      settings: configs/RUN.toml of the checkout; run folder: $LEGO_ROOT/outputs/RUN.      New code, list or settings: touch STOP in the run folder and start this again at once; it waits for the old one to end.
cd "$(dirname "$0")"; unset DRY OPEN_TABLE_PLAY; . ./env.sh; R=$1; G="$CODES/code-closing"; F="$G/configs/$R.toml"; O="$LEGO_ROOT/outputs/$R"; P="$LEGO_PLANNER/other-commands"; LOG="$R.log"; EVERY=25
[ -e "$F" ] || { say "no settings $F"; exit 1; }; mkdir -p "$O"; AFTER=$(date +%s)
others() { pgrep -f "^bash (grpo_go25|grpo_loop).sh" | grep -v -x -e $$ -e $BASHPID; }
while [ -n "$(others)" ]; do sleep 2; done
tail -40 "$LOG" | grep -q "THE RUN ENDS" && { say "a guard holds it: no start"; exit 1; }; [ -e THERMAL-STOP ] && { say "heat: no start"; exit 1; }; rm -f "$O/STOP"
pgrep -f "^[^ ]*/venv/bin/python .*(rl_sft|train_grpo|fast_mix2)\.py " > /dev/null && { say "another trainer of mine runs"; exit 1; }
CODE=$(bash commit_code.sh "Code of the RL run $R" 2>/dev/null | tail -1); [ ${#CODE} = 40 ] || { say "the code is not on origin: no start (Matt, Jan 1)"; exit 1; }; say "CODE helper/training-loop $CODE" | tee -a "$LOG"
value() { $PY -c 'import sys,tomllib; print(tomllib.load(open(sys.argv[1],"rb"))[sys.argv[2]])' "$F" "$1"; }
SERVER=$(basename "$(value server)"); STARTS=$(value starts_file); BEFORE_RL=$(head -1 "$P/grpo-measure-1/attempts/attempts.jsonl" | jq -r .weights.name)
updates() { [ -s "$O/log.jsonl" ] && tail -1 "$O/log.jsonl" | jq .update || echo 0; }
measure() {  # FOLDER WEIGHTS STARTS-OF: 0 if it is closed
  [ -e "$P/$1/attempts/CLOSED" ] && return 0; mkdir -p "$P/$1"; [ -e "$P/$1/STARTS.json" ] || cp "$P/$3/STARTS.json" "$P/$1/STARTS.json"
  say "measures $1 with $2"
  ( export RECORDINGS="$P/rl-starts-1/data" OPEN_TABLE_PLAY=1; rm -f rollouts_over rollouts_finish; $PY -W ignore add_starts.py "$SERVER" "$P/$1/STARTS.json" training > "add-$1.log" 2>&1
    SLOTS=32 WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh "$1" "$SERVER" "$2" 40 ) >> "$R-measures.log" 2>&1
  [ -e "$P/$1/attempts/CLOSED" ] || { say "MEASUREMENT $1 FAILED"; return 1; }
  say "MEASURED $1 with $2"; $PY grpo_measure.py "$3" "$1"; }
measure grpo-more-start "$BEFORE_RL" grpo-more-start || say "goes on without it"
tries=0
while :; do N=$(updates); NEXT=$(( (N / EVERY + 1) * EVERY ))
  if [ "$N" -gt 0 ] && [ $(( N % EVERY )) = 0 ]; then K=$(( N / EVERY )); M="${R/-/}-measure-$N"
    [ -s "$O/weights-$N/model.pt" ] || PYTHONPATH="$G/src" $PY -W ignore export_weights.py "$O" "$O/state.pt" "$N" 2>&1 | grep saved
    measure "$M" "$R/weights-$N" "grpo-measure-$(( (K - 1) % 2 + 1 ))" || exit 1
    measure "${R/-/}-more-$N" "$R/weights-$N" grpo-more-start || say "goes on without it"
    WON=$(jq -s '[.[]|select(.success==true)]|length' "$P/$M/attempts/attempts.jsonl"); [ "$WON" -le 94 ] && { say "GRPO ENDS: $WON of 156 after update $N"; exit 0; }; fi
  [ -e THERMAL-STOP ] && { say heat; exit 1; }
  # All training starts there are, made anew from what was played so far.
  PYTHONPATH="$G/src:$G/scripts:." $PY -W ignore rl_grpo2_lists.py "$STARTS" $((N + 1)) 2>&1 | grep -v objc >> "$R-lists.log" || say "the start list could not be made anew; the old one is used"
  $PY cool.py heat-play.jsonl & H=$!
  PYTHONPATH="$G/src" $PY -W ignore "$G/scripts/train_grpo.py" "$F" "$O" "$NEXT" "$PWD/THERMAL-STOP" 2>&1 | grep --line-buffered -v -e objc -e jitc >> "$LOG"; kill $H 2>/dev/null
  [ -e "$O/STOP" ] && { say "GRPO HELD after update $(updates)"; exit 1; }
  [ "$(updates)" -gt "$N" ] && tries=0 || { tries=$((tries + 1)); say "no finished update ($tries): $(grep -v render_worker "$LOG" | tail -3 | cut -c1-300)"; [ $tries -ge 3 ] && { say "GRPO GIVES UP"; exit 1; }; sleep 20; }
done
