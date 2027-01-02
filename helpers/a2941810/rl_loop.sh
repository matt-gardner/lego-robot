#!/bin/bash
# THE loop of an RL run: main's code only (checkout $CODES/run-main, brought to origin/main at each start), one trainer (so101.grpo), one settings file (configs/RUN.toml).
# After updates 25, 50, 75 ... the raw weights play the fixed tasks: the old 39 x 4, from 50 on twice, with the seeds of grpo-measure-1 and -2; then, counted apart, the pushes and views of grpo-more-start x 4.
# Ends after 94 of 156 or less on the old tasks (the mean of both), when a guard holds it, by heat, or with STOP in the run folder (after the update). Goes on where it broke off.
# usage: rl_loop.sh RUN      New code, list or settings: touch STOP in $LEGO_ROOT/outputs/RUN and start this again at once; it waits for the old one to end.
cd "$(dirname "$0")"; unset DRY OPEN_TABLE_PLAY; . ./env.sh; R=$1; G="$CODES/run-main"; F="$G/configs/$R.toml"; O="$LEGO_ROOT/outputs/$R"; P="$LEGO_PLANNER/other-commands"; LOG="$R.log"; EVERY=25; export CODE="$G"
mkdir -p "$O"
while [ -n "$(pgrep -f "^bash (grpo_loop|rl_loop).sh" | grep -v -x -e $$ -e $BASHPID)" ]; do sleep 2; done
tail -40 "$LOG" | grep -q "THE RUN ENDS" && { say "a guard holds it: no start"; exit 1; }; [ -e THERMAL-STOP ] && { say "heat: no start"; exit 1; }; rm -f "$O/STOP"
pgrep -f "^[^ ]*/venv/bin/python .*(rl_sft|train_grpo|fast_mix2)\.py " > /dev/null && { say "another trainer of mine runs"; exit 1; }
git -C "$G" fetch -q origin; [ -z "$(git -C "$G" status --porcelain -- src scripts configs)" ] && git -C "$G" checkout -q --detach origin/main || { say "$G has changes that are not on main: no start"; exit 1; }
[ -e "$F" ] || { say "no settings $F"; exit 1; }; say "CODE main $(git -C "$G" rev-parse HEAD)" | tee -a "$LOG"; bash commit_code.sh "Scripts around the RL run $R" > /dev/null 2>&1 || say "the scripts around it are not on origin"
value() { $PY -c 'import sys,tomllib; print(tomllib.load(open(sys.argv[1],"rb"))[sys.argv[2]])' "$F" "$1"; }
SERVER=$(basename "$(value server)"); STARTS=$(value starts_file)
updates() { [ -s "$O/log.jsonl" ] && tail -1 "$O/log.jsonl" | jq .update || echo 0; }
measure() {  # FOLDER WEIGHTS STARTS-OF: 0 if it is closed
  [ -e "$P/$1/attempts/CLOSED" ] && return 0; mkdir -p "$P/$1"; [ -e "$P/$1/STARTS.json" ] || cp "$P/$3/STARTS.json" "$P/$1/STARTS.json"
  say "measures $1 with $2"
  ( export RECORDINGS="$P/rl-starts-1/data" OPEN_TABLE_PLAY=1; rm -f rollouts_over rollouts_finish; $PY -W ignore add_starts.py "$SERVER" "$P/$1/STARTS.json" training > "add-$1.log" 2>&1
    SLOTS=32 WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh "$1" "$SERVER" "$2" 40 ) >> "$R-measures.log" 2>&1
  [ -e "$P/$1/attempts/CLOSED" ] || { say "MEASUREMENT $1 FAILED"; return 1; }
  say "MEASURED $1 with $2"; $PY grpo_measure.py "$3" "$1"; }
tries=0
while :; do N=$(updates); NEXT=$(( (N / EVERY + 1) * EVERY ))
  if [ "$N" -gt 0 ] && [ $(( N % EVERY )) = 0 ]; then M="${R/-/}-measure-$N"; PLAYS="$R/weights-$N"
    measure "$M" "$PLAYS" grpo-measure-1 || exit 1; MANY=1
    [ "$N" -ge 50 ] && { measure "$M-b" "$PLAYS" grpo-measure-2 || exit 1; MANY=2; }
    measure "${R/-/}-more-$N" "$PLAYS" grpo-more-start || say "goes on without it"
    WON=$(cat "$P/$M"/attempts/attempts.jsonl "$P/$M-b"/attempts/attempts.jsonl 2>/dev/null | jq -s '[.[]|select(.success==true)]|length'); [ "$WON" -le $((94 * MANY)) ] && { say "GRPO ENDS: $WON of $((156 * MANY)) after update $N"; exit 0; }; fi
  [ -e THERMAL-STOP ] && { say heat; exit 1; }
  # All training starts there are, made anew from what was played so far.
  PYTHONPATH="$G/src:$G/scripts:." $PY -W ignore rl_grpo2_lists.py "$STARTS" $((N + 1)) 2>&1 | grep -v objc >> "$R-lists.log" || say "the start list could not be made anew; the old one is used"
  $PY cool.py heat-play.jsonl & H=$!
  PYTHONPATH="$G/src" $PY -W ignore "$G/scripts/train_grpo.py" "$F" "$O" "$NEXT" "$PWD/THERMAL-STOP" 2>&1 | grep --line-buffered -v -e objc -e jitc >> "$LOG"; kill $H 2>/dev/null
  [ -e "$O/STOP" ] && { say "GRPO HELD after update $(updates)"; exit 1; }
  [ "$(updates)" -gt "$N" ] && tries=0 || { tries=$((tries + 1)); say "no finished update ($tries): $(grep -v render_worker "$LOG" | tail -3 | cut -c1-300)"; [ $tries -ge 3 ] && { say "GRPO GIVES UP"; exit 1; }; sleep 20; }
done
