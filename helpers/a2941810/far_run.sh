#!/bin/bash
# The standard test of one model, then the far test (262ce8a1, Jan 1 16:25Z) of two, same starts and seeds, all on one server. usage: far_run.sh SERVER WEIGHTS TAG OTHER-WEIGHTS OTHER-TAG
cd "$(dirname "$0")"; . ./env.sh; P="$LEGO_PLANNER/other-commands"
if [ "$ONLY_FAR" != 1 ]; then bash standard.sh "$1" "$2" "$3" > "standard-$3.log" 2>&1; grep -q "STANDARD $3 OVER" "standard-$3.log" || { say "standard test not over"; exit 1; }; fi
export RECORDINGS="$P/rl-starts-1/data" OPEN_TABLE_PLAY=1
for pair in "$5 $4" "$3 $2"; do set -- "$1" "$2" "$3" "$4" "$5" $pair; T=far-$6; mkdir -p "$P/$T"; cp "$P/far-test-1/EVALUATION-ONLY.txt" "$P/far-test-1/STARTS.json" "$P/$T/"
  rm -f rollouts_over rollouts_finish; $PY -W ignore add_starts.py "$1" "$P/$T/STARTS.json" training > "add-$T.log" 2>&1; tail -1 "add-$T.log" | cut -c1-300
  SLOTS=32 WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh "$T" "$1" "$7" 30 2>&1 | grep -v -e objc -e jitc; say "FAR $6 OVER"; done
say "ALL PLAYS OVER"
