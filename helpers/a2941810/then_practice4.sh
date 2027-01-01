#!/bin/bash
# practice-4 as soon as practice-3 is closed: prepare its starts, play, and stop early with enough failures. usage: then_practice4.sh PID-OF-PRACTICE-3
cd "$(dirname "$0")"; . ./env.sh; P="$LEGO_PLANNER/other-commands"
while kill -0 "$1" 2>/dev/null; do sleep 2; done
[ -e "$P/practice-3/attempts/CLOSED" ] || { say "practice-3 is NOT closed: practice-4 not begun"; exit 1; }
[ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }
say "preparing practice-4"; $PY -W ignore add_starts.py rl-13-train "$P/practice-4/STARTS.json" training 22:15 2>&1 | grep -v -e objc -e jitc > add-practice-4.log; tail -1 add-practice-4.log | cut -c1-300
unset SEED STARTS NAME AHEAD KEEP EACH WEIGHTS HEAD; rm -f rollouts_over "ready-practice-4.json"
( until [ -s ready-practice-4.json ]; do sleep 1; done; sleep 3; exec $PY enough_failures.py practice-4 25 ) & N=$!
export RECORDINGS="$P/rl-starts-1/data"  # Its recordings lie only there.
SLOTS=24 WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh practice-4 rl-13-train night-2/weights-1006-mean 30
kill $N 2>/dev/null; say "PRACTICE-4 OVER"
