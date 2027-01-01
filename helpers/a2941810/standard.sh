#!/bin/bash
# The standard test of every round (Matt and 262ce8a1, Dec 31): 90 grasps + 89 places from rest, 30 + 30 from poses as on his page, never-taught crowded piles, open table in the picture, 30 s; and his own order five times. usage: standard.sh SERVER WEIGHTS TAG [PID to wait for]
cd "$(dirname "$0")"; . ./env.sh; P="$LEGO_PLANNER/other-commands"; R=standard-$3
CODE=$(bash commit_code.sh "Code of the standard test $3" 2>/dev/null | tail -1); [ ${#CODE} = 40 ] || { say "the code is not on origin: no start (Matt, Jan 1)"; exit 1; }; say "CODE helper/training-loop $CODE"
unset ROWS THROUGH SEED STARTS NAME AHEAD KEEP EACH WEIGHTS HEAD
mkdir -p "$P/$R"; cp "$P/standard-30/EVALUATION-ONLY.txt" "$P/$R/"
$PY link_starts.py standard-30 && $PY link_starts.py matt-a053 || exit 1
[ ! -e "$P/matt-0305/STARTS.json" ] || $PY link_starts.py matt-0305 || exit 1
$PY standard_list.py "$P/$R/STARTS.json" || exit 1
export RECORDINGS="$P/rl-starts-1/data" OPEN_TABLE_PLAY=1
rm -f rollouts_over rollouts_finish; $PY -W ignore add_starts.py "$1" "$P/$R/STARTS.json" training > "add-$R.log" 2>&1
$PY standard_list.py "$P/$R/STARTS.json" "servers/$1/starts.json"
[ -n "$4" ] && while kill -0 "$4" 2>/dev/null; do sleep 1; done  # The starts are prepared beside what runs before; only the plays wait.
SLOTS=${SLOTS:-32} WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh "$R" "$1" "$2" 40 2>&1 | grep -v -e objc -e jitc; say "STANDARD $3 OVER"
