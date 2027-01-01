#!/bin/bash
# A round of own plays for the mining loop: waits for PID, prepares NAME's starts on SERVER, plays them. Training piles, never a score.
# usage: loop_play.sh NAME SERVER WEIGHTS MINUTES [PID]
cd "$(dirname "$0")"; . ./env.sh; P="$LEGO_PLANNER/other-commands"
[ -n "$5" ] && while kill -0 "$5" 2>/dev/null; do sleep 2; done
unset ROWS THROUGH SEED STARTS NAME AHEAD KEEP EACH WEIGHTS HEAD
export RECORDINGS="$P/rl-starts-1/data"
rm -f rollouts_over; say "preparing $1"; $PY -W ignore add_starts.py "$2" "$P/$1/STARTS.json" training 2>&1 | grep -v -e objc -e jitc > "add-$1.log"; tail -1 "add-$1.log" | cut -c1-400
SLOTS=${SLOTS:-48} WORKERS=4 MOST=${MOST:-16} LIMIT=34 bash play_round.sh "$1" "$2" "$3" "$4" 2>&1 | grep -v -e objc -e jitc; say "LOOP PLAY $1 OVER"
