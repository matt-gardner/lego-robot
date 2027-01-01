#!/bin/bash
# A stop of loop-1 that loses no play: what flies ends beside the lessons (DRAIN), then it saves and ends; then the GPU test of the way down; then the loop again, in this same job. usage: drain_restart.sh SERVER ENGINE_SHA256
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/loop-1"; A="$LEGO_PLANNER/loop/plays/attempts.jsonl"
export LEGO_ROOT LEGO_PLANNER CODES PYTORCH_ENABLE_MPS_FALLBACK=0; quiet() { grep --line-buffered -v -e objc -e jitc -e WARN -e Reduc -e "Loading w"; }
say "DRAIN"; touch "$O/DRAIN"; last=$(wc -l < "$A"); since=$(date +%s); began=$since
quiet_for=0
while :; do sleep 2; now=$(wc -l < "$A"); [ "$now" != "$last" ] && { last=$now; since=$(date +%s); }
  n=$(ls "$E/$1" | grep -c "^seen\|^act"); [ "$n" = 0 ] && quiet_for=$((quiet_for + 1)) || quiet_for=0
  [ $quiet_for -ge 60 ] && [ $(($(date +%s) - since)) -gt 120 ] && break   # Two minutes without one open request or finished play: nobody flies any more.
  [ $(($(date +%s) - began)) -gt 2700 ] && { say "after 45 min some still fly"; break; }; done
say "drained, $last plays in all"; touch "$O/END" "$O/STOP"
for i in $(seq 120); do pgrep -f "/venv/bin/python (-W ignore )?loop.py " > /dev/null || break; sleep 5; done; sleep 8
pgrep -f "/venv/bin/python (-W ignore )?loop.py " > /dev/null && { say "still running, nothing done"; exit 1; }
( export PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:."; for w in night-3/weights-3280-mean c-1/weights-492-mean; do "$PY" -W ignore way_down.py ask $w 2>&1 | quiet; done; "$PY" way_down.py compare night-3/weights-3280-mean c-1/weights-492-mean 2>&1 | quiet )
rm -f "$O/DRAIN" "$O/END" "$O/STOP"; say "LOOP AGAIN"
exec bash loop_c.sh loop-1 c-1/weights-492-mean "2027-01-01 05:30" "$1" "$2"
