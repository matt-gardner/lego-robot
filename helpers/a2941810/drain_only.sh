#!/bin/bash
# A stop of loop-1 that loses no play: what flies ends beside the lessons (DRAIN), then it saves and ends. The server stays. usage: drain_only.sh SERVER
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
sleep 8; rm -f "$O/DRAIN" "$O/END" "$O/STOP"; say "LOOP STOPPED after step $(tail -1 "$O/log.jsonl" | jq .step)"
