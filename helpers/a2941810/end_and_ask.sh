#!/bin/bash
# Agreed with 262ce8a1 (Dec 30 20:50Z): ends night-2 at 20:57Z with state and mean kept, then the learn-by-heart test of the goal's direction. usage: end_and_ask.sh
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/night-2"
while [ "$(date -u +%H%M)" -lt 2057 ]; do sleep 5; done
touch "$O/END" "$O/STOP"; say "night-2 is told to end"
while pgrep -f "lessons.py $O" > /dev/null || pgrep -f "night_run.sh night-2" > /dev/null; do sleep 3; done
say "night-2 ended: $(tail -1 "$O/log.jsonl" | jq -c '{step,at}')"
"$PY" -W ignore export_state.py night-2 2>&1 | grep -e saved -e there -e Error
while pgrep -f "render_turns.sh|turn_render.py" > /dev/null; do sleep 3; done
"$PY" -W ignore goal_by_heart.py "night-2/$(basename "$(ls -dt "$O"/weights-*-mean | head -1)" -mean)" goal-by-heart.jsonl 2>&1 | grep --line-buffered -v -e objc -e jitc
say "THE TEST IS OVER"
