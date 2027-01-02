#!/bin/bash
# Stops a run of the one trainer after the update that is under way and starts it again at once, with code, list and settings as they lie here then. usage: grpo_again.sh RUN
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/$1"
touch "$O/STOP"; say "stops after the update under way"
while pgrep -f "^bash (grpo_run|grpo_go|grpo2_change).sh" > /dev/null; do sleep 2; done
tail -40 "$1.log" | grep -q "THE RUN ENDS" && { say "a guard holds it: no start"; exit 1; }; [ -e THERMAL-STOP ] && { say "heat: no start"; exit 1; }
rm -f "$O/STOP"; say "starts again after update $(tail -1 "$O/log.jsonl" | jq .update)"; exec bash grpo_go.sh "$1"
