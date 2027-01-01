#!/bin/bash
# Stops grpo-2 cleanly after update LAST and starts it again at once, with the code and options as they lie here then. usage: grpo2_again.sh LAST SERVER ENGINE-SHA256
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/grpo-2"; updates() { tail -1 "$O/log.jsonl" | jq .update; }
until [ "$(updates)" -ge $(( $1 - 1 )) ]; do sleep 3; done
touch "$O/STOP"; say "stops after update $(( $(updates) + 1 ))"
while pgrep -f "^bash grpo2.sh" > /dev/null; do sleep 3; done
[ "$(updates)" -ge "$1" ] || { say "ended at update $(updates), not as planned: no start"; exit 1; }
[ -e rl-HOLD ] && { say "a guard holds it: no start"; exit 1; }; [ -e THERMAL-STOP ] && { say "heat: no start"; exit 1; }
rm -f "$O/STOP"; say "starts again after update $(updates)"; exec bash grpo2.sh "$2" "$3"
