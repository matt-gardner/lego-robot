#!/bin/bash
# Hands a running update of grpo-2 over between its play and its learning, so that new settings on main already learn from it (the tries are in played.pt; the next trainer finds them by the weights' identity). No play is lost.
# The loop that runs ends with HELD because of STOP; the next one must be started at once: it waits for the old one. usage: handover.sh UPDATE
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/grpo-2"; U=$1
until [ -e "$O/played.pt" ]; do [ "$(tail -1 "$O/log.jsonl" | jq .update)" -ge "$U" ] && { echo "too late: $U is learned already"; touch "$O/STOP"; exit 1; }; sleep 1; done
[ "$(jq .update "$O/now.json")" = "$U" ] || { echo "another update plays"; exit 1; }
touch "$O/STOP"; sleep 1; P=$(pgrep -f "^[^ ]*/venv/bin/python .*train_grpo\.py "); [ "$(echo $P | wc -w | tr -d ' ')" = 1 ] || { echo "not one trainer: $P"; exit 1; }
kill -INT "$P"; echo "$(date -u +%T) update $U: tries kept, trainer $P asked to end"
for i in $(seq 1 90); do kill -0 "$P" 2>/dev/null || { echo "$(date -u +%T) it ended"; exit 0; }; sleep 1; done; echo "IT STILL RUNS"
