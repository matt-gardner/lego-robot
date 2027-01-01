#!/bin/bash
# Ends loop-1 right after the next logged step >= STEP: state, mean, log and draw list are kept in loop-1-fork-390. The server stays. Plays in the air are given up. usage: stop_at.sh STEP
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/loop-1"; F="$LEGO_ROOT/outputs/loop-1-fork-390"
while [ "$(tail -1 "$O/log.jsonl" | jq .step)" -lt "$1" ]; do sleep 1; done
touch "$O/END" "$O/STOP"; say "STOP ASKED after step $(tail -1 "$O/log.jsonl" | jq .step)"
for i in $(seq 240); do pgrep -f "/venv/bin/python (-W ignore )?loop.py " > /dev/null || break; sleep 3; done; sleep 10
pgrep -f "/venv/bin/python (-W ignore )?loop.py " > /dev/null && { say "STILL RUNNING"; exit 1; }
N=$(tail -1 "$O/log.jsonl" | jq .step); for i in $(seq 60); do grep -q "step-$N-mean made" follow-loop.log && break; sleep 3; done
cp -c "$O/state.pt" "$F/state-$N.pt"; cp -c "$O/log.jsonl" "$F/log-$N.jsonl"; cp -c "$O/fresh.json" "$F/fresh-$N.json"; cp -Rc "$LEGO_ROOT/outputs/loop-1-live/step-$N-mean" "$F/weights-$N-mean" || exit 1
rm -f "$O/END" "$O/STOP"; say "LOOP STOPPED after step $N, kept as fork"
