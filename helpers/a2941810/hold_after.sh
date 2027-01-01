#!/bin/bash
# Sets the hold once cycle N has begun, so the run ends after update N. usage: hold_after.sh N
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/rl-sft-2"; P=$(($1 - 1))
until tail -1 "$O/log.jsonl" | grep -q "^{\"update\": $P,"; do sleep 3; done
sleep 100; touch rl-HOLD "$O/STOP"; say "hold and stop set, ends after update $1" >> rl-forever.log
