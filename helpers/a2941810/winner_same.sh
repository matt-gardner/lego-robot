#!/bin/bash
# R4's play ends at AT, then the winner on the same list: same order, numbers and seeds. usage: winner_same.sh AT(HHMM UTC) MINUTES
cd "$(dirname "$0")"; . ./env.sh; P="$LEGO_PLANNER/other-commands"; while [ "$(date -u +%H%M)" -lt "$1" ]; do sleep 1; done; touch rollouts_finish; say "R4's play ends"
until [ -e "$P/dagger-4/attempts/CLOSED" ]; do sleep 1; pgrep -f "play_round.sh dagger-4 " > /dev/null || break; done; sleep 6; [ -e "$P/dagger-4/attempts/CLOSED" ] || { say "not closed"; exit 1; }
umask 022; mkdir -p "$P/dagger-4-winner"; cp "$P/dagger-4/STARTS.json" "$P/dagger-4-winner/STARTS.json"
for i in $(seq 1 30); do gpu_busy > /dev/null || break; sleep 1; done; bash play_round.sh dagger-4-winner sft-heaps-11 clean-corrections/training/averaged "$2"
