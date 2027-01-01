#!/bin/bash
# The RL + planner lessons run, from its last state. usage: rl_run.sh UPDATES [SFT_STEPS]      stops after an update: touch $LEGO_ROOT/outputs/rl-sft-1/STOP
cd "$(dirname "$0")"; . ./env.sh; N=${NAME:-rl-sft-2}; O="$LEGO_ROOT/outputs/$N"; mkdir -p "$O"; rm -f "$O/STOP"; [ -e THERMAL-STOP ] && exit 1
pgrep -f "^[^ ]*/venv/bin/python .*(rl_sft|fast_mix2).py " > /dev/null && { say "another one of mine runs"; exit 1; }
$PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
export UPDATES=$1 SFT_STEPS=${2:-10} WEIGHTS=${WEIGHTS:-turn-mix-7/training/averaged} HEAD=${HEAD:-mix-dry/training/averaged/mask_head.pt} CORRECTIONS=${CORRECTIONS:-round-rl1} RECORDINGS="$LEGO_PLANNER/other-commands/rl-starts-1/data" SLOTS=${SLOTS:-20} WORKERS=${WORKERS:-3} LIMIT=1000
$PY -W ignore rl_sft.py "$O" "$E/${SERVER:-rl-6-train}" "${STARTS:-$LEGO_PLANNER/other-commands/rl-starts-1/STARTS.json}" 2>&1 | grep --line-buffered -v -e objc -e jitc >> "$N.log"
say "RL RUN OVER" | tee -a "$N.log"
