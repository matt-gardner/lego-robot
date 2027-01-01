#!/bin/bash
# The lessons alone, from turn-mix-7. usage: lessons_run.sh NAME      ends after the step: touch $LEGO_ROOT/outputs/NAME/STOP
cd "$(dirname "$0")"; . ./env.sh; N=$1; O="$LEGO_ROOT/outputs/$N"; mkdir -p "$O"; rm -f "$O/STOP"; [ -e THERMAL-STOP ] && exit 1
pgrep -f "^[^ ]*/venv/bin/python .*(rl_sft|fast_mix2|lessons).py " > /dev/null && { say "another one of mine runs"; exit 1; }
. ./rl-options.sh; unset SFT_RATE IMAGE_RATE  # The rates are set by the step here.
export WEIGHTS=turn-mix-7/training/averaged HEAD=mix-dry/training/averaged/mask_head.pt CORRECTION_WORKERS=2 TURNS_LIVE=2 LESSONS_AHEAD=8 TURNS_AHEAD=8  # No play renders beside it: two renderers for what takes longest.
$PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
say "lessons alone: $N, $CORRECTIONS" | tee -a "$N.log"
$PY -W ignore lessons.py "$O" 2>&1 | grep --line-buffered -v -e objc -e jitc >> "$N.log"
say "LESSONS RUN OVER" | tee -a "$N.log"; tail -5 "$N.log" | cut -c1-600
