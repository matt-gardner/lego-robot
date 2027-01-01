#!/bin/bash
# Block part 2: the fast mixed training. usage: mix_train.sh NAME UNTIL(HH:MM UTC) "MORE_TURNS files"      other settings by environment, see fast_mix.py
cd "$(dirname "$0")"; . ./env.sh; gpu_busy && { say "GPU busy"; exit 1; }; pgrep -f "dump_light|turn_render|fast_mix" > /dev/null && { say "another one of mine runs"; exit 1; }; [ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }; rm -f mix_stop
$PY cool.py "heat-$1.jsonl" & H=$!; trap 'kill $H 2>/dev/null' EXIT; say "TRAINING BEGINS"
UNTIL=$2 MORE_TURNS="$3" PYTHONUNBUFFERED=1 $PY -W ignore "${SCRIPT:-fast_mix.py}" train "${FOLDER:-mix-windows}" "$1" 2>&1 | grep --line-buffered -v -e objc -e jitc; say "TRAINING OVER"
