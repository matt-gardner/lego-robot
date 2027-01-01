#!/bin/bash
# The fixed short play (short_list.py) with one model. Alone on the GPU. usage: short_play.sh FOLDER WEIGHTS-BELOW-OUTPUTS [MINUTES=8]
cd "$(dirname "$0")"; . ./env.sh; umask 022; P="$LEGO_PLANNER/other-commands"
while pgrep -f "play_round.sh" > /dev/null; do sleep 1; done
for i in $(seq 1 40); do gpu_busy > /dev/null || break; sleep 1; done; gpu_busy && { say "GPU busy"; exit 1; }
[ -d "$P/$1" ] || $PY short_list.py "$1" || exit 1
bash play_round.sh "$1" sft-heaps-11 "$2" "${3:-8}"
