#!/bin/bash
# After the winner's short play: new scenes and windows, then the corrected training. usage: then_train.sh UNTIL(HH:MM UTC)
cd "$(dirname "$0")"; . ./env.sh
while pgrep -f "short_play.sh short-winner" > /dev/null; do sleep 1; done
[ -e "$LEGO_PLANNER/other-commands/short-winner/attempts/CLOSED" ] || say "the short play did not close"
for i in $(seq 1 60); do gpu_busy > /dev/null || break; sleep 1; done
bash mix_next2.sh turns-round5 "$1"
