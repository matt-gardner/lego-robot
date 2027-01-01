#!/bin/bash
# After a look of night-3: begin anew at once (its memory climbs after every look), and measure while it loads. usage: after_look.sh STEP
cd "$(dirname "$0")"; . ./env.sh; N=$1; L="$LEGO_ROOT/outputs/night-3/log.jsonl"
until grep "\"step\": $N," "$L" | grep -q panel_mean; do sleep 5; [ -e THERMAL-STOP ] && exit 1; done
touch "$LEGO_ROOT/outputs/night-3/STOP"; date -u
grep "\"step\": $N," "$L" | jq -c '{panel,panel_mean}|to_entries[]|[.key,.value.closes_on_time,.value.closes_too_early,.value.turn_share,.value.push.short_comes_back,.value.push.done_comes_back,.value.push.parts["short, at the piece"].leaves,.value.push.parts["done, at the piece"].leaves,.value.push.at_the_piece]'
until tail -n 3 night-3.log | grep -q "LESSONS ENDED\|night run"; do sleep 3; done
export PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:."
"$PY" -W ignore two_goal_panel.py raw=night-3/weights-$N mean=night-3/weights-$N-mean 2>&1 | grep -e gap -e Error | cut -c1-250
"$PY" -W ignore aside_panel.py mean=night-3/weights-$N-mean raw=night-3/weights-$N 2>&1 | grep -e degrees -e Error
"$PY" -W ignore leaves_after_push.py mean=night-3/weights-$N-mean raw=night-3/weights-$N 2>&1 | grep -e short -e missing -e Error | cut -c1-1500
date -u
