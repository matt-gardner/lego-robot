#!/bin/bash
# One small real cycle of the RL test (4 tasks x 8 tries, 5 lessons), to see that the several steps work with the real model. Its weights are thrown away. The night's keeper must be off.
# usage: rl_dry.sh WEIGHTS-BELOW-OUTPUTS SET      e.g. rl_dry.sh night-1/weights-1200-mean round-rl31
cd "$(dirname "$0")"; . ./env.sh; . ./rl-test-options.sh
export NAME=rl-dry STARTS_EACH=4 WEIGHTS=$1 HEAD=$1/mask_head.pt CORRECTIONS=$2 NEWEST=.8 UPRIGHT=.75 UPRIGHT_TURNED=.5 SERVER=rl-13-train KEEP=100
[ -s "$LEGO_ROOT/outputs/$1/model.pt" ] && [ -s "$LEGO_ROOT/outputs/$1/mask_head.pt" ] && [ -d "$LEGO_ROOT/data/corrections/$2/sft" ] && [ -d "blind-$2" ] || { say "missing: $1 or $2"; exit 1; }
[ -e "$LEGO_ROOT/outputs/$NAME/state.pt" ] && { say "$NAME has run already"; exit 1; }
say "RL DRY begins"; bash rl_run.sh 1 5
grep -v -e render_worker -e '^$' "$NAME.log" | tail -4 | cut -c1-400
tail -1 "$LEGO_ROOT/outputs/$NAME/log.jsonl" | jq '{success,kinds,lost,refused:.why,applied,collect_s,learn_s,update_s,ratio_outside_clip,change_mean,learning_rate,next_learning_rate,steps,passes,path,lessons_moved,panel_after_rl,panel,panel_mean,graphics_held_gb,footprint_gb,start_s}'; say "RL DRY over"
