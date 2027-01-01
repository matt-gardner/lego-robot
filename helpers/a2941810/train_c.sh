#!/bin/bash
# Training C of the mining loop (coordinator, Dec 31): lessons mostly from states in which the model itself was wrong. usage: train_c.sh NAME WEIGHTS "UNTIL UTC"
# First sees that the set and wrong-keys.json belong together. Of the loss: corrections 59%, two thirds of them from its own wrong states (as far as there are enough: each at most ~8 times in 640 steps).
cd "$(dirname "$0")"; . ./env.sh; . ./rl-options.sh
[ "$(jq -r .set wrong-keys.json)" = "$CORRECTIONS" ] || { say "wrong-keys.json is not for $CORRECTIONS"; exit 1; }
grep -q "^export COURSE_C=1" rl-options.sh || cat >> rl-options.sh <<'E'
export COURSE_C=1  # Dec 31 16:2xZ, training C.
export CORRECTED=48 WRONG=32 PAIRS=1 ACT_NOW=1 MOVE_FIRST=2 ACT_NOW_PLACE=2 ELSEWHERE_GRASP=2 ELSEWHERE_PLACE=1 DONE_STAYS=.3 WRONG_EACH=60 TOLD_PLACES=.5
E
export COURSE_WEIGHTS='{"ordinary": 0.6, "corrections": 1.9, "turn": 0.5, "push": 0.2}' COURSE_PEAK=${PEAK_C:-5e-5} COURSE_LAST=${LAST_C:-2e-5} HOLD_C=.8 MEAN_C=150
export DISTANCE=1 NEW_PART=30 IMAGE_LAYERS=12 MIX_POOL=mix-live-3 TURNS_SET=turns-live-3 NIGHT_SEED=${SEED_C:-15} GB=34
exec bash night_run.sh "$1" "$2" "$3"
