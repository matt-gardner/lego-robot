# Stages a run with the seen-box inputs. usage: STEPS=.. EVERY=.. AVERAGE=.. ERRORS=json stage_seen.sh NAME PARENT CORRECTIONS-SET ORDINARY-STORE START-SCORES|-      Starts nothing.
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; X="$LEGO_ROOT/outputs"
. ./big-settings.sh 16; export TURNED=0 CLOSING=0.5; export MASK_TO_BASE=${PULL_MASK:-$MASK_TO_BASE}
export CODE_DIR="$CODES/${CODE_NAME:-code-seen}" PER=${PER_:-$PER} PULL=${PULL_:-$PULL} WORKERS=${WORKERS_:-$WORKERS} STEPS=${STEPS_:?} EVERY=${EVERY_:?} AVERAGE=${AVERAGE_:?} GRASPS_WORSE=${GRASPS_:-0.25}
[ -e "$X/$1/training/sft_training.json" ] && { echo "$1 has begun already"; exit 1; }
[ -e "$X/$1" ] && rm -r "$X/$1"
C=$CODE_DIR; export PYTHONPATH="$C/src:$C/scripts"; cd "$C"
nice $PY -W ignore scripts/stage_rolling_continuation.py "$X/$2" "$X/$1" --store "$4" --new-recordings --home "$LEGO_ROOT" --box-to-base 0.78 --off-path 0.5 --steps-from-here $STEPS --score-every $EVERY --keep-every ${KEEP_:-$EVERY} \
  --seen-command "$ERRORS" --goal-mask-weight ${GOAL_MASK:-0.2} --blind-grasps "$BLIND/${BLIND_KIND}corrections.json" "$BLIND/${BLIND_KIND}ordinary.json" --seen-frames "$BLIND/${BLIND_KIND}heldout.json" \
  --corrections "$LEGO_ROOT/data/corrections/$3/sft" $PER $PULL $GROUPS_ $WORKERS --corrections-closing $CLOSING --corrections-at-decision 0.8 --corrections-newest 0.5 --corrections-turned $TURNED ${RESERVED:+--corrections-reserved $RESERVED} ${INSTEAD:+--corrections-instead "$INSTEAD"} \
  --depth-beta $DEPTH_BETA --depth-weight $DEPTH_WEIGHT --mask-weight $MASK_WEIGHT --mask-to-base $MASK_TO_BASE --mask-far ${MASK_FAR_:-0} --mask-to-images $MASK_TO_IMAGES --image-layers $IMAGE_LAYERS --image-rate ${IMAGE_RATE_:-1e-5} --image-warmup 100 ${PICTURE_PATH_:+--picture-path $PICTURE_PATH_} \
  --learning-rate-fall ${RATES:-3e-5 3e-6} --average-last $AVERAGE --micro-batch-size 8 --render-workers 2 --mps-limit-gb $LIMIT_GB --renderer-restart-gb $RENDERER_GB \
  --stop-if-worse 1.0 --stop-if-grasps-worse $GRASPS_WORSE --stop-if-unsteady ${UNSTEADY_:-1.5} --stop-on-average \
  --panels ${PANELS-steady=$W/panels/steady.pkl far=$W/panels/goal-far.pkl near=$W/panels/goal-near.pkl} 2>&1 | grep -v objc
[ "$5" = - ] || cp "$5" "$X/$1/training/start_scores.json"
$PY -c "import json,sys; a=json.load(open('$X/$1/prepared.json'))['argv']; print(' '.join(a))"
