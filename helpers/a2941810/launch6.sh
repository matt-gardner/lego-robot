# Round four, the safe one (coordinator, Dec 25, 22:35): from step 670, picture frozen, no turned scenes; opposite goals and closing. Ends early when grasps get worse or well turned hands turn at random.
# usage: launch6.sh stage VIEW-NAME | run        NAME: folder below outputs. STEPS: what fits; the rate falls by this planned end. "run" needs coordinator-said-go and gallery-said-free, both fresh.
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; . $W/env.sh; C=${CODE_DIR:-/Users/matt/lego-robot-next}; X="$LEGO_ROOT/outputs"
FROM="$X/${FROM:-entity-sft-corrections-2-same-model}"; TO="$X/${NAME:-entity-sft-corrections-4}"; STEPS=${STEPS:-450}
export PYTHONPATH="$C/src:$C/scripts"; cd "$C"
case $1 in
  stage) nice $PY -W ignore scripts/stage_rolling_continuation.py "$FROM" "$TO" --store "$LEGO_ROOT/data/sft" --home "$LEGO_ROOT" --box-to-base 0.78 --off-path 0.5 --steps-from-here $STEPS --score-every ${EVERY:-150} --keep-every ${EVERY:-150} \
      --corrections "$LEGO_ROOT/data/corrections/$2/sft" ${PER:-32} ${PULL:-1.33} ${GROUPS_:-4} 1 --corrections-closing ${CLOSING:-0.5} --corrections-at-decision 0.8 --corrections-newest 0.5 ${TURNED:+--corrections-turned $TURNED} \
      ${DEPTH_BETA:+--depth-beta $DEPTH_BETA} ${DEPTH_WEIGHT:+--depth-weight $DEPTH_WEIGHT} ${MASK_WEIGHT:+--mask-weight $MASK_WEIGHT} ${MASK_TO_BASE:+--mask-to-base $MASK_TO_BASE} \
      ${IMAGE_LAYERS:+--image-layers $IMAGE_LAYERS --image-rate ${IMAGE_RATE:-1e-5} --image-warmup 100} \
      --learning-rate-fall ${RATES:-3e-5 3e-6} --average-last 100 --micro-batch-size 8 --render-workers 2 --mps-limit-gb "${LIMIT_GB:-26}" --renderer-restart-gb 5 \
      --stop-if-worse 1.0 --stop-if-grasps-worse 0.15 --stop-if-unsteady 1.5 \
      --panels steady=$W/panels/steady.pkl far=$W/panels/goal-far.pkl near=$W/panels/goal-near.pkl 2>&1 | grep -v objc ;;
  run) for f in coordinator-said-go gallery-said-free; do [ -e "$W/$f" ] || { echo "missing: $f"; exit 1; }; done
      exec $PY scripts/sync_gpu_dashboard.py --local --launch-command "$TO/prepared.json" --output "$TO" --job-id "$(basename "$TO")" ;;
esac
