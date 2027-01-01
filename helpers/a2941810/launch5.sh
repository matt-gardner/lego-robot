# Round four, the decisive one for the turn (coordinator, Dec 25, 20:50): 32 ordinary + 4 turned scenes (16) + 16 other corrections, weight 1.33. usage: launch5.sh receipt | stage VIEW-NAME | run
# FROM: folder below outputs whose full state it continues. STEPS: what fits; the rate falls by this planned end. "run" needs coordinator-said-go and gallery-said-free, both fresh.
# Extension of at most 100 steps at half the high rate (coordinator, 20:45): FROM=<this round>/training NAME=... STEPS=100 EVERY=50 RATES="5e-5 5e-5" IMAGE_RATE=1.5e-5 WARMUP=0
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; C=/Users/matt/lego-robot-next; X="$LEGO_ROOT/outputs"; D="$LEGO_ROOT"
FROM="$X/${FROM:?}"; TO="$X/${NAME:-entity-sft-corrections-4-turn}"; STEPS=${STEPS:-330}
export PYTHONPATH=$C/src:$C/scripts; cd $C
case $1 in
  receipt) nice $PY -W ignore scripts/publish_entity_checkpoint_receipt.py "$FROM" 2>&1 | grep -v objc ;;
  stage) nice $PY -W ignore scripts/stage_rolling_continuation.py "$FROM" "$TO" --store "$D/data/sft" --home "$D" --box-to-base 0.78 --off-path 0.5 --steps-from-here $STEPS --score-every ${EVERY:-150} --keep-every ${EVERY:-150} \
      --corrections "$D/data/corrections/$2/sft" 32 1.33 2 1 --corrections-closing 0.5 --corrections-at-decision 0.8 --corrections-turned 4 --corrections-newest 0.5 \
      --learning-rate-fall ${RATES:-1e-4 1e-5} --rate-hold 0.6 --average-last 100 --micro-batch-size 8 --render-workers 2 --mps-limit-gb "${LIMIT_GB:-26}" --renderer-restart-gb 5 \
      --image-layers 4 --image-rate ${IMAGE_RATE:-3e-5} --image-warmup ${WARMUP:-50} --stop-if-worse 1.0 \
      --panels training=$W/panels/training.pkl validation=$W/panels/validation.pkl 2>&1 | grep -v objc ;;
  run) for f in coordinator-said-go gallery-said-free; do [ -e "$W/$f" ] || { echo "missing: $f"; exit 1; }; done
      exec $PY scripts/sync_gpu_dashboard.py --local --launch-command "$TO/prepared.json" --output "$TO" --job-id "$(basename "$TO")" ;;
esac
