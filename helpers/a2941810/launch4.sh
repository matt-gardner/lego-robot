# Round three: ~450 steps from step 670's full state, with the newest corrections and with the image parts (Matt, Dec 25, 18:17: "yes, this plan sounds reasonable"). usage: launch4.sh stage VIEW-NAME | run
# "run" ONLY after the coordinator's go with the final list (file coordinator-said-go) and the Gallery's fresh "memory free" (file gallery-said-free). MICRO=8 is the fallback above 32 GB.
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; C=/Users/matt/lego-robot-turned; X="$LEGO_ROOT/outputs"; D="$LEGO_ROOT"
FROM="$X/entity-sft-corrections-2-same-model"; TO="$X/${NAME:-entity-sft-corrections-3-image}"
export PYTHONPATH=$C/src:$C/scripts; cd $C
case $1 in
  stage) nice $PY -W ignore scripts/stage_rolling_continuation.py "$FROM" "$TO" --store "$D/data/sft" --home "$D" --box-to-base 0.78 --off-path 0.5 --steps-from-here 450 --score-every 225 --keep-every 225 \
      --corrections "$D/data/corrections/$2/sft" 16 0.5 2 1 --corrections-closing 0.3 --corrections-at-decision 0.8 --corrections-turned 1 --corrections-newest 0.5 \
      --learning-rate-fall 3e-5 3e-6 --average-last 200 --micro-batch-size ${MICRO:-16} --render-workers 2 --mps-limit-gb "${LIMIT_GB:-24}" --renderer-restart-gb ${RESTART_GB:-5} \
      --image-layers 4 --image-rate 1e-5 --image-warmup 50 --stop-if-worse 0.5 \
      --panels training=$W/panels/training.pkl validation=$W/panels/validation.pkl 2>&1 | grep -v objc ;;
  run) for f in coordinator-said-go gallery-said-free; do [ -e "$W/$f" ] || { echo "missing: $f"; exit 1; }; done
      exec $PY scripts/sync_gpu_dashboard.py --local --launch-command "$TO/prepared.json" --output "$TO" --job-id "$(basename "$TO")" ;;
esac
