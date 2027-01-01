# The last 330 steps of round two, in a folder of their own; the step-670 weights stay. usage: launch3.sh receipt | stage | run       "run" ONLY after Matt chose to finish (file matt-said-finish) and the Gallery's fresh confirmation.
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; C=/Users/matt/lego-robot-sft-next; X="$D/outputs"; FROM="$X/entity-sft-corrections-2-same-model"; TO="$X/entity-sft-corrections-2-last-330"
export PYTHONPATH=$C/src:$C/scripts; cd $C
case $1 in
  receipt) nice $PY -W ignore scripts/publish_entity_checkpoint_receipt.py "$FROM" 2>&1 | grep -v objc ;;
  # Without --corrections: the run has them already, and naming them again would start their order anew and repeat its first 330 batches.
  stage) nice $PY -W ignore scripts/stage_rolling_continuation.py "$FROM" "$TO" --store "$D/data/sft" --home "$D" --box-to-base 0.78 --off-path 0.5 --steps-from-here 330 --score-every 330 --keep-every 330 2>&1 | grep -v objc ;;
  run) [ -e "$W/matt-said-finish" ] || { echo "no yes from Matt noted for the last 330 steps"; exit 1; }; exec $PY scripts/sync_gpu_dashboard.py --local --launch-command "$TO/prepared.json" --output "$TO" --job-id "$(basename "$TO")" ;;
esac
