# Round two. usage: launch2.sh receipt | stage DEST CORRECTIONS-FOLDER | run DEST       "run" ONLY with Matt's yes, the Gallery paused, 21f1f7ff, 05e6eddd and the storage session told.
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; C=/Users/matt/lego-robot-sft-next; X="$D/outputs"; FROM="$X/entity-sft-corrections-1"
export PYTHONPATH=$C/src:$C/scripts; cd $C
case $1 in
  receipt) nice $PY -W ignore scripts/publish_entity_checkpoint_receipt.py "$FROM" 2>&1 | grep -v objc ;;
  stage) nice $PY -W ignore scripts/stage_rolling_continuation.py "$FROM" "$2" --store "$D/data/sft" --home "$D" --box-to-base 0.78 --off-path 0.5 --corrections "$3/sft" 16 0.5 2 2 --corrections-closing 0.3 --corrections-at-decision 0.8 --same-state "$D/data/corrections/round-1-evaluation/sft" --steps-from-here 1000 --score-every 250 --keep-every 500 2>&1 | grep -v objc ;;
  run) [ -e "$W/matt-said-yes" ] || { echo "no yes from Matt noted"; exit 1; }; exec $PY scripts/sync_gpu_dashboard.py --local --launch-command "$2/prepared.json" --output "$2" --job-id "$(basename "$2")" ;;
esac
