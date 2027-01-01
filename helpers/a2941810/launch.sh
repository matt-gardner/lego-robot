# The first correction run. usage: launch.sh stage DEST SHARE | check | measure | run DEST
# stage: a new output that continues run k. check, measure: scratch copies. run: the real thing, through the dashboard launcher.
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; C=/Users/matt/lego-robot-sft-next; R="$D/data/corrections/round-1"; X="$D/outputs"
export PYTHONPATH=$C/src:$C/scripts; cd $C
stage() { nice $PY -W ignore scripts/stage_rolling_continuation.py "$X/original-entity-sft-256-k" "$1" --store "$D/data/sft" --home "$D" --new-evaluation --box-to-base "$2" --corrections "$R/sft" 16 0.5 2 2 --same-state "$R-evaluation/sft" --steps-from-here "${3:-1000}" --score-every 250 --keep-every 500 2>&1 | grep -v objc; }
case $1 in
  stage) stage "$2" "$3" ;;
  run) exec $PY scripts/sync_gpu_dashboard.py --local --launch-command "$2/prepared.json" --output "$2" --job-id "$(basename "$2")" ;;
esac
