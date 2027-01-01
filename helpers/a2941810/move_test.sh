# The acceptance test of the folder move (87640c25): G's saved state continued for 12 steps in a throwaway folder on the new paths. usage: move_test.sh stage | run | source
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; X="$LEGO_ROOT/outputs"; N=move-test-a2941810; O="$X/$N"; C="$CODES/code-seen"
case $1 in
source) (cd "$X/depth-mask-image"; find . -type f -exec shasum -a 256 {} +; find . -exec stat -f '%m %z %N' {} +) | sort ;;
stage)
  export BLIND=$W/blind-real BLIND_KIND= ERRORS="$(cat seen-errors.json)" STEPS_=12 EVERY_=12 AVERAGE_=4 GRASPS_=1.0 UNSTEADY_=2.0 PULL_MASK=0.3
  export PANELS="steady=$W/panels-seen/steady.pkl far=$W/panels-seen/goal-far.pkl near=$W/panels-seen/goal-near.pkl"
  bash stage_seen.sh $N depth-mask-image all-corrections-1 "$LEGO_ROOT/data/sft-audited-20261226" - | tail -1 ;;
run)
  gpu_busy && { echo "another GPU program runs"; exit 1; }
  [ -e THERMAL-STOP ] && { echo "stopped by heat: $(cat THERMAL-STOP)"; exit 1; }
  export PYTHONPATH="$C/src:$C/scripts"; say "begins $N"
  $PY cool.py heat-$N.jsonl $N & H=$!; trap 'kill $H 2>/dev/null' EXIT
  $PY -W ignore guard.py "$O" 50 memory-$N.jsonl & G=$!
  ( cd "$C"; $PY scripts/sync_gpu_dashboard.py --local --launch-command "$O/prepared.json" --output "$O" --job-id $N 2>&1 ) | grep --line-buffered -v -e objc -e validation_member; say "ended"; sleep 6; kill $G 2>/dev/null ;;
esac
