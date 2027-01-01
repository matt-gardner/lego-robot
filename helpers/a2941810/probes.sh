# First thing in the slot: does the plan follow the goal? Winner and the model before. ~5 min of GPU with the rendering, guarded by the heat watch. usage: probes.sh
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh
gpu_busy && { say "GPU busy"; exit 1; }; [ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }
$PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
clean() { grep -v -i "warn\|objc\|matmul\|return box\|Loading weights\|Reducing"; }
[ -n "${FOLLOW:-}" ] && { say "=== goal moved, same picture (TEST piles: describes only)"; $PY -W ignore goal_follow.py test29-clean goal-follow.json winner=clean-corrections/training/averaged before=seen-exact-data-of-g/training/averaged 2>&1 | clean; }  # FOLLOW=1, after the tests
say "=== the planner's close goals"; $PY -W ignore close_goals.py winner=clean-corrections/training/averaged before=seen-exact-data-of-g/training/averaged 2>&1 | clean
say "PROBES DONE"; date -u
