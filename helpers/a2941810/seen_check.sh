# The GPU check of the seen-box inputs: renders the three panels, then a real run of a few steps through the real trainer, in a throwaway folder. usage: seen_check.sh
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; X="$LEGO_ROOT/outputs"; C="$X/scratch-a2941810/code-seen"; O="$X/seen-check-a2941810"
pgrep -f "^[^ ]*python[^ ]* .*(rollouts.py play|validate.py play|score4.py|so101.train_entity_sim)" > /dev/null && { echo "another GPU program runs"; exit 1; }
quiet() { grep --line-buffered -v -E "objc|arning|WARN|Reducing|Loading|jitc"; }
mkdir -p panels-seen
say "steady"; [ -e panels-seen/steady.pkl ] || PYTHONPATH="$C/src" $PY -W ignore steady_seen.py "$C" panels-seen/steady.pkl 2>&1 | quiet
for one in "far 60" "near 80"; do set -- $one; say "$1"; [ -e panels-seen/goal-$1.pkl ] || PYTHONPATH="$C/src" $PY -W ignore "$C/scripts/render_panel.py" "$LEGO_ROOT/data/corrections/plans-EVALUATION-ONLY-$1/sft" "$X/scratch-a2941810/seen-config" $W/panels-seen/goal-$1.pkl --most $2 2>&1 | quiet; done
for f in steady goal-far goal-near; do [ -e panels-seen/$f.pkl ] || { say "MISSING $f"; exit 1; }; done
say "staging"; $PY fake_blind.py blind-made-up; export BLIND=$W/blind-made-up BLIND_KIND=MADE-UP-; PANELS="steady=$W/panels-seen/steady.pkl far=$W/panels-seen/goal-far.pkl near=$W/panels-seen/goal-near.pkl" ERRORS="$(cat seen-errors.json)" STEPS_=12 EVERY_=12 AVERAGE_=4 bash stage_seen.sh seen-check-a2941810 depth-mask-image all-corrections-1 "$(cat ordinary-store)" - 2>&1 | quiet | tail -1 | tail -c 300
say "run"; $PY -W ignore guard.py "$O" 50 memory-seen-check.jsonl & G=$!
export PYTHONPATH="$C/src:$C/scripts"; ( cd "$C"; $PY scripts/sync_gpu_dashboard.py --local --launch-command "$O/prepared.json" --output "$O" --job-id seen-check-a2941810 2>&1 ) | quiet; say "SEEN CHECK ENDED"
sleep 3; kill $G 2>/dev/null
