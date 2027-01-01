# After the four plays: the new average on the held-out windows, told the truth and told with the training errors. Ends everything on the GPU by 01:58Z (Gallery). usage: after_plays.sh
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; END=$(date -j -u -f "%Y-%m-%d %H:%M" "2026-12-27 01:58" +%s)
until grep -q "ALL PLAYED" judge-seen.log || [ -e THERMAL-STOP ]; do
  [ $(date +%s) -ge $END ] && { touch rollouts_finish rollouts_off; say "OUT OF TIME: the plays stop"; exit 1; }; sleep 5; done
[ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }
gpu_busy && { say "GPU still busy"; exit 1; }
[ $(date +%s) -ge $((END - 420)) ] && { say "no time left for the scoring"; exit 1; }
$PY cool.py heat-play.jsonl & H=$!; say "scoring"
$PY -W ignore control_seen.py "$LEGO_ROOT/outputs/seen-box-from-g/training/averaged" control-seenbox.json 2>&1 | grep -v objc & S=$!
while kill -0 $S 2>/dev/null; do sleep 3; [ $(date +%s) -ge $END ] || [ -e THERMAL-STOP ] && { P=$(pgrep -f "control_seen.py .*control-seenbox.json"); say "stops the scoring: $P"; kill $P; break; }; done
kill $H; say "GPU FREE"; gpu_busy; date -u
