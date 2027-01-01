# What is left of the pause after the depth-mask-image run: D staged anew, D, then E if it can end by 11:00. usage: rest_of_pause.sh
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh; X="$LEGO_ROOT/outputs"
while pgrep -f "[r]ound4.sh" > /dev/null || pgrep -f "[p]ython.* -m so101.train_entity_sim" > /dev/null; do sleep 2; done
mv memory-4.jsonl memory-depth-mask-image.jsonl; say "the long run is over"
[ -s "$X/depth-mask-image/training/averaged/model.pt" ] || { say "it has no average at the end: nothing more is begun"; exit 1; }
[ "$(date +%H%M)" -lt 1043 ] || { say "too late for D"; exit 0; }
D=test-150-D-less-closing; [ -e "$X/$D/training/kept" ] || rm -r "$X/$D"
NAME=$D PER=16 PULL=0.5 GROUPS_=2 CLOSING=0.15 bash launch6.sh stage round-4-B && cp "$X/test-150-E-closing-pairs/training/start_scores.json" "$X/$D/training/" || { say "D could not be staged"; exit 1; }
touch coordinator-said-go gallery-said-free; bash two_tests.sh $D
if [ "$(date +%H%M)" -lt 1043 ]; then touch coordinator-said-go gallery-said-free; bash two_tests.sh test-150-E-closing-pairs; else say "E would not end by 11:00: not begun"; fi
say "THE PAUSE IS USED"
