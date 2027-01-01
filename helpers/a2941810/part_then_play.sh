# Push parting for both weights, once the 106 are played: ends the player, renders, asks 670 and the average, then goes on with the player's blocks.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh
SETS=/Users/matt/data/dockyard/lego-planner-takeover/other-commands/opposite-goals; A=entity-sft-corrections-3-image/training/averaged
while [ "$(cat validation/r3-old/attempts.jsonl 2>/dev/null | wc -l)" -lt 106 ]; do [ -e rollouts_off ] && { say "rollouts_off"; exit 1; }; sleep 3; done
touch rollouts_finish; while pgrep -f "^[^ ]*python[^ ]* .*validate.py play" > /dev/null; do sleep 2; done
while pgrep -f "bash validate.sh" > /dev/null; do sleep 1; done
say "player ended"
run() { nice -n 5 $PY -W ignore -c "import sys; sys.argv = sys.argv[1:]; f = sys.argv[0]; exec(compile(open(f).read(), f, 'exec'), {'__name__': '__main__', '__file__': f})" $W/plans_for.py "$@" 2>&1 | grep --line-buffered -v -e objc -e WARN -e Reducing -e Loading; }
for s in far near; do run $SETS/EVALUATION-ONLY-$s render-only none.npz; [ -e panels/plans-EVALUATION-ONLY-$s.pkl ] || { say "not rendered: $s"; exit 1; }; done
for s in far near; do run $SETS/EVALUATION-ONLY-$s entity-sft-corrections-2-same-model/training $W/panels/part-$s-670.npz; run $SETS/EVALUATION-ONLY-$s $A $W/panels/part-$s-average.npz; done
say "plans done"; [ -e rollouts_off ] && exit 1
rm -f rollouts_finish; touch rollouts_go; ROUND3=$A bash validate.sh sft-eval-2 round3
