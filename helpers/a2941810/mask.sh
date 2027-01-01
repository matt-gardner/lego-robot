# What does switching the open mask on do to step 670, without any training? Collection waits meanwhile.
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh
quiet() { grep --line-buffered -v -e objc -e WARN -e Reducing -e Loading -e jitc; }
touch collect_hold; while pgrep -f "^[^ ]*python[^ ]* .*rollouts.py play" > /dev/null; do sleep 1; done; say "player ended"
O=entity-sft-corrections-2-same-model-open-prefix-untrained/training
nice -n 5 $PY -W ignore mask_check.py 2>&1 | quiet
nice -n 5 $PY -W ignore turn_away.py turn-away-open.json s670=entity-sft-corrections-2-same-model/training open=$O 2>&1 | quiet
nice -n 5 $PY -W ignore score3.py scores-open.json s670=entity-sft-corrections-2-same-model/training open=$O 2>&1 | quiet
rm -f collect_hold; say "mask done, collection goes on"
