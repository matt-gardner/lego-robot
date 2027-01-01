# Second list, after the first: the direct path with a quicker rate, with and without the outline's numbers scaled. Our turn ends 22:44.
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data" GB=24 MICRO=8 REST=0; . ./env.sh
quiet() { grep --line-buffered -v -e objc -e WARN -e Reducing -e Loading -e jitc; }
( while [ "$(date +%H%M)" -lt 2243 ]; do sleep 2; done; touch by_heart_stop ) & T=$!
while pgrep -f "bash ways.sh" > /dev/null; do sleep 1; done; touch collect_hold
LOOK=1 nice $PY -W ignore shortcut.py s670=entity-sft-corrections-2-same-model/training 2>&1 | quiet
nice $PY -W ignore lie_layers.py 2>&1 | quiet
for v in turn=direct+scaled turn=direct+fast+scaled turn=scaled+fast; do [ -e by_heart_stop ] && break; EXTRA=10 $PY -W ignore by_heart2.py by-heart2b.jsonl $v 2>&1 | quiet; done
kill $T 2>/dev/null; rm -f by_heart_stop; say "second list done"
