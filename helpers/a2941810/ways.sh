# After the mask test: panels with opposite goals, then the ways by heart. Beside the Gallery: at most 10.5 GB, pauses after each step. Collection waits.
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh
quiet() { grep --line-buffered -v -e objc -e WARN -e Reducing -e Loading -e jitc; }
while pgrep -f "^[^ ]*python[^ ]* .*rollouts.py play" > /dev/null; do sleep 1; done
nice -n 5 $PY -W ignore goal_panels.py 2>&1 | quiet
while pgrep -f "bash .*mask.sh" > /dev/null; do sleep 1; touch collect_hold; done; touch collect_hold
S0=$(sysctl -n vm.swapusage | sed 's/.*used = \([0-9.]*\)M.*/\1/')
( while sleep 4; do f=$(memory_pressure | awk '/free percentage/{print $NF+0}'); s=$(sysctl -n vm.swapusage | sed 's/.*used = \([0-9.]*\)M.*/\1/'); { [ "$f" -lt 30 ] || awk "BEGIN{exit !($s - $S0 >= 500)}"; } && { say "free $f%, swap $s MB: gives everything back"; touch by_heart_stop; break; }; done ) & G=$!
nice -n 5 $PY -W ignore shortcut.py s670=entity-sft-corrections-2-same-model/training 2>&1 | quiet
for v in goal=base turn=direct goal=direct turn=scaled turn=mask goal=mask; do [ -e by_heart_stop ] && break; nice -n 5 $PY -W ignore by_heart2.py by-heart2.jsonl $v 2>&1 | quiet; done
[ -e by_heart_stop ] || STEPS=600 nice -n 5 $PY -W ignore by_heart2.py by-heart2.jsonl turn=base 2>&1 | quiet
kill $G 2>/dev/null; rm -f collect_hold; say "ways done, collection goes on"
