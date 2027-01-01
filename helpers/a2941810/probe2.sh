# Waits for the kept weights of a step, then probes them beside the training. usage: probe2.sh STEP(12863|13363) NAME
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; cd $W; R=${RUN:-entity-sft-corrections-2-same-model}/training/kept/0$1; R=${R/00/0}
free() { memory_pressure | awk '/free percentage/{print $NF+0}'; }
while [ ! -e "$D/outputs/$R/metadata.json" ]; do grep -q "ended with" ${LOG:-run2.log} && [ ! -e "$D/outputs/$R/metadata.json" ] && { sleep 20; [ -e "$D/outputs/$R/metadata.json" ] || { say "the run ended without these weights"; exit 1; }; }; sleep 5; done
sleep 5; [ "$(free)" -lt 40 ] && { say "only $(free)% free: not begun"; exit 1; }
rm -f near_stop; say "begins, $(free)% free"; nice -n 5 $PY -W ignore probe2.py $2=$R 2>&1 | grep -v objc & P=$!
while kill -0 $P 2>/dev/null; do [ "$(free)" -lt 25 ] && { say "stops: only $(free)% free"; touch near_stop; }; sleep 3; done
$PY -W ignore probe2_look.py ${@:2} 2>&1 | grep -v objc > probe2-$2.txt; say "ended"
