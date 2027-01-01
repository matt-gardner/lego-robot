#!/bin/bash
# 08:30Z: can the winner learn to turn to the lie it sees? Three settings, 800 steps each (coordinator, 06:52Z). usage: learn_block.sh UNTIL-HH:MM(UTC)
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh
gpu_busy && { say "GPU busy"; exit 1; }; [ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }; rm -f lie_stop
$PY cool.py heat-learn.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT; say "LEARNABILITY BEGINS"
UNTIL=$1 STEPS=${STEPS:-800} EVERY=100 $PY -W ignore learn_lie.py learn-lie.jsonl images=1e-4,images path=1e-4,path plain=1e-4 2>&1 | grep -v "objc\|LLM\|VLM\|Loading\|cuda"
say "LEARNABILITY DONE"
