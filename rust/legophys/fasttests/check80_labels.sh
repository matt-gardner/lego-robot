#!/bin/bash
# Full label triage of one check80 run: triage_batch (mid+end+phantom) then deep_eb on every SOLVER end/mid case.
# usage: check80_labels.sh RUN_DIR PY TAG
set -u
R=$1; PY=$2; TAG=$3
HERE=/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests
T=/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/triage
N=$(basename $R)
cd $HERE
[ -f $T/$N-summary.txt ] || bash triage_batch.sh $R $PY > /dev/null 2>&1
cases=$(cat $T/$N-end-*.jsonl $T/$N-mid-*.jsonl 2>/dev/null | python3 -c "
import sys,json
for l in sys.stdin:
    r=json.loads(l)
    if r.get('class','').startswith('SOLVER'):
        print(f\"{r['seed']}:{'end' if r.get('tick')=='end' else '12000'}:{r['body']}\")")
P=$PY R=$R PFX=$TAG bash deep_eb.sh $cases > $T/$N-deep.txt 2>&1
echo done $N
