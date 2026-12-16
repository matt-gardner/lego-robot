#!/bin/bash
# Perturbed ensembles (K=8) for every triaged ejection case; legophys 0.6.11 release + Rapier hi-res.
cd /mnt/dockyard/lego-robot-data/outputs/physics-stress-impact
mkdir -p ens/logs
for e in 069 0611; do python3 -c "import json;[print('$e',r['pile']) for r in map(json.loads,open('eject-triage-$e.jsonl'))]"; done | sort -u > ens/cases.txt
cat ens/cases.txt | xargs -P ${P:-6} -L1 bash -c 'nice -n 10 /workspace/lego-piles-venv0611/bin/python ensemble.py eject-triage-$0.jsonl $1 8 ens/ens-$0.jsonl > ens/logs/$0-$(echo $1 | tr / _).log 2>&1; echo "done $0 $1 rc=$?"'
