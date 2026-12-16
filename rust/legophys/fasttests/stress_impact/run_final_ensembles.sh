#!/bin/bash
# Final Rapier hi-res ensembles (K=4, P=2; 6 GB container cap). Early-snapshot states replace the 15 cases
# whose original state was already post-release.
cd /mnt/dockyard/lego-robot-data/outputs/physics-stress-impact
while [ "$(ls eject-triage-early-*.jsonl | xargs cat | wc -l)" -lt 15 ]; do sleep 60; done
python3 - > ens/final-cases.txt <<'EOF'
import json
for e in ['069','0611']:
    early = {r['pile'] for r in map(json.loads, open(f'eject-triage-early-{e}.jsonl'))}
    for r in map(json.loads, open(f'eject-triage-{e}.jsonl')):
        print(f'eject-triage-early-{e}.jsonl' if r['pile'] in early else f'eject-triage-{e}.jsonl', e, r['pile'])
EOF
cat ens/final-cases.txt | xargs -P 2 -L1 bash -c 'nice -n 10 /workspace/lego-piles-venv0611/bin/python ensemble.py $0 $2 4 ens/final-$1.jsonl > ens/logs/final-$1-$(echo $2 | tr / _).log 2>&1; echo "done $1 $2 rc=$?"'
