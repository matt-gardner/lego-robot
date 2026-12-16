#!/bin/bash
# Not-settled triage over settle/population.txt (59 failed attempts with settled=false). P=2 (6 GB cap).
cd /mnt/dockyard/lego-robot-data/outputs/physics-stress-impact
mkdir -p settle/logs
cat settle/population.txt | xargs -P ${P:-2} -I{} bash -c '
a={}; if echo $a | grep -q v12h-list26-0611; then PY=/workspace/lego-piles-venv0611/bin/python; O=/workspace/lego-piles-venv069/bin/python;
else PY=/workspace/lego-piles-venv069/bin/python; O=/workspace/lego-piles-venv0611/bin/python; fi
OTHER_PY=$O nice -n 10 $PY settle_triage.py $a settle/settle-triage.jsonl > settle/logs/$(echo $a | md5sum | cut -c1-8).log 2>&1; echo "done $a rc=$?"'
