#!/bin/bash
# Ejection/edge-loss triage over the whole v12h population, both builds. Output: eject-triage-<e>.jsonl
cd /mnt/dockyard/lego-robot-data/outputs/physics-stress-impact
C=/mnt/dockyard/lego-robot-data/lego-canonical
{
for e in 069 0611; do
  R=$C/piles-rust-v12h-list26-$e/batch_1200-1239
  case $e in 069) N=28c85e416c40b7a63a476cd859845eb6a0f273f017eb6847e139cf9b1f574bd2;; 0611) N=13ace92e6bdd05fdd1d6fb7dff2afd84bcd91ef335b4187c4d6e983f22d041bb;; esac
  python3 -c "import json;[print(r['pile']) for r in json.load(open('$R/accepted.json'))['rejected_ejection']]" | sed "s|^|$e $R $N |"
  for a in $R/seed_*/attempts.jsonl; do
    if grep -q '"on_table_region": false\|"no_part_below_table": false' $a; then
      d=$(ls -d $(dirname $a)/failed_attempt_* | head -1); echo "$e $R $N ${d#$R/}"; fi
  done
done
} > cases.txt
wc -l cases.txt
rm -f eject-triage-069.jsonl eject-triage-0611.jsonl
cat cases.txt | xargs -P ${P:-12} -L1 bash -c 'nice -n 10 /workspace/lego-piles-venv$0/bin/python triage_eject.py $1 $3 $2 eject-triage-$0.jsonl > logs/$0-$(echo $3 | tr / _).log 2>&1; echo "done $0 $3 rc=$?"'
