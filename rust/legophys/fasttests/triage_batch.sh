#!/bin/bash
# Root-cause triage of one production pile batch (0.6.9). usage: triage_batch.sh BATCH_DIR [PY]
# Writes outputs/physics-fasttests-001/triage/<batch>-{mid,end}-*.jsonl, -phantom.jsonl, -summary.txt
set -u
B=$1; PY=${2:-$HOME/.cache/ft/venv-828549ce629eb126/bin/python}
HERE=/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests
T=/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/triage
N=$(basename $B); cd $HERE
rm -f $T/$N-*
for i in 0 1 2 3 4 5; do
  SHARD=$i/6 nice -n 10 $PY triage_mid.py $T/$N-mid-$i.jsonl $B 12000 > $T/$N-mid-$i.log 2>&1 &
  SHARD=$i/6 nice -n 10 $PY triage_mid.py $T/$N-end-$i.jsonl $B end > $T/$N-end-$i.log 2>&1 &
done
for d in $(grep -l '"deepest_overlap_le_1mm": false' $B/seed_*/attempts.jsonl 2>/dev/null); do
  $PY phantom_check.py $(ls -d $(dirname $d)/failed_attempt_* | head -1) >> $T/$N-phantom.jsonl 2>&1
done
wait
{
  echo "batch $N"
  cat $B/seed_*/attempts.jsonl | python3 -c "
import sys,json,collections
c=collections.Counter()
for l in sys.stdin:
  r=json.loads(l); c[tuple(k for k,v in r['checks'].items() if not v) or ('PASS',)]+=1
print(sum(c.values()),'attempts',dict(c))"
  for k in mid end; do echo "== $k"; cat $T/$N-$k-*.jsonl 2>/dev/null | python3 -c "
import sys,json,collections
rows=[json.loads(l) for l in sys.stdin]; print(dict(collections.Counter(r['class'] for r in rows)))
for r in sorted(rows,key=lambda r:-r.get('L',0)):
  if r['class'] not in ('SETTLED',): print(' ',r['seed'],r.get('body'),r.get('name'),r['class'],'L',round(r.get('L',0),3),'R',round(r.get('R',0),3),'RC',round(r.get('RC',0),3))"; done
  echo "== phantom"; cat $T/$N-phantom.jsonl 2>/dev/null
} > $T/$N-summary.txt
cat $T/$N-summary.txt
