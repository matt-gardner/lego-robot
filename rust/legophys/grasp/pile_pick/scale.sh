#!/bin/bash
# Parallel scaling: N independent single-thread worlds (processes) replaying the same pick, first 6000 ticks.
cd "$(dirname "$0")"
PY=${PY:-python}
RUN=${RUN:-runF.npz}
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 MAXTICKS=6000
export PILE=/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0613-list26/batch_1430-1469/seed_01445/pile_0001
for N in 1 2 4 8 16 32; do
  rm -f scale_${N}_*.json
  for i in $(seq 1 $N); do $PY pp_bench.py $RUN scale_${N}_$i.json > /dev/null 2>&1 & done
  wait
  python3 -c "
import json,glob
r=[json.load(open(f)) for f in glob.glob('scale_${N}_*.json')]
rt=[x['rtf'] for x in r]; ms=[x['wall_s']/x['ticks']*1e3 for x in r]
print('N=$N per-world rtf mean %.4f min %.4f | ms/tick mean %.2f | aggregate sim-s per wall-s %.3f' % (sum(rt)/len(rt), min(rt), sum(ms)/len(ms), sum(rt)))"
done
