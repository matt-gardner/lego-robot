#!/bin/bash
# warm harvest over outputs/physics-fasttests-001/warm/<build>/seedNNN/tick*.snapshot (same-build only)
cd /mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001
F=repo/rust/legophys/fasttests
declare -A PY=( ["0.6.7"]=$HOME/.cache/ft/venv-074b81511e27d224/bin/python ["simpf-3fa9166"]=$HOME/.cache/ft/venv-758c4e349d90d92f/bin/python )
TICK=${TICK:-12000}
for b in "${!PY[@]}"; do
  py=${PY[$b]}
  sha=$($py -c "import legophys,hashlib;print(hashlib.sha256(open(legophys._native.__file__,'rb').read()).hexdigest())")
  for s in warm/$b/seed*/tick$TICK.snapshot; do
    [ -f "$s" ] || continue
    d=$(dirname $s)
    echo "== $b $s"
    S=${S:-1.0} K=${K:-6} LIMIT=${LIMIT:-0.2} $py $F/warm_harvest.py $s $d/run $sha harvest/warm-$b.jsonl 2>&1 | tail -8
  done
done
