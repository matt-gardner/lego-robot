#!/bin/bash
# usage: kgrid.sh SCENE OUTTAG "k sweeps" ...   (sweeps 0 = default ceil(limit/k))
cd /workspace/fasttests/rust/legophys/fasttests
W=$(ls /mnt/dockyard/lego-robot-data/outputs/physics-pile-defects-b/wheels/pgs-substeps-f1-ef210c0/*.whl)
WH=${WHEEL:-$W}
O=/mnt/dockyard/lego-robot-data/outputs/physics-pile-defects-b/kgrid-$2
scene=$1; shift 2
for cfg in "$@"; do
  set -- $cfg
  env=(--env LEGOPHYS_SUBSTEPS=$1)
  [ "$2" != 0 ] && env+=(--env LEGOPHYS_SUBSTEP_SWEEPS=$2)
  for e in $EXTRA; do env+=(--env $e); done
  ( r=$(/workspace/venv-w-rs/bin/python run.py --wheel $WH --baseline $WH --slow --only $scene "${env[@]}" --out $O/k$1-sw$2 2>&1 | grep -E "^$scene" | head -1)
    echo "k=$1 sweeps=$2 :: $r" ) &
done
wait
