#!/bin/bash
# v12: rapier-mode wheel (LEGOPHYS_SOLVER=rapier), list-v23, seeds 440-479, two arms: settle 20 s and 40 s.
# Usage: PY=<venv python with rapier-mode wheel> NATIVE=<sha256 prefix> bash launch_piles_v12_rapier.sh
# Requires the coordinator's go. Gates unchanged: generator + hard_motion + ejection.
set -euo pipefail
: "${PY:?set PY}"; : "${NATIVE:?set NATIVE prefix}"
cd "$(dirname "$0")/.."
export LEGOPHYS_SOLVER=rapier
$PY -c "import legophys._native as n,hashlib,sys; h=hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(); sys.exit(0 if h.startswith('$NATIVE') else 'wrong native '+h)"
for S in 20 40; do
  OUT=/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12-rapier-list23-settle$S
  nice -n 10 $PY scripts/run_piles_parallel.py --python $PY --workers "${WORKERS:-8}" --seeds 440:480 --output $OUT -- \
    --eligible /mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v23.json \
    --engine-override --settle-s $S \
    --status "legophys rapier-mode (LEGOPHYS_SOLVER=rapier, native $NATIVE); list-v23; settle $S s arm"
  $PY scripts/apply_hard_motion_gate.py $OUT
  $PY scripts/ejection_gate.py $OUT
  $PY scripts/post_accept_gate.py $OUT
done
