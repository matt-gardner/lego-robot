#!/bin/bash
# Paired settle-time test: exact v11 setup (0.6.7 native 3f3901f3, list-v23 override, seeds 400-439) but settle 40 s.
set -euo pipefail
cd /workspace/lego-piles-rebuild
PY=/workspace/lego-piles-venv067/bin/python
$PY -c "import legophys._native as n,hashlib,sys; h=hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(); sys.exit(0 if h.startswith('3f3901f3c0c9') else 'wrong native '+h)"
OUT=/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v11b-067-list23-settle40
nice -n 10 $PY scripts/run_piles_parallel.py --python $PY --workers "${WORKERS:-8}" --seeds 400:440 --output $OUT -- \
  --eligible /mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v23.json \
  --engine-override --settle-s 40 \
  --status "paired settle-40 arm of v11; legophys 0.6.7 (native 3f3901f3c0c9, metadata 0.6.6); list-v23 admitted on 0.6.6"
$PY scripts/apply_hard_motion_gate.py $OUT
$PY scripts/ejection_gate.py $OUT
$PY scripts/post_accept_gate.py $OUT
