#!/bin/bash
# High-rate gate-window reruns of v11 failures (0.6.7 native 3f3901f3). Per-tick poses for the final 1 s,
# plus snapshots at tick 12000 and the end (world.snapshot).
set -euo pipefail
cd /workspace/lego-piles-rebuild
PY=/workspace/lego-piles-venv067/bin/python
$PY -c "import legophys._native as n,hashlib,sys; h=hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(); sys.exit(0 if h.startswith('3f3901f3c0c9') else 'wrong native '+h)"
BASE=/mnt/dockyard/lego-robot-data/outputs/pile-gatewindow-v11-001
for pair in 436:16900 437:15700 439:15100; do
  s=${pair%%:*}; end=${pair##*:}
  OUT=$BASE/seed_00$s; mkdir -p $OUT
  PILE_SNAPSHOT_TICKS=12000 PILE_SNAPSHOT_DIR=$OUT PILE_HIRATE_FROM_TICK=$((end-500)) \
  nice -n 10 $PY scripts/build_large_catalog_piles.py --seed $s --output $OUT/run --piles 1 --max-attempts 1 \
    --eligible /mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v23.json \
    --engine-override --settle-s 20 \
    --status "gate-window rerun of v11 s$s; legophys 0.6.7 (native 3f3901f3c0c9)" > $OUT/log.txt 2>&1 &
done
wait
echo done
