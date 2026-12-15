#!/bin/bash
# Triage snapshots for the fast-test helper: exact deterministic reruns of v11 seeds (0.6.7 native 3f3901f3,
# list-v23 override, settle 20) saving tick12000.snapshot + end world.snapshot. Seeds 436/437/439 already
# exist in outputs/pile-gatewindow-v11-001 (verified bit-exact restore).
set -euo pipefail
cd /workspace/lego-piles-rebuild
PY=/workspace/lego-piles-venv067/bin/python
$PY -c "import legophys._native as n,hashlib,sys; h=hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(); sys.exit(0 if h.startswith('3f3901f3c0c9') else 'wrong native '+h)"
BASE=/mnt/dockyard/lego-robot-data/outputs/pile-triage-v11-001
mkdir -p $BASE
one() {
  s=$1; OUT=$BASE/seed_00$s; mkdir -p $OUT
  PILE_SNAPSHOT_TICKS=12000 PILE_SNAPSHOT_DIR=$OUT nice -n 10 $PY scripts/build_large_catalog_piles.py \
    --seed $s --output $OUT/run --piles 1 --max-attempts 1 \
    --eligible /mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v23.json \
    --engine-override --settle-s 20 --status "triage rerun of v11 s$s; legophys 0.6.7 (native 3f3901f3c0c9)" > $OUT/log.txt 2>&1
  echo "done $s"
}
export -f one; export PY BASE
echo ${SEEDS:-400 401 404 405 406 408 409 410 412 414 416 418 419 420 423 424 426 427 429 430 431 433 435 438 402 403 411 415 417 428 432 434} | tr ' ' '\n' | xargs -P ${WORKERS:-8} -I{} bash -c 'one {}'
