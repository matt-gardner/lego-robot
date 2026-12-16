#!/bin/bash
# Diagnostic (not production) settle root-cause pile run on a candidate wheel.
# Env: PY (venv python), NATIVE (sha256 prefix to verify), OUT (output dir), TAG (status label).
# list-v26, seeds 500-539, settle 20 s, tick12000 + end snapshots per seed,
# all gates (generator, hard_motion, ejection, post-accept), nice 10.
set -euo pipefail
: "${PY:?}"; : "${NATIVE:?}"; : "${OUT:?}"; : "${TAG:?}"
cd "$(dirname "$0")/.."
$PY -c "import legophys._native as n,hashlib,sys; h=hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(); sys.exit(0 if h.startswith('$NATIVE') else 'wrong native '+h)"
mkdir -p $OUT
one() {
  s=$1; D=$OUT/seed_00$s; mkdir -p $D
  PILE_SNAPSHOT_TICKS=12000 PILE_SNAPSHOT_DIR=$D nice -n 10 $PY scripts/build_large_catalog_piles.py \
    --seed $s --output $D --piles 1 --max-attempts 1 \
    --eligible /mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v26.json \
    --engine-override --settle-s 20 ${EXTRA_ARGS:-} --status "${STATUS_PREFIX:-DIAGNOSTIC} $TAG; list-v26 admitted on 0.6.6${STATUS_SUFFIX-; not production}" > $D.log 2>&1
  echo "done $s rc=$?"
}
export -f one; export PY OUT TAG
seq ${LO:-500} ${HI:-539} | xargs -P ${WORKERS:-8} -I{} bash -c 'one {}'
$PY scripts/apply_hard_motion_gate.py $OUT
$PY scripts/ejection_gate.py $OUT
$PY scripts/post_accept_gate.py $OUT
