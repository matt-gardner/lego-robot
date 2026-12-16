#!/bin/bash
# SMOKE (not production): v13-rim generator 08a9574 on a candidate wheel; 20 seeds, 3 workers, same 4 gates.
# usage: smoke_v13.sh PKGDIR OUT [START=2000] [N=20]
set -uo pipefail
PKG=$1; OUT=$2; START=${3:-2000}; N=${4:-20}
cd /workspace/wt-gen13
PY=/workspace/lego-physics-reliability/.venv/bin/python
export PYTHONPATH=$PKG
test ! -e $OUT || { echo "$OUT exists"; exit 1; }
mkdir -p $OUT
GEN=$(git rev-parse --short HEAD)
$PY -c "import legophys._native as n,hashlib; print('native', hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(), n.__file__)" | tee $OUT/native.txt
NATIVE8=$(cut -d' ' -f2 $OUT/native.txt | cut -c1-8)
one() {
  s=$1; D=$OUT/$(printf 'seed_%05d' $s); mkdir -p $D
  t0=$(date +%s)
  PILE_SNAPSHOT_TICKS=12000 PILE_SNAPSHOT_DIR=$D nice -n 10 $PY scripts/build_large_catalog_piles.py \
    --seed $s --output $D --piles 1 --max-attempts 1 --scene-rule v13-rim \
    --eligible /mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v26.json \
    --engine-override --settle-s 20 \
    --status "SMOKE ${TAG:-candidate} native ${NATIVE8} (not production); generator $GEN; scene v13-rim" > $D.log 2>&1
  rc=$?; echo "done $s rc=$rc wall=$(( $(date +%s) - t0 ))s"
}
TAG=${TAG:-candidate}
export -f one; export PY OUT GEN PYTHONPATH NATIVE8 TAG
seq $START $((START + N - 1)) | xargs -P ${WORKERS:-3} -I{} bash -c 'one {}' | tee $OUT/runs.txt
$PY scripts/apply_hard_motion_gate.py $OUT > $OUT/gate_motion.txt 2>&1
$PY scripts/ejection_gate.py $OUT > $OUT/gate_eject.txt 2>&1
$PY scripts/post_accept_gate.py $OUT > $OUT/gate_post.txt 2>&1
$PY scripts/spawn_heights.py $OUT > $OUT/spawn-heights.json 2>&1
echo SMOKEDONE
