#!/bin/bash
# Diagnostic (not production) run for settle root-cause: A's f1-scope wheel ecb9252
# (wheel sha cce3906e..., native 93f52baa...), list-v26, seeds 500-539, settle 20 s,
# tick12000 + end snapshots per seed, all gates (generator, hard_motion, ejection, post-accept).
set -euo pipefail
cd /workspace/lego-piles-rebuild
PY=/workspace/lego-piles-venv-f1/bin/python
$PY -c "import legophys._native as n,hashlib,sys; h=hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(); sys.exit(0 if h.startswith('93f52baa87cd') else 'wrong native '+h)"
OUT=/mnt/dockyard/lego-robot-data/outputs/pile-triage-f1-ecb9252-v26
mkdir -p $OUT
one() {
  s=$1; D=$OUT/seed_00$s
  PILE_SNAPSHOT_TICKS=12000 PILE_SNAPSHOT_DIR=$D nice -n 10 $PY scripts/build_large_catalog_piles.py \
    --seed $s --output $D --piles 1 --max-attempts 1 \
    --eligible /mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v26.json \
    --engine-override --settle-s 20 \
    --status "DIAGNOSTIC f1-scope ecb9252 (native 93f52baa87cd); list-v26 admitted on 0.6.6; not production" > $D.log 2>&1
  echo "done $s rc=$?"
}
export -f one; export PY OUT
seq ${LO:-500} ${HI:-539} | xargs -P ${WORKERS:-8} -I{} bash -c 'mkdir -p $OUT/seed_00{}; one {}'
$PY scripts/apply_hard_motion_gate.py $OUT
$PY scripts/ejection_gate.py $OUT
$PY scripts/post_accept_gate.py $OUT
