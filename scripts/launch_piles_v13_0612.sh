#!/bin/bash
# PRODUCTION piles v13-rim on legophys 0.6.12 release (tag legophys-v0.6.12, native 10a9917f9d4c...).
# list-v26, settle 20 s, 1 attempt/seed, tick12000 + end snapshots, all 4 gates, nice 10, --scene-rule v13-rim.
# Batches of 40 seeds from START (default 910); BATCHES batches. Refuses other natives and a dirty generator tree.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/workspace/v0612rel/bin/python}
NATIVE=10a9917f9d4caf0ac3100a58cbf6cf0211b512c62a7950e1f8696ccab561d2e5
$PY -c "import legophys._native as n,hashlib,sys; h=hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(); sys.exit(0 if h=='$NATIVE' else 'wrong native '+h)"
START=${START:-910}; BATCHES=${BATCHES:-1}
for ((b=0; b<BATCHES; b++)); do
  test -z "$(git status --porcelain)" || { echo "worktree dirty before batch $b; stopping"; git status --porcelain; exit 1; }
  export PILE_REQUIRE_CLEAN=1
  LO=$((START + 40*b)); HI=$((LO + 39))
  OUT=/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0612-list26/batch_${LO}-${HI}
  test ! -e $OUT || { echo "$OUT exists; refusing to overwrite"; exit 1; }
  mkdir -p $OUT
  GEN=$(git rev-parse --short HEAD)
  one() {
    s=$1; D=$OUT/$(printf 'seed_%05d' $s); mkdir -p $D
    PILE_SNAPSHOT_TICKS=12000 PILE_SNAPSHOT_DIR=$D nice -n 10 $PY scripts/build_large_catalog_piles.py \
      --seed $s --output $D --piles 1 --max-attempts 1 --scene-rule v13-rim \
      --eligible /mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v26.json \
      --engine-override --settle-s 20 \
      --status "PRODUCTION legophys 0.6.12 release (native 10a9917f9d4c); list-v26 admitted on 0.6.6; generator $GEN spawn rule v12b-defer; scene v13-rim" > $D.log 2>&1
    echo "done $s rc=$?"
  }
  export -f one; export PY OUT GEN
  seq $LO $HI | xargs -P ${WORKERS:-10} -I{} bash -c 'one {}'
  $PY scripts/apply_hard_motion_gate.py $OUT
  $PY scripts/ejection_gate.py $OUT
  $PY scripts/post_accept_gate.py $OUT
  $PY scripts/spawn_heights.py $OUT | tee $OUT/spawn-heights.json
  echo "BATCH $LO-$HI complete"
done
