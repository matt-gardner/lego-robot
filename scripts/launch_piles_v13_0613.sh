#!/bin/bash
# PREPARED, NOT RELEASED: v13-rim production on legophys 0.6.13. Same protocol as launch_piles_v13_0612.sh
# (list-v26, settle 20 s, 1 attempt/seed, tick12000 + end snapshots, all 4 gates, nice 10, --scene-rule v13-rim,
# seed_%05d dirs, clean tree per batch, refuses existing batch dirs).
# Waiting on: (1) the tagged 0.6.13 release wheel (set NATIVE to its sha256 and PY to its venv);
# (2) the RL-rest (30 s stillness) study, which may change post_accept_gate.py. Commit any gate change first.
# Refuses to run without RELEASE_GO=1 and an exact full-length NATIVE.
set -euo pipefail
cd "$(dirname "$0")/.."
test "${RELEASE_GO:-}" = 1 || { echo "not released: set RELEASE_GO=1 only after the coordinator's go"; exit 1; }
: "${NATIVE:?set NATIVE to the full sha256 of the 0.6.13 release _native}"
test ${#NATIVE} = 64 || { echo "NATIVE must be a full sha256"; exit 1; }
PY=${PY:-/workspace/v0613/bin/python}
$PY -c "import legophys._native as n,hashlib,sys; h=hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(); sys.exit(0 if h=='$NATIVE' else 'wrong native '+h)"
VER=$($PY -c "import legophys;print(legophys.__version__)")
START=${START:-1310}; BATCHES=${BATCHES:-1}
RUN=${RUN:-/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0613-list26}
for ((b=0; b<BATCHES; b++)); do
  test -z "$(git status --porcelain)" || { echo "worktree dirty before batch $b; stopping"; git status --porcelain; exit 1; }
  export PILE_REQUIRE_CLEAN=1
  LO=$((START + 40*b)); HI=$((LO + 39))
  OUT=$RUN/batch_${LO}-${HI}
  test ! -e $OUT || { echo "$OUT exists; refusing to overwrite"; exit 1; }
  mkdir -p $OUT
  GEN=$(git rev-parse --short HEAD)
  one() {
    s=$1; D=$OUT/$(printf 'seed_%05d' $s); mkdir -p $D
    PILE_SNAPSHOT_TICKS=12000 PILE_SNAPSHOT_DIR=$D nice -n 10 $PY scripts/build_large_catalog_piles.py \
      --seed $s --output $D --piles 1 --max-attempts 1 --scene-rule v13-rim \
      --eligible /mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v26.json \
      --engine-override --settle-s 20 \
      --status "PRODUCTION legophys $VER (native ${NATIVE:0:12}); list-v26 admitted on 0.6.6; generator $GEN spawn rule v12b-defer; scene v13-rim" > $D.log 2>&1
    echo "done $s rc=$?"
  }
  export -f one; export PY OUT GEN VER NATIVE
  seq $LO $HI | xargs -P ${WORKERS:-10} -I{} bash -c 'one {}'
  $PY scripts/apply_hard_motion_gate.py $OUT
  $PY scripts/ejection_gate.py $OUT
  $PY scripts/post_accept_gate.py $OUT
  $PY scripts/spawn_heights.py $OUT | tee $OUT/spawn-heights.json
  echo "BATCH $LO-$HI complete"
done
