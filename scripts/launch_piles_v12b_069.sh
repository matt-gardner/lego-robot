#!/bin/bash
# PRODUCTION piles v12b on legophys 0.6.9 release (native 28c85e416c40...), generator spawn rule v12b-defer.
# list-v26, settle 20 s, 1 attempt/seed, tick12000 + end snapshots, all 4 gates, nice 10.
# Batches of 40 seeds from START (default 740); BATCHES batches. Refuses other natives and a dirty generator tree.
set -euo pipefail
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)" || { echo "worktree dirty; commit first"; exit 1; }
PY=/workspace/lego-piles-venv069/bin/python
NATIVE=28c85e416c40b7a63a476cd859845eb6a0f273f017eb6847e139cf9b1f574bd2
$PY -c "import legophys._native as n,hashlib,sys; h=hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(); sys.exit(0 if h=='$NATIVE' else 'wrong native '+h)"
START=${START:-740}; BATCHES=${BATCHES:-1}
for ((b=0; b<BATCHES; b++)); do
  # re-verify every batch; the generator also refuses per seed via PILE_REQUIRE_CLEAN=1
  test -z "$(git status --porcelain)" || { echo "worktree dirty before batch $b; stopping"; git status --porcelain; exit 1; }
  export PILE_REQUIRE_CLEAN=1
  LO=$((START + 40*b)); HI=$((LO + 39))
  OUT=/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_${LO}-${HI}
  STATUS_PREFIX=PRODUCTION STATUS_SUFFIX="; generator $(git rev-parse --short HEAD) spawn rule v12b-defer" \
    PY=$PY NATIVE=$NATIVE LO=$LO HI=$HI WORKERS=${WORKERS:-8} OUT=$OUT \
    TAG="legophys 0.6.9 release fd4f4b6 (native 28c85e416c40)" bash scripts/launch_triage_candidate.sh
  $PY scripts/spawn_heights.py $OUT | tee $OUT/spawn-heights.json
  echo "BATCH $LO-$HI complete"
done
