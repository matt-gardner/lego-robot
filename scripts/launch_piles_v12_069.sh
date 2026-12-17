#!/bin/bash
# PRODUCTION piles on legophys 0.6.9 release (main fd4f4b6, tag legophys-v0.6.9; wheel sha 828549ce...,
# native 28c85e416c40...; internal version string predates the bump -> identified by native SHA).
# list-v26, settle 20 s, 1 attempt/seed, tick12000 + end snapshots, all 4 gates, nice 10.
# Batches of 40 seeds from START (default 700); BATCHES batches (default 1). Refuses any other native.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/workspace/lego-piles-venv069/bin/python
NATIVE=28c85e416c40b7a63a476cd859845eb6a0f273f017eb6847e139cf9b1f574bd2
$PY -c "import legophys._native as n,hashlib,sys; h=hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(); sys.exit(0 if h=='$NATIVE' else 'wrong native '+h)"
START=${START:-700}; BATCHES=${BATCHES:-1}
for ((b=0; b<BATCHES; b++)); do
  LO=$((START + 40*b)); HI=$((LO + 39))
  STATUS_PREFIX=PRODUCTION STATUS_SUFFIX="" PY=$PY NATIVE=$NATIVE LO=$LO HI=$HI WORKERS=${WORKERS:-8} \
    OUT=/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12-069-list26/batch_${LO}-${HI} \
    TAG="legophys 0.6.9 release fd4f4b6 (native 28c85e416c40)" \
    bash scripts/launch_triage_candidate.sh
  echo "BATCH $LO-$HI complete"
done
