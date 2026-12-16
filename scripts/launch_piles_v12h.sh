#!/bin/bash
# v12h-highdrop pile set (Matt via coordinator): v12b placement but drop gap 0.3-0.5 m above the local surface.
# list-v26, settle 20 s, seeds 1200-1239, all 4 gates, nice 10, snapshots; clean generator tree enforced.
# Usage: ENGINE=069|0611 bash launch_piles_v12h.sh
set -euo pipefail
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)" || { echo "worktree dirty; commit first"; exit 1; }
export PILE_REQUIRE_CLEAN=1
case "${ENGINE:?}" in
  069)  PY=/workspace/lego-piles-venv069/bin/python;  NATIVE=28c85e416c40b7a63a476cd859845eb6a0f273f017eb6847e139cf9b1f574bd2; TAG="legophys 0.6.9 release fd4f4b6 (native 28c85e416c40)";;
  0611) PY=/workspace/lego-piles-venv0611/bin/python; NATIVE=13ace92e6bdd05fdd1d6fb7dff2afd84bcd91ef335b4187c4d6e983f22d041bb; TAG="legophys 0.6.11 release af166cc (native 13ace92e6bdd)";;
esac
STATUS_PREFIX=PRODUCTION STATUS_SUFFIX="; generator $(git rev-parse --short HEAD) spawn rule v12h-highdrop" \
  EXTRA_ARGS="--spawn-rule v12h-highdrop" PY=$PY NATIVE=$NATIVE LO=1200 HI=1239 WORKERS=${WORKERS:-4} \
  OUT=/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12h-list26-$ENGINE/batch_1200-1239 TAG="$TAG" \
  bash scripts/launch_triage_candidate.sh
$PY scripts/spawn_heights.py /mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12h-list26-$ENGINE/batch_1200-1239 \
  | tee /mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12h-list26-$ENGINE/batch_1200-1239/spawn-heights.json
