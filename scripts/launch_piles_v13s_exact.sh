#!/bin/bash
# Sparse reach-matched pool on the legophys EXACT release (coordinator GO required; training data).
# Generator = this branch (c9ed9f4+: reach annulus + footprint/topple rim clearance). Same sparse parameters as the
# dev pool piles-rust-v13s-0616-sparse-reach (parts 15-40, region 0.30 m, annulus -0.22 0 0.155 0.275 0.38, v13-rim,
# settle 20 s, 1 attempt/seed, tick12000 + end snapshots, all 4 gates), with the dense exact launcher's engine config:
#   generation with LEGOPHYS_GEN_SETTLE_SWITCH=1; post_accept_gate with LEGOPHYS_PROFILE=exact and the production rule
#   (30 s, path 0.5 mm / 0.05 rad, reject 1 mm, flag 0.1 mm, cold on); CONFIG lines + rule in $OUT/NATIVE.txt.
# Catalog: list-v26-studrole-r2 (required by the stud fillet; the dev pool used list-v26 on 0.6.16).
# Defaults: RUN=lego-canonical/piles-rust-v13s-exact-sparse-reach, START=41, BATCHES=6 (seeds 41-280).
set -euo pipefail
cd "$(dirname "$0")/.."
test "${RELEASE_GO:-}" = 1 || { echo "not released: set RELEASE_GO=1 only after the coordinator's go"; exit 1; }
: "${NATIVE:?set NATIVE to the full sha256 of the release _native}"
test ${#NATIVE} = 64 || { echo "NATIVE must be a full sha256"; exit 1; }
PY=${PY:-/workspace/vexact/bin/python}
WHEEL=${WHEEL:-unset}
$PY -c "import legophys._native as n,hashlib,sys; h=hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(); sys.exit(0 if h=='$NATIVE' else 'wrong native '+h)" 2>/dev/null
VER=$($PY -c "import legophys;print(legophys.__version__)" 2>/dev/null)
GEN_CFG=$(LEGOPHYS_GEN_SETTLE_SWITCH=1 $PY -c "import legophys._native" 2>&1 | grep LEGOPHYS_CONFIG)
GATE_CFG=$(LEGOPHYS_PROFILE=exact $PY -c "import legophys._native" 2>&1 | grep LEGOPHYS_CONFIG)
echo "$GEN_CFG" | grep -q 'GEN_SETTLE_SWITCH=1' || { echo "generation config lacks GEN_SETTLE_SWITCH=1: $GEN_CFG"; exit 1; }
echo "$GATE_CFG" | grep -q 'profile=exact' || { echo "gate config lacks profile=exact: $GATE_CFG"; exit 1; }
export POST_ACCEPT_SECONDS=30 POST_ACCEPT_PATH_MM=0.5 POST_ACCEPT_ROT_RAD=0.05 POST_ACCEPT_REJECT_MM=1.0 \
  POST_ACCEPT_FLAG_MM=0.1 POST_ACCEPT_COLD=1 POST_ACCEPT_WORKERS=${POST_ACCEPT_WORKERS:-4}
GATE_RULE="POST_ACCEPT_SECONDS=30 PATH_MM=0.5 ROT_RAD=0.05 REJECT_MM=1.0 FLAG_MM=0.1 COLD=1"
START=${START:-41}; BATCHES=${BATCHES:-6}; NSEEDS=${NSEEDS:-40}
SEED_BUDGET_S=${SEED_BUDGET_S:-1200}   # generation wall-time cap per seed (coordinator: default 20 min); gate uncapped
RUN=${RUN:-/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13s-exact-sparse-reach}
MIN_PARTS=15; MAX_PARTS=40; REGION_M=0.30; ANNULUS="-0.22 0 0.155 0.275 0.38"
ELIGIBLE=${ELIGIBLE:-/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v26-studrole-r2.json}
test -f "$ELIGIBLE" || { echo "ELIGIBLE list missing: $ELIGIBLE"; exit 1; }
LIST=$(basename "$ELIGIBLE" .json)
for ((b=0; b<BATCHES; b++)); do
  test -z "$(git status --porcelain)" || { echo "worktree dirty before batch $b; stopping"; git status --porcelain; exit 1; }
  export PILE_REQUIRE_CLEAN=1
  LO=$((START + NSEEDS*b)); HI=$((LO + NSEEDS - 1))
  OUT=$RUN/batch_${LO}-${HI}
  test ! -e $OUT || { echo "$OUT exists; refusing to overwrite"; exit 1; }
  mkdir -p $OUT
  GEN=$(git rev-parse --short HEAD)
  { echo "legophys $VER native $NATIVE"; echo "wheel $WHEEL"; echo "list $LIST sha256 $(sha256sum $ELIGIBLE | cut -c1-64)"
    echo "generator $GEN (sparse: parts $MIN_PARTS-$MAX_PARTS region $REGION_M annulus [$ANNULUS])"
    echo "generation: $GEN_CFG"; echo "post_accept_gate: $GATE_CFG"; echo "post_accept_rule: $GATE_RULE"; echo "seed_budget_s: $SEED_BUDGET_S (generation only; over budget = budget_exceeded, excluded from acceptance)"; } > $OUT/NATIVE.txt
  one() {
    s=$1; D=$OUT/$(printf 'seed_%05d' $s); mkdir -p $D
    t0=$(date +%s.%N)
    rc=0
    PILE_BUDGET_SNAPSHOT=1 LEGOPHYS_GEN_SETTLE_SWITCH=1 PILE_SNAPSHOT_TICKS=12000 PILE_SNAPSHOT_DIR=$D timeout -s TERM -k 300 $SEED_BUDGET_S nice -n 10 $PY scripts/build_large_catalog_piles.py \
      --seed $s --output $D --piles 1 --max-attempts 1 --scene-rule v13-rim \
      --eligible $ELIGIBLE \
      --engine-override --settle-s 20 --min-parts $MIN_PARTS --max-parts $MAX_PARTS --region-m $REGION_M \
      --spawn-annulus $ANNULUS \
      --status "TRAINING v13s-sparse-reach legophys $VER exact-release (native ${NATIVE:0:12}); $LIST; generator $GEN; parts $MIN_PARTS-$MAX_PARTS region $REGION_M m annulus [$ANNULUS]; scene v13-rim; gen settle-switch" > $D.log 2>&1 || rc=$?
    w=$(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1f", b-a}')
    if [ $rc = 124 ] || [ $rc = 137 ]; then   # wall-time cap hit: budget_exceeded (not a physics reject; state kept)
      printf '{"seed": %d, "category": "budget_exceeded", "budget_s": %s, "wall_s": %s, "rc": %d, "state": [%s]}\n' $s $SEED_BUDGET_S $w $rc \
        "$(ls $D/budget_tick*.snapshot 2>/dev/null | sed 's/.*/"&"/' | paste -sd,)" > $D/BUDGET_EXCEEDED.json
    fi
    echo "done $s rc=$rc wall_s=$w"
  }
  export -f one; export PY OUT GEN VER NATIVE ELIGIBLE LIST MIN_PARTS MAX_PARTS REGION_M ANNULUS SEED_BUDGET_S
  seq $LO $HI | xargs -P ${WORKERS:-6} -I{} bash -c 'one {}' | tee $OUT/wall.txt
  $PY scripts/apply_hard_motion_gate.py $OUT
  $PY scripts/ejection_gate.py $OUT
  g0=$(date +%s)
  LEGOPHYS_PROFILE=exact $PY scripts/post_accept_gate.py $OUT
  echo "post_accept_gate wall_s=$(( $(date +%s) - g0 ))" | tee -a $OUT/wall.txt
  $PY scripts/spawn_heights.py $OUT | tee $OUT/spawn-heights.json
  echo "BATCH $LO-$HI complete"
done
