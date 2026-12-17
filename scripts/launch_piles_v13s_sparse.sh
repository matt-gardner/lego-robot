#!/bin/bash
# PROTOTYPE (coordinator request, offline, NOT production): sparse v13 variant for pick/place data.
# Same generator, catalog (list-v26), rim (v13-rim), settle 20 s, 1 attempt/seed, snapshots and all 4 gates
# (same post-accept env as production) as launch_piles_v13_0613.sh; differs ONLY in
#   --min-parts/--max-parts (default 15-40, production 60-150) and --region-m (default 0.30 m spawn half-width over the
#   tray, production 0.04 m central heap). Spawn height is unchanged by rule: 5 mm above the local surface, which on a
#   wide footprint is mostly the table, so drops are low.
# Needs PROTOTYPE_GO=1 and a full NATIVE. Env: RUN START BATCHES WORKERS PY MIN_PARTS MAX_PARTS REGION_M.
set -euo pipefail
cd "$(dirname "$0")/.."
test "${PROTOTYPE_GO:-}" = 1 || { echo "set PROTOTYPE_GO=1 (coordinator-requested prototype)"; exit 1; }
: "${NATIVE:?set NATIVE to the full sha256 of the legophys _native}"
test ${#NATIVE} = 64 || { echo "NATIVE must be a full sha256"; exit 1; }
PY=${PY:-/workspace/v0616/bin/python}
$PY -c "import legophys._native as n,hashlib,sys; h=hashlib.sha256(open(n.__file__,'rb').read()).hexdigest(); sys.exit(0 if h=='$NATIVE' else 'wrong native '+h)"
VER=$($PY -c "import legophys;print(legophys.__version__)")
START=${START:-1}; BATCHES=${BATCHES:-1}
MIN_PARTS=${MIN_PARTS:-15}; MAX_PARTS=${MAX_PARTS:-40}; REGION_M=${REGION_M:-0.30}
# Optional reach-matched spawn (v13s-reach): ANNULUS="CX CY RMIN RMAX BOX_HALF" in the pile frame.
# Derived from impacts' census (pick-survey @8c5a532), the source of truth:
#   pick_plan.REACH = (0.14, 0.29) m about the arm base, and pile_pick.OFFSET = (+0.22, 0, 0) shifts the pile into the
#   arm frame, so in PILE coordinates the reach annulus is centred at (-0.22, 0) with r in [0.14, 0.29].
#   Margin 15 mm inside each bound: r in [0.155, 0.275]; part centres also clipped to |x|,|y| <= 0.38
#   (rim inner face 0.395 minus 15 mm).
ANNULUS=${ANNULUS:-}
EXTRA=""; test -n "$ANNULUS" && EXTRA="--spawn-annulus $ANNULUS"
RUN=${RUN:-/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13s-0616-sparse}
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
      --engine-override --settle-s 20 --min-parts $MIN_PARTS --max-parts $MAX_PARTS --region-m $REGION_M $EXTRA \
      --status "PROTOTYPE v13s-sparse legophys $VER (native ${NATIVE:0:12}); list-v26; generator $GEN; parts $MIN_PARTS-$MAX_PARTS region ${REGION_M} m annulus [${ANNULUS}]; scene v13-rim" > $D.log 2>&1
    echo "done $s rc=$?"
  }
  export -f one; export PY OUT GEN VER NATIVE MIN_PARTS MAX_PARTS REGION_M ANNULUS EXTRA
  seq $LO $HI | xargs -P ${WORKERS:-6} -I{} bash -c 'one {}'
  $PY scripts/apply_hard_motion_gate.py $OUT
  $PY scripts/ejection_gate.py $OUT
  $PY scripts/post_accept_gate.py $OUT
  $PY scripts/spawn_heights.py $OUT | tee $OUT/spawn-heights.json
  echo "BATCH $LO-$HI complete"
done
