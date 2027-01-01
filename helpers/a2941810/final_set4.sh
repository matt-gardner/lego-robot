# The set of round four, checked, with its table and what it will draw. usage: final_set4.sh NAME WEIGHTS("SET=W ...") NEW-SET...     sets as paths below the planner's folder; the base is round-3-C
# Leaves out what both helpers listed, and the turned scenes without a lie that needs no turn (they taught "always turn").
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data" OPENBLAS_NUM_THREADS=1; . ./env.sh; N=$1; WEIGHTS=$2; shift 2
PF="$LEGO_PLANNER"; OUT=$W/final-set-$N.log; exec > >(grep --line-buffered -v objc | tee $OUT) 2>&1
R="near-quick attempts-remade-quick2 attempts-4-quick attempts-4-same-state-quick attempts-5-same-state"; OLD="corrections/grasp-turned-piece-20261226 corrections/grasp-turned-hand-20261226"; EARLY=
[ -d "$PF/corrections/grasp-attempts-8-same-state-full-20261226" ] && OLD="$OLD corrections/grasp-attempts-8-same-state-20261226"
for r in $R; do OLD="$OLD corrections/grasp-$r-20261225"; EARLY="$EARLY corrections/grasp-$r-early-20261226"; done
for d in $OLD $EARLY "$@"; do [ -d "$PF/$d/trajectories" ] || { say "missing: $d"; exit 1; }; done
say "begins: $N with $*"
nice -n 10 $PY -W ignore extend_set4.py $N round-3-C "$@" --replaces $OLD --older $EARLY --drop "$PF/results/turn-data/round-four-leave-out.json" "$PF/results/early-turn/round-4-leave-out.txt" --weights $WEIGHTS
nice -n 10 $PY -W ignore table_set.py $N 8
nice -n 10 env PER=${PER:-32} TURNED=${TURNED:-4} STEPS=330 $PY -W ignore draw_check4.py $N; say "set ready"
