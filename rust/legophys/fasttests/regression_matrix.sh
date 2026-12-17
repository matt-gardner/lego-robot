#!/bin/bash
# Validation matrix for the s63/s62 pick regression scenes (pick_regression.py).
F=/workspace/lp-pick2/rust/legophys/fasttests
D=/mnt/dockyard/lego-robot-data/outputs/physics-stress-impact/pick-survey/regression; mkdir -p $D
cd $F
r() { n=$1; py=$2; shift 2; env "$@" $py pick_regression.py ${n%%_*} ${n##*_} > $D/$n.$3tmp 2>&1; }
one() { tag=$1; py=$2; case_=$3; dt=$4; shift 4; env "$@" $py pick_regression.py $case_ $dt > $D/${tag}_${case_}_${dt}.log 2>&1; }
one xr2 /workspace/venv-xr2/bin/python s63 0.002 LEGOPHYS_PROFILE=exact &
one a2legacy /workspace/venv-roll/bin/python s63 0.002 LEGOPHYS_ARM_ROLL_LEGACY=1 LEGOPHYS_ARM_TWIST_LEGACY=1 &
wait
one xr2 /workspace/venv-xr2/bin/python s62 0.002 LEGOPHYS_PROFILE=exact &
one a2default /workspace/venv-roll/bin/python s63 0.002 X=0 &
wait
one xr2 /workspace/venv-xr2/bin/python s63 0.0005 LEGOPHYS_PROFILE=exact &
one xr2 /workspace/venv-xr2/bin/python s62 0.0005 LEGOPHYS_PROFILE=exact &
wait
for f in $D/*.log; do echo "$(basename $f) $(tail -1 $f | cut -c1-600)"; done
echo done
