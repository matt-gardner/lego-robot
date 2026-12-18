#!/bin/bash
# int_try.sh PILE TARGET OUTDIR : base_search -> PLACE and GRASP runs (parallel) for an interior target
cd /tmp/dp/rust/legophys/grasp/pile_pick
. /tmp/venv2/bin/activate
export LEGOPHYS_PROFILE=exact LEGOPHYS_STICK_R1=1 ARM_DT=0.002 ROBOT_FILE=/tmp/robot-6d84c235.json OPEN_FRAC=0.3 PILE=$1 TARGET=$2
s=$(echo $1 | grep -o "seed_[0-9]*"); o=$3/${s}_$2; mkdir -p $3
python base_search.py $o.bs.json > $o.bs.log 2>&1
grep -q '"status": "ok"' $o.bs.json || exit 0
python -u bs_run.py $o.bs.json $o.place.npz > $o.place.log 2>&1 &
python -u bs_run.py $o.bs.json $o.grasp.npz GRASP_ONLY=1 > $o.grasp.log 2>&1 &
wait
