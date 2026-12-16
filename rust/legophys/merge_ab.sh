#!/bin/bash
# cold_continue over a list of attempt dirs, merge off vs on, on one wheel pkg. usage: merge_ab.sh PKG LIST OUT
P=$1; L=$2; O=$3; mkdir -p $O
cd /workspace/wt-ft-suite2/rust/legophys/fasttests
run() { d=$1; m=$2; r=$( (if [ $m = on ]; then export LEGOPHYS_ROLLING_PLANE_MERGE=1; fi; PYTHONPATH=$P timeout 500 /workspace/lego-physics-reliability/.venv/bin/python /workspace/lego-physics-simpf/rust/legophys/cold_continue.py $d 2>&1 | tail -1 | grep -o "s2_worst [0-9.]* mm") ); echo "$(basename $d) $m $r"; }
export -f run; export P
while read d; do echo "$d off"; echo "$d on"; done < $L | xargs -P 3 -n 2 bash -c 'run "$0" "$1"' | sort > $O/merge_ab.txt
echo ABDONE
