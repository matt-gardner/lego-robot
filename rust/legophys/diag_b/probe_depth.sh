#!/bin/bash
# usage: probe_depth.sh TAG "ENV1 ENV2..."   key scenes on the depth-ab wheel vs the 0.6.9 head
cd /workspace/fasttests/rust/legophys/fasttests
W=${WHEEL:-$(ls /mnt/dockyard/lego-robot-data/outputs/physics-pile-defects-b/diag-wheels/depth-ab-2/*.whl)}
B=${BASE:-$(ls /mnt/dockyard/lego-robot-data/outputs/physics-pile-defects-b/wheels/cand-0610-4b480c1/*.whl)}
env=(); for e in $2; do env+=(--env $e); done
ONLY=${ONLY:-v26_s524,v26_s501,s208,depenetrate,hard068_v22s225_1126pt0_formation,thin_plate_drop,drop_cube,cylinder_rolls,generation_sample_v22_s1004,generation_sample_v22_s1005,generation_v22_s4,triage_physical_s400,pile_s7_}
/workspace/venv-w-rs/bin/python run.py --wheel $W --baseline $B --slow -j ${J:-6} --only $ONLY "${env[@]}" --out /mnt/dockyard/lego-robot-data/outputs/physics-pile-defects-b/probe-depth-$1 2>&1 | grep -E "PASS|FAIL|candidate " | grep -v "^candidate:\|^baseline:" | cut -c1-120
