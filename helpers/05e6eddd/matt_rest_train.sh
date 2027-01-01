#!/bin/bash
# usage: matt_rest_train.sh OUT PLAY [GOALS [MORE...]]   One page play of Matt's from its very start, for his goal and GOALS others (rc6, may be taught), checkout CHECKOUT (default lego-mattshove, for --shove). Publishes nothing.
D=/mnt/data/lego-planner-takeover/data; cd ${CHECKOUT:-/workspace/lego-mattshove} || exit 1; out=$1; play=$2; goals=${3:-5}; shift 3
export LEGOPHYS_CONTACT_THREADS=1 SO101_DATA=$D SO101_ROBOT_ASSETS=$D/robot/assets SO101_LDRAW_SOURCE=$D/catalog/source LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=1 PYTHONPATH=src:scripts MUJOCO_GL=egl
~/venvs/continue/bin/python -W ignore scripts/play_places.py $D $out --play $play --parts rest --goals $goals --processes ${PROCESSES:-2} --patience 1 "$@" 2>&1 | grep -v --line-buffered "LEGOPHYS_CONFIG\|REPAIR"
echo "DONE $(date -u)"
