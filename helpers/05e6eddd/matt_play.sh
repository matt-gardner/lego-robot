#!/bin/bash
# usage: matt_play.sh OUT PLAY SECONDS...   Answers one page play of Matt's from these moments (and for two other goals from each), checkout lego-matt (rc6), nice 0. Publishes nothing.
D=/mnt/data/lego-planner-takeover/data; cd ${CHECKOUT:-/workspace/lego-matt} || exit 1; out=$1; play=$2; shift 2
export LEGOPHYS_CONTACT_THREADS=1 SO101_DATA=$D SO101_ROBOT_ASSETS=$D/robot/assets SO101_LDRAW_SOURCE=$D/catalog/source LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=1 PYTHONPATH=src:scripts MUJOCO_GL=egl
~/venvs/continue/bin/python -W ignore scripts/play_places.py $D $out --play $play --parts at --at "$@" --others ${OTHERS:-2} --processes ${PROCESSES:-3} --patience 1 2>&1 | grep -v --line-buffered "LEGOPHYS_CONFIG\|REPAIR"
echo "DONE $(date -u)"
