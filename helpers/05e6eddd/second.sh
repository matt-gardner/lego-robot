#!/bin/bash
# usage: second.sh OUT.jsonl [LIST.jsonl ROOT]   second_held.py with the checkout of 21f1f7ff's second_piece.py (lego-second). Read only, nice 19.
cd /workspace/lego-second || exit 1
D=/mnt/data/lego-planner-takeover/data
export LEGOPHYS_CONTACT_THREADS=1 LEGOPHYS_PROFILE=exact LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MUJOCO_GL=egl
export SO101_DATA=$D SO101_ROBOT_ASSETS=$D/robot/assets SO101_LDRAW_SOURCE=$D/catalog/source PYTHONPATH=src:scripts:experiments/planner_takeover:/tmp/audit:/tmp/audit/lib
nice -n ${NICE:-19} ~/venvs/continue/bin/python -W ignore /tmp/audit/second_held.py "$@" 2>&1 | grep -v "LEGOPHYS_CONFIG\|INITIAL_REPAIR"
