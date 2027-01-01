#!/bin/bash
# usage: [NICE=5] run.sh SCRIPT ARGS...  An audit script with the paths it needs. From nice 10 on the Mac gives a container only a third of the speed, even on free cores: NICE=5 beside our own play, 15 beside training or the Gallery.
cd ${CHECKOUT:-/workspace/lego-continue}
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SO101_DATA=/mnt/data/lego-planner-takeover/data PYTHONPATH=src:scripts:/tmp/audit:/tmp/audit/lib
export SO101_ROBOT_ASSETS=$SO101_DATA/robot/assets SO101_LDRAW_SOURCE=$SO101_DATA/catalog/source
export MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_MMAP_THRESHOLD_=131072
export MUJOCO_GL=egl
exec nice -n ${NICE:-15} ~/venvs/continue/bin/python -W ignore "$@"
