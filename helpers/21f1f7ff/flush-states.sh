#!/bin/bash
# Scenes with a like piece beside the told one, from the far list and the piles with pieces laid aside. usage: flush-states.sh [more arguments of lay_beside.py]
cd ${CODE:-/tmp/planner/flush-live}; E=/mnt/data/lego-planner-takeover
export PYTHONWARNINGS=ignore PYTHONPATH=src:scripts:experiments/planner_takeover OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SO101_ROBOT_ASSETS=$E/data/robot/assets LEGOPHYS_CONTACT_THREADS=1 MUJOCO_GL=egl SEEN_PIXELS=640 TRY_SECONDS=300
nice -n 15 /home/claude/venv-planner/bin/python experiments/planner_takeover/lay_beside.py $E/data $E/work/flush/states $E/work/far $E/work/unpiled --not-piles /tmp/planner/banned-any-size.txt $E/work/displaced/test-piles.txt $E/other-commands/short-winner/piles.txt "$@" 2>&1 | grep --line-buffered -v "LEGOPHYS\|^$\|INITIAL"
