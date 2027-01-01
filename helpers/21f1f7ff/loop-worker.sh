#!/bin/bash
# Standing worker of the continuous loop. usage: loop-worker.sh run|test|sheet [more arguments of loop_worker.py]      LOOP=folder WORK=folder NICE=19 (0 for the real worker)
E=/mnt/data/lego-planner-takeover; cd ${CODE:-/tmp/planner/main-live} || exit 1; WHAT=$1; shift
export LEGOPHYS_CONTACT_THREADS=1 PYTHONPATH=${SRC:-src}:scripts:experiments/planner_takeover OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl TRY_SECONDS=300 SEEN_PIXELS=640 SO101_ROBOT_ASSETS=$E/data/robot/assets
MORE=(); [ $WHAT = run ] && MORE=(--not-piles /tmp/planner/banned-any-size.txt $E/work/displaced/test-piles.txt $E/other-commands/short-winner/piles.txt)
export PYTHONWARNINGS=ignore; nice -n ${NICE:-19} /home/claude/venv-planner/bin/python experiments/planner_takeover/loop_worker.py $WHAT ${LOOP:-$E/loop} ${WORK:-$E/work/loop-worker} "$@" "${MORE[@]}" 2>&1 | grep --line-buffered -v "LEGOPHYS\|^$\|INITIAL"
echo "$(date -u +%T) ends"
