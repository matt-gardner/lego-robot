#!/bin/bash
# Hands that stand at a piece, in masses. usage: stand-mass.sh OUT PROCESSES SECONDS [more arguments of stand_mass.py]      CODE=worktree NICE=19
E=/mnt/data/lego-planner-takeover; cd ${CODE:-/tmp/planner/crowd-code} || exit 1; OUT=$1; N=$2; S=$3; shift 3
export PYTHONPATH=src:scripts:experiments/planner_takeover OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl TRY_SECONDS=300 SEEN_PIXELS=640 SO101_ROBOT_ASSETS=$E/data/robot/assets
timeout -k 5 $S nice -n ${NICE:-19} /home/claude/venv-planner/bin/python experiments/planner_takeover/stand_mass.py $E/data $OUT --not-piles /tmp/planner/banned-any-size.txt $E/work/displaced/test-piles.txt $E/other-commands/short-winner/piles.txt --processes $N "$@" 2>&1 | grep --line-buffered -v "LEGOPHYS\|^$\|INITIAL"
echo "$(date -u +%T) ends"
