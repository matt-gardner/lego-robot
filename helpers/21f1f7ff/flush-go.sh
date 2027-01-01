#!/bin/bash
# Lessons from the scenes with a like piece beside the told one (lay_beside.py), one kind after the other: hands at the piece (the worker takes them over), hands shut on the other or on both, whole grasps from rest. usage: flush-go.sh PROCESSES
E=/mnt/data/lego-planner-takeover; CODE=/tmp/planner/flush-live2; export CODE NICE=10 PYTHONWARNINGS=ignore; N=$1; S=$E/work/flush/states; B="/tmp/planner/banned-any-size.txt $E/work/displaced/test-piles.txt $E/other-commands/short-winner/piles.txt"
while pgrep -f "lay_beside.p[y]" > /dev/null; do sleep 10; done
python3 /tmp/planner/tasks_used.py > /dev/null
bash /tmp/planner/stand-mass.sh $E/work/stand-mass/seed-701 $N 7200 --states $S --pieces 1 --each 1 --tries 6 --right .1 --little .6 --coming .5 --fewest 2 --under 3 --farthest .37 --options 4000 --seed 701 --until $(($(date +%s) + 7000)) --used $E/work/loop-tasks-used
cd $CODE || exit 1
export PYTHONPATH=src:scripts:experiments/planner_takeover OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl TRY_SECONDS=300 SEEN_PIXELS=640 SO101_ROBOT_ASSETS=$E/data/robot/assets LEGOPHYS_CONTACT_THREADS=1
only() { grep --line-buffered -v "LEGOPHYS\|^$\|INITIAL"; }
nice -n 10 /home/claude/venv-planner/bin/python experiments/planner_takeover/wrong_piece.py $E/data $E/work/flush/wrong --states $S --not-piles $B --each 1 --processes $N --seed 703 2>&1 | only
nice -n 10 /home/claude/venv-planner/bin/python experiments/planner_takeover/elsewhere.py $E/data $E/work/flush/rest --ends $E/work/elsewhere-1/ends.json --states $S --not-piles $B --processes $N --seed 704 2>&1 | only
echo "$(date -u +%T) ends"
