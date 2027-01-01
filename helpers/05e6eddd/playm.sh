#!/bin/bash
# usage: playm.sh OUT ARGUMENTS...   scripts/play_places.py of checkout lego-matt5 (rc5; shorter of two twin grasps, slanted put-down, open table), nice 19, never on barred piles. By until.sh.
DATA=/mnt/data/lego-planner-takeover/data; cd ${CHECKOUT:-/workspace/lego-matt5} || exit 1; out=$1; shift; B=/mnt/data/lego-planner-takeover; O=$B/other-commands
export LEGOPHYS_CONTACT_THREADS=1 SO101_DATA=$DATA SO101_ROBOT_ASSETS=$DATA/robot/assets SO101_LDRAW_SOURCE=$DATA/catalog/source LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=1 PYTHONPATH=src:scripts MUJOCO_GL=egl SO101_YIELD_TO=/tmp/audit/fresh-plays
python3 -c "import sys; sys.path.insert(0, '/tmp/audit'); import barred_piles; print('\n'.join(sorted(barred_piles.never())))" > /tmp/audit/barred-now.txt || exit 1
[ $(wc -l < /tmp/audit/barred-now.txt) -gt 300 ] || exit 1
nice -n 19 ~/venvs/continue/bin/python -W ignore scripts/play_places.py $DATA $out --patience 1 --not-piles /tmp/audit/barred-now.txt "$@" 2>&1 | grep -v --line-buffered "LEGOPHYS_CONFIG\|REPAIR"
echo "DONE $(date -u)"
