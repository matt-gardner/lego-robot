#!/bin/bash
# usage: wayin.sh OUT ARGUMENTS...   scripts/way_in.py of checkout lego-wayin (rc6), nice 19; never on barred piles, never a piece of a loop task or one with two or more lessons. By until.sh.
B=/mnt/data/lego-planner-takeover; DATA=$B/data; cd /workspace/lego-wayin || exit 1; out=$1; shift
export LEGOPHYS_CONTACT_THREADS=1 SO101_DATA=$DATA SO101_ROBOT_ASSETS=$DATA/robot/assets SO101_LDRAW_SOURCE=$DATA/catalog/source LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=1 PYTHONPATH=src:scripts MUJOCO_GL=egl SO101_YIELD_TO=/tmp/audit/fresh-plays
python3 /tmp/audit/wayin_lists.py /tmp/audit/barred-wayin.txt /tmp/audit/wayin-pieces.json || exit 1
[ $(wc -l < /tmp/audit/barred-wayin.txt) -gt 300 ] || exit 1
nice -n 19 ~/venvs/continue/bin/python -W ignore scripts/way_in.py $DATA $out --plays $B/loop/plays --patience 1 --not-piles /tmp/audit/barred-wayin.txt --not-pieces /tmp/audit/wayin-pieces.json "$@" 2>&1 | grep -v --line-buffered "LEGOPHYS_CONFIG\|REPAIR"
echo "DONE $(date -u)"
