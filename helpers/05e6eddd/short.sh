#!/bin/bash
# usage: short.sh OUT ARGUMENTS...   Pairs "short of its goal / at its goal" (held_states.py --short) with checkout lego-short (rc6, open table), nice 19, never on barred piles. By until.sh.
DATA=/mnt/data/lego-planner-takeover/data; cd /workspace/lego-short || exit 1; out=$1; shift
export LEGOPHYS_CONTACT_THREADS=1 SO101_DATA=$DATA SO101_ROBOT_ASSETS=$DATA/robot/assets SO101_LDRAW_SOURCE=$DATA/catalog/source LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=1 PYTHONPATH=src:scripts MUJOCO_GL=egl SO101_YIELD_TO=/tmp/audit/fresh-plays
python3 -c "import sys; sys.path.insert(0, '/tmp/audit'); import barred_piles; print('\n'.join(sorted(barred_piles.never())))" > /tmp/audit/barred-short.txt || exit 1
[ $(wc -l < /tmp/audit/barred-short.txt) -gt 300 ] || exit 1
nice -n 19 ~/venvs/continue/bin/python -W ignore scripts/held_states.py $DATA $out --short --patience 1 --not-piles /tmp/audit/barred-short.txt "$@" 2>&1 | grep -v --line-buffered "LEGOPHYS_CONFIG\|REPAIR"
echo "DONE $(date -u)"
