#!/bin/bash
# misses.sh CHECKOUT OUT K N [more options]: the miss count over 12 crowded piles, 10 pieces each, part K of N. Output /tmp/audit/mi/OUT-K.jsonl
cd $1; . /tmp/audit/env.sh; export PYTHONPATH=/tmp/audit/r99:$1/src:$1/scripts LEGOPHYS_CONTACT_THREADS=1
out=$2 k=$3 n=$4; shift 4
nice -n 10 $PY -W ignore /tmp/audit/gs/scripts/find_missed_grasps.py /mnt/dockyard/lego-robot-data /tmp/audit/mi/$out-$k.jsonl --part $k $n "$@" > /tmp/audit/mi/$out-$k.log 2>&1
echo ALLDONE
