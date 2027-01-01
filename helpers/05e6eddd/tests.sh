#!/bin/bash
# usage: tests.sh CHECKOUT FILE [pytest arguments]   A checkout's tests with the paths they need, at nice 19.
cd /workspace/$1 || exit 1; file=$2; shift 2
D=/mnt/data/lego-planner-takeover/other-commands/rl-starts-1/data
export SO101_DATA=$D SO101_ROBOT_ASSETS=$D/robot/assets SO101_LDRAW_SOURCE=$D/catalog/source LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:tests
exec nice -n 19 ~/venvs/continue/bin/python -m pytest -q $file "$@"
