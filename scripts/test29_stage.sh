#!/bin/bash
# usage: test29_stage.sh draw | early PROCESSES  One stage of the 29-pile test alone.
B=/mnt/data/lego-planner-takeover; TOOLS=$B/results/continue-tools; cd /workspace/lego-test || exit 1
OUT=$B/other-commands/EVALUATION-ONLY-test-29-piles
export SO101_ROBOT_ASSETS=$B/data/robot/assets SO101_LDRAW_SOURCE=$B/data/catalog/source PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
P="nice -n 19 $HOME/venvs/continue/bin/python -W ignore"
if [ "$1" = draw ]; then
  [ -f $OUT/drawn.json ] || $P scripts/test_starts.py $B/data $OUT $TOOLS/free-piles.txt --grasps 10 --places 4 --seed 291 --processes 1
else
  E=/tmp/test29-early; mkdir -p $E
  for n in engine robot piles .rust-pile-flat-index.json; do [ -e $E/$n ] || ln -s $B/data/$n $E/$n; done
  [ -e $E/trajectories ] || ln -s $OUT/answers/trajectories $E/trajectories
  $P $TOOLS/prove_early.py $E $OUT/finished-piles $OUT/proven.each.jsonl $2
fi 2>&1 | grep --line-buffered -v "LEGOP\|REPAIR"
echo STAGE-DONE $1
