# From tonight's list and the new sets to a staged round. usage: final_set.sh NAME SET...     sets as paths below the planner's folder; the base is round-2-with-C and the first three newest sets, before any list
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data" OPENBLAS_NUM_THREADS=1; . ./env.sh; N=$1; shift
PF=/Users/matt/data/dockyard/lego-planner-takeover; OUT=$W/final-set-$N.log; exec > >(grep --line-buffered -v objc | tee $OUT) 2>&1
say "begins: $N with $*"
$PY -W ignore extend_set.py $N round-3-extension-test "$@" --replaces corrections/grasp-attempts-5-20261225 --older corrections/grasp-attempts-5-early-20261226 --drop $PF/results/turn-data/tonight-leave-out.json $(ls $PF/other-commands/round-3-addition-*/leave-out-of-older-lists.txt)
$PY -W ignore table_set.py $N 10
$PY -W ignore draw_check.py $N
bash launch4.sh stage $N; say "staged"
NAME=rehearsal-round-3-$N bash launch4.sh stage $N; say "rehearsal staged; ready"
