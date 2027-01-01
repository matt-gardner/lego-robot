#!/bin/bash
# lift.sh PART: lift_trial.py in /workspace/lego-lift, every rule on the same numbers, in batches so that what is done so far is always paired.
# PART place | plates | stand
D=/mnt/data/lego-planner-takeover/data
W=/mnt/data/lego-planner-takeover/work
P=/home/claude/.dockyard-venvs/lego-together/bin/python
cd /workspace/lego-lift || exit 1
unset ${!LEGOPHYS_@}
export PYTHONWARNINGS=ignore SO101_ROBOT_ASSETS=$D/robot/assets SO101_LDRAW_SOURCE=$D/catalog/source OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LEGOPHYS_CONTACT_THREADS=1 PYTHONPATH=src:scripts:experiments/planner_takeover PYTHONDONTWRITEBYTECODE=1
# run NAME "ENVIRONMENT" MODULE ARGUMENTS
run() {
  O=/tmp/together/lift/$1; environment=$2; module=$3; shift 3
  mkdir -p "$O"
  for name in piles robot .rust-pile-flat-index.json; do [ -e "$O/$name" ] || ln -s "$D/$name" "$O/$name"; done
  env $environment nice -n 19 $P helpers/fa28182d/lift_trial.py $module $D "$O" --not-piles $W/banned-any-size.txt $W/barred-never.txt --processes 1 "$@" >> "$O.log" 2>&1 < /dev/null
}
case $1 in
place)
  for first in $(seq 1 6 60); do
    for rule in today straight; do
      run place-$rule "UNDER=1 STRAIGHT=$([ $rule = straight ] && echo 1 || echo 0)" elsewhere --ends $W/elsewhere-1/ends.json --seed 971 --command place --numbers $(seq $first $((first + 5)))
    done
  done ;;
plates)
  for first in $(seq 1 6 60); do
    for rule in today flat straight flat-straight; do
      run plates-$rule "PLATES=1 STRAIGHT=$([[ $rule = *straight ]] && echo 1 || echo 0) FLAT=$([[ $rule = flat* ]] && echo 1 || echo 0)" elsewhere --ends $W/elsewhere-1/ends.json --seed 972 --numbers $(seq $first $((first + 5)))
    done
  done ;;
stand)
  for piles in 4 8 12 16 20; do
    for rule in today straight; do
      run stand-$rule "STRAIGHT=$([ $rule = straight ] && echo 1 || echo 0)" stand_mass --seed 973 --each 1 --right .1 --little .8 --fewest 40 --under 3 --options 4000 --pieces 20 --farthest .30 --piles $piles
    done
  done ;;
esac
touch /tmp/together/lift/$1-done
