#!/bin/bash
# makers.sh TREE NAME: the makers elsewhere.py and lower_ways.py themselves, in the checkout TREE, with the same arguments for every tree.
D=/mnt/data/lego-planner-takeover/data
W=/mnt/data/lego-planner-takeover/work
O=/tmp/together/makers-$2
cd "$1" || exit 1
unset ${!LEGOPHYS_@}
export SO101_ROBOT_ASSETS=$D/robot/assets SO101_LDRAW_SOURCE=$D/catalog/source OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts:experiments/planner_takeover PYTHONDONTWRITEBYTECODE=1
P=/home/claude/.dockyard-venvs/lego-together/bin/python
for part in grasp place far lower; do
  mkdir -p "$O/$part"
  for name in piles robot .rust-pile-flat-index.json; do [ -e "$O/$part/$name" ] || ln -s "$D/$name" "$O/$part/$name"; done
done
run() { nice -n 19 $P experiments/planner_takeover/elsewhere.py $D "$O/$1" --ends $W/elsewhere-1/ends.json --not-piles /tmp/together/banned-$([ "$1" = grasp ] && echo 688 || echo 734).txt $W/barred-never.txt --processes 1 "${@:2}" >> "$O/$1.log" 2>&1 < /dev/null; }
run grasp --seed 961 --numbers 1 2 3 4 5 6 7 8
run place --seed 962 --command place --numbers 1 2 3 4 5 6
run far --seed 963 --far --numbers 1 2 3 4
nice -n 19 $P experiments/planner_takeover/lower_ways.py "$O/lower.jsonl" $(cat /tmp/together/parents.txt) --processes 1 --save "$O/lower" >> "$O/lower.log" 2>&1 < /dev/null
touch "$O/done"
