#!/bin/bash
# After empty closings at far pieces: first what is new in fa28182d's list (our half), then ten minutes of random far places. usage: far-empty2.sh LIST_SEED RANDOM_SEED PROCESSES UTC_HH:MM(end)      -> work/stand-mass/seed-...
E=/mnt/data/lego-planner-takeover; S=$E/work/stand-mass; END=$(date -u -d "$4" +%s); [ $END -lt $(date +%s) ] && END=$((END + 86400)); N=$3
pass() { s=$1; until=$2; shift 2; python3 /tmp/planner/tasks_used.py > /dev/null
  PYTHONWARNINGS=ignore CODE=/tmp/planner/sight-live10 NICE=5 bash /tmp/planner/stand-mass.sh $S/seed-$s $N $((until - $(date +%s) + 200)) --empty --right 0 --little 0 --fewest 40 --under 3 --options 4000 --seed $s --until $until --used $(ls -d $S/seed-* $E/work/sight-sets/seed-* | grep -v "stand-mass/seed-$s$") $E/work/loop-tasks-used "$@"; }
while [ $((END - $(date +%s))) -gt 120 ]; do
  pass $1 $END --states $E/work/far --half --nearest .28 --farthest .37 --pieces 60 --each 3 --tries 6
  T=$(($(date +%s) + 600)); [ $T -gt $END ] && T=$END; pass $2 $T --nearest .28 --farthest .36 --pieces 60 --each 2 --tries 4
done
