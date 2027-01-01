#!/bin/bash
# The makers after 13:00Z (coordinator, 1 January). Each part turns through its passes until the end; fa28182d's far list (our half) always comes first.
# usage: makers22.sh sets|mass UTC_HH:MM(begin) UTC_HH:MM(end)
#   sets  1 process: list, 10 min ordinary places, 5 min random far places      -> work/sight-sets/seed-429, -427, -428
#   mass  2 processes, one hand a piece: list, 20 min crowded piles round after round of robot places, 12 min random far places, 5 min piles with pieces laid aside (only while these are under 27% of the single hands of the last two hours)      -> work/stand-mass/seed-552, -111.., -602, -301
E=/mnt/data/lego-planner-takeover; CODE=/tmp/planner/sight-live10; export PYTHONWARNINGS=ignore CODE NICE=5
BEGIN=$(date -u -d "$2" +%s); END=$(date -u -d "$3" +%s); now=$(date +%s)
[ $BEGIN -gt $now ] && sleep $((BEGIN - now))

till() { t=$(($(date +%s) + 60 * $1)); [ $t -gt $END ] && t=$END; echo $t; }

sets() {  # SEED UNTIL PIECES [more]
  s=$1; until=$2; pieces=$3; shift 3; S=$E/work/sight-sets; python3 /tmp/planner/tasks_used.py > /dev/null
  bash /tmp/planner/stand-mass.sh $S/seed-$s 1 $((until - $(date +%s) + 200)) --sight --longest 14 45 --coming .65 --turned .7 --least-of-a-set 3 --plain .2 --pieces $pieces --each 9 --fewest 40 --under 3 --options 4000 --seed $s --until $until \
    --used $(ls -d $S/seed-* | grep -v "seed-$s$") $E/work/loop-tasks-used "$@"
}

mass() {  # SEED UNTIL [more]
  s=$1; until=$2; shift 2; S=$E/work/stand-mass; python3 /tmp/planner/tasks_used.py > /dev/null
  bash /tmp/planner/stand-mass.sh $S/seed-$s 2 $((until - $(date +%s) + 200)) --each 1 --tries 2 --right .1 --little .8 --coming .33 --fewest 40 --under 3 --options 4000 --seed $s --until $until \
    --used $(ls -d $S/seed-* $E/work/sight-sets/seed-42[4-9] | grep -v "stand-mass/seed-$s$\|seed-102$") $E/work/loop-tasks-used $E/work/loop-worker/mass "$@"
}

place=111
while [ $((END - $(date +%s))) -gt 120 ]; do
  if [ $1 = sets ]; then
    sets 429 $END 8 --states $E/work/far --half --nearest .28 --farthest .37
    sets 427 $(till 10) 8 --farthest .30
    sets 428 $(till 5) 8 --nearest .28 --farthest .36
  else
    mass 552 $END --pieces 60 --states $E/work/far --half --nearest .28 --farthest .37
    before=$(ls $E/work/stand-mass/seed-$place/states 2>/dev/null | wc -l); t=$(till 20)
    mass $place $t --pieces 60 --farthest .36 --place $((place - 110))
    [ $(date +%s) -lt $((t - 60)) ] && [ $(ls $E/work/stand-mass/seed-$place/states | wc -l) -eq $before ] && place=$((place + 1))  # This robot place has been tried round every pile.
    mass 602 $(till 12) --pieces 60 --nearest .28 --farthest .36
    python3 /tmp/planner/peeled_singles.py .27 120 && mass 301 $(till 5) --pieces 8 --farthest .36 --states $E/work/unpiled
  fi
  sleep 5
done
