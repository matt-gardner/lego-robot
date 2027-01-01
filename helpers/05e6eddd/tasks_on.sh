#!/bin/bash
# usage: tasks_on.sh FIRST LAST   Batches of fresh place tasks for the loop, one after the other (place_tasks.py), at normal priority. Waits while more than three batches lie ahead of what has been played; ends at the first failure. By until.sh.
L=/mnt/data/lego-planner-takeover/loop
for n in $(seq $1 $2); do
    f=$L/tasks/places-$(printf %03d $n).json
    [ -e $f ] && continue
    while [ $(( $(ls $L/tasks/places-*.json 2>/dev/null | wc -l) - $(grep -ho 'loop-places-[0-9]*' $L/plays/attempts.jsonl 2>/dev/null | sort -u | wc -l) )) -gt 3 ]; do [ -e $L/STOP ] && exit; sleep 30; done
    [ -e $L/STOP ] && exit
    NICE=0 bash /tmp/audit/run.sh /tmp/audit/place_tasks.py $n
    [ -e $f ] || { echo "FAILED at $n $(date -u)"; exit 1; }
done
echo "DONE $(date -u)"
