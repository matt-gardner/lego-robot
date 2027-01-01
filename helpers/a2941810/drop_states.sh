#!/bin/bash
# Deletes only the kept engine states of one round of own plays (agreed with 21f1f7ff and 05e6eddd, Dec 31: they repeat an attempt from its start). usage: drop_states.sh loop-N
cd "$(dirname "$0")"; . ./env.sh; D="$LEGO_PLANNER/other-commands/$1/attempts"
case $1 in loop-[0-9]|loop-[0-9][0-9]) ;; *) echo "only loop-N"; exit 1;; esac
[ -s "$D/attempts.jsonl" ] && [ -d "$D/states" ] && [ ! -L "$D/states" ] || { echo "nothing there"; exit 1; }
du -sh "$D/states"; find "$D/states" -maxdepth 1 -type f -name 'e*.states' -mmin +1 -delete; rmdir "$D/states" 2>/dev/null; echo "deleted states of $1" | tee -a deleted-1231.txt
