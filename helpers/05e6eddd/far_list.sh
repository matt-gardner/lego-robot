#!/bin/bash
# usage: far_list.sh OUT LIST PROCESSES   Places for the listed pieces, again and again as the list grows: every round takes the piles that are new in it. By until.sh.
while true; do
  python3 /tmp/audit/taken.py > /dev/null
  TAKEN=/tmp/audit/taken-pieces.txt CHECKOUT=/workspace/lego-farlist bash /tmp/audit/playm.sh $1 --far --list $2 --seed 1 --piles 1000 --processes $3
  sleep 120
done
