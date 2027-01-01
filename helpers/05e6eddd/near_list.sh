#!/bin/bash
# usage: CHECKOUT=... [FIRST=N] near_list.sh OUT LIST PROCESSES   As far_list.sh, for a checkout of one's own; FIRST: the first round takes only N piles, as a trial. By until.sh.
n=${FIRST:-1000}
while true; do
  python3 /tmp/audit/taken.py > /dev/null
  TAKEN=/tmp/audit/taken-pieces.txt bash /tmp/audit/playm.sh $1 --far --list $2 --seed 1 --piles $n --processes $3
  [ $n -lt 1000 ] || sleep 120
  n=1000
done
