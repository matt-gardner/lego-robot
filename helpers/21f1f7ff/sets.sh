#!/bin/bash
# Count, audit, measure the rulers of and pack the distance sets made so far. usage: sets.sh
# The set makers stand still meanwhile, so that memory stays under 10 GB; the loop worker goes on. It wakes them when its plays are done, so they are stopped again every 2 s.
makers() { ps -eo pid,ppid,args | awk '/[s]tand_mass.py/ && !/timeout|bash/ {m[$1]=1} /[s]pawn_main/ {p[$1]=$2} END {for (i in p) if (p[i] in m) print i}'; }
( while :; do makers | xargs -r kill -STOP 2>/dev/null; sleep 2; done ) & HOLD=$!
trap 'kill $HOLD 2>/dev/null; wait $HOLD 2>/dev/null; makers | xargs -r kill -CONT 2>/dev/null' EXIT
sed 's#exec .*#/home/claude/venv-planner/bin/python /tmp/planner/sight_list.py 411 412 413 414 415 421 451 422 452 423 424 425 426 427 428 429; /home/claude/venv-planner/bin/python /tmp/planner/sight_audit.py; /home/claude/venv-planner/bin/python /tmp/planner/sight_rulers.py#' /tmp/planner/axes.sh > /tmp/planner/sets-inner.sh
bash /tmp/planner/sets-inner.sh 2>&1 | grep -v "LEGOPHYS\|^$\|INITIAL"
/home/claude/venv-planner/bin/python /tmp/planner/along.py > /dev/null
python3 /tmp/planner/sight_pack.py
