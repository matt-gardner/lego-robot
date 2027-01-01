#!/bin/bash
# All numbers of one look at the loop. usage: check.sh [MINUTES]
cd "$(dirname "$0")"; . ./env.sh; export LEGO_ROOT LEGO_PLANNER CODES PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:."; O="$LEGO_ROOT/outputs/loop-1"
date; "$PY" loop_numbers.py "$O" ${1:-30} | tr -d '\n ' | cut -c1-1300; echo
tail -5 "$O/log.jsonl" | jq -c '[.step,.at,.took_s,.graphics_gb]'
n=$(grep -n "night run loop-1" loop-1.log | tail -1 | cut -d: -f1); echo "helpers begun anew $(tail -n +$n loop-1.log | grep -c render_worker_restarted)"
tail -n +$n loop-1.log | grep -v "NEW LESSONS.*refused {}" | grep "FAIL\|ENDED\|HELD\|rror\|refused\|NIGHT\|heat" | grep -v '"errors": 0' | tail -5 | cut -c1-250
"$PY" windows.py "$O" | tail -6 | cut -c1-950
vm_stat | grep Swapouts; sysctl -n vm.swapusage; df -g "$LEGO_ROOT" | tail -1 | awk '{print $4" GB free"}'; ls THERMAL-STOP 2>/dev/null; echo "nan $(grep -ci ': nan' "$O/log.jsonl")"; tail -1 follow-loop.log; cat "$LEGO_PLANNER/work/matt-queue/test-piles.txt" | tr '\n' ' '; echo
tail -2000 "$LEGO_PLANNER/loop/plays/attempts.jsonl" | wc -l
"$PY" border.py | tail -3
