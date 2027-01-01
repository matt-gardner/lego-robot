#!/bin/bash
# repeat_corrections.sh TREE OUT [COUNT]: stored corrections after the lift, planned again by the code in the checkout TREE as the loop worker calls it. One process; about 2 minutes each.
# Goes on where it stopped. Compare two trees with compare_corrections.py OUT OTHER_OUT. A try that hits the limit of 400 s looks like "no answer": see log.txt, delete its "done" and start again.
D=/mnt/data/lego-planner-takeover/other-commands/rl-starts-1/data
LIST=/mnt/data/lego-planner-takeover/work/replay-examples.jsonl
PYTHON=${PYTHON:-/home/claude/venv/bin/python}
mkdir -p "$2"
out=$(realpath "$2")
cd "$1" || exit 1
unset ${!LEGOPHYS_@}
export LEGOPHYS_CONTACT_THREADS=1 SO101_DATA=$D SO101_ROBOT_ASSETS=$D/robot/assets SO101_LDRAW_SOURCE=$D/catalog/source LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=1 PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1
n=0
python3 -c "
import json
for line in open('$LIST'): print(json.loads(line)['at'])" | head -"${3:-65}" | while read -r at; do
  work=$out/$n
  n=$((n + 1))
  [ -e "$work/done" ] && continue
  rm -rf "$work"; mkdir -p "$work"
  timeout 400 nice -n 19 "$PYTHON" -W ignore scripts/continue_commands.py $D "$work" --attempts /mnt/data/lego-planner-takeover/loop/plays --at "$at" --own-only --answers 1 --patience 1 --processes 1 --after-pick --from-commands place --commands place > "$work/log.txt" 2>&1 < /dev/null
  touch "$work/done"
done
