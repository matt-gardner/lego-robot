#!/bin/bash
# usage: fell.sh OUT   Answers to the moments of fell.py (OUT/ATTEMPT/at.json): pick the piece up where it fell and place it. Checkout by the play's engine; four at a time. Publishes nothing. By until.sh; goes on where it was.
export W=$1
one() {
  T=$W/$1; [ -e $T/states ] && exit; D=/mnt/data/lego-planner-takeover/other-commands/rl-starts-1/data
  grep "\"$1\"" /mnt/data/lego-planner-takeover/loop/plays/attempts.jsonl | grep -q f6164ab7edd425a379d917fa009eeccc39532d7e05b83bc8e81cb709847baf9e && C=/workspace/lego-goalturn || C=/workspace/lego-loop5
  cd $C && LEGOPHYS_CONTACT_THREADS=1 SO101_DATA=$D SO101_ROBOT_ASSETS=$D/robot/assets SO101_LDRAW_SOURCE=$D/catalog/source LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=1 PYTHONPATH=src:scripts nice -n 5 /home/claude/venvs/continue/bin/python -W ignore scripts/continue_commands.py $D $T --attempts /mnt/data/lego-planner-takeover/loop/plays --at $T/at.json --own-only --answers 1 --patience 1 --processes 1 --shove --after-pick --from-commands place --commands place < /dev/null 2>&1 | grep -v "LEGOPHYS\|REPAIR" | tail -n 1 | cut -c1-200 | sed "s/^/$1 $(basename $C) /"
}
export -f one
ls $W | xargs -P 4 -I{} bash -c 'one {}'
echo "DONE $(date -u)"
