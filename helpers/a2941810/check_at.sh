#!/bin/bash
# The distance check of a later save, by itself, beside the loop. usage: check_at.sh STEP BEFORE...     (names below loop-1-fork-390, e.g. 560 720)
cd "$(dirname "$0")"; . ./env.sh; . ./rl-options.sh; export LEGO_ROOT LEGO_PLANNER CODES CORRECTIONS PYTORCH_ENABLE_MPS_FALLBACK=0
N=$1; shift; F="$LEGO_ROOT/outputs/loop-1-fork-390"; X=loop-1-fork-390-weights
while ! grep -q "step-$N-mean made" follow-loop.log; do sleep 3; done
[ -e "$F/weights-$N-mean" ] || cp -Rc "$LEGO_ROOT/outputs/loop-1-live/step-$N-mean" "$F/weights-$N-mean" || exit 1
say "asks $N"
PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:." "$PY" -W ignore held_check.py ask "loop-1-fork-390/weights-$N-mean" mps 2>&1 | grep -v objc | tail -3
last=${!#}
"$PY" held_check.py show "$X-$last-mean" "$X-$N-mean" | grep -v "with its plan"
"$PY" held_short.py "$X-$last-mean" "$X-$N-mean"
names=(); for b in "$@" "$N"; do names+=("$X-$b-mean"); done
"$PY" held_pairs.py "${names[@]}"
"$PY" held_untaught.py "$X-$last-mean" "$X-$N-mean"
"$PY" held_closing_split.py "$X-$last-mean" "$X-$N-mean" | tail -3
say "CHECK $N OVER"
