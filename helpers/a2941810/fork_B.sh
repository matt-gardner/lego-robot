#!/bin/bash
# Arm B (and, with LOOKS, longer) once the standard test is over. usage: fork_B.sh PID-OF-TEST ARM LOOKS [OUT]
cd "$(dirname "$0")"; [ "$2" = S ] && LOOKS_NOW=10  # The loop begins at 12:45Z (262ce8a1): the control is read at ten looks.
while kill -0 "$1" 2>/dev/null; do sleep 2; done
C=$(bash commit_code.sh "Fork on the taught answers alone: arm $2, $3 looks" 2>/dev/null | tail -1); [ ${#C} = 40 ] || exit 1
. ./env.sh; . ./rl-options.sh; export LEGO_ROOT LEGO_PLANNER CODES CORRECTIONS FORK_STEP=921 LOOKS=${LOOKS_NOW:-$3} DISTANCE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:."
echo "CODE $C"; exec $PY -W ignore fork_learn.py run $2 $4
