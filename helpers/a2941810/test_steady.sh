#!/bin/bash
# The settings of loop_c.sh for the tests of the parallel plays. usage: test_steady.sh SERVER WEIGHTS SET-OF-NEW-ANSWERS
cd "$(dirname "$0")"; . ./env.sh; . ./rl-options.sh; export LEGO_ROOT LEGO_PLANNER CODES PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:."
export DISTANCE=1 IMAGE_LAYERS=12 WEIGHTS=$2 HEAD=$2/mask_head.pt RECORDINGS="$LEGO_PLANNER/other-commands/rl-starts-1/data" KEEP_STATES=0 OPEN_TABLE_PLAY=1
export ENGINE_SHA256=f6164ab7edd425a379d917fa009eeccc39532d7e05b83bc8e81cb709847baf9e LOOP_TASKS=place=23,far=11,grasp=7,push=4
"$PY" -W ignore test_steady.py "$1" "$3" 2>&1 | grep --line-buffered -v -e objc -e jitc
