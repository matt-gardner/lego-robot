#!/bin/bash
# The three ways of play, then night-3 goes on from its state. Always, also if the play fails. usage: ways_then_night.sh
cd "$(dirname "$0")"; ( bash three_ways.sh rl-15-train night-3/weights-2100-mean ) >> three-ways.log 2>&1
. ./env.sh; unset RECORDINGS STARTS NAME SEED WEIGHTS HEAD CODE TOLD RATE STEPS EVERY ROWS THROUGH SLOTS WORKERS MOST LIMIT
while gpu_busy > /dev/null; do sleep 2; done
export DISTANCE=1 NEW_PART=30 IMAGE_LAYERS=12 ENCODER_PART=.3333 MIX_POOL=mix-live-3 TURNS_SET=turns-live-3 NIGHT_SEED=13 GB=34
exec bash night_run.sh night-3 night-2/weights-1006-mean "2026-12-31 14:00"
