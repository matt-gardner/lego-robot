#!/bin/bash
# Round 9 as ONE owned job: play, build of the corrections, rendering + training, tests; each waits for the one before by itself.
# usage: round9.sh SERVER PLAY-MINUTES BUILD-UNTIL RENDER-UNTIL TRAIN-UNTIL TESTS-UNTIL (HH:MM UTC)
cd "$(dirname "$0")"; . ./env.sh; at() { date -j -u -f "%Y-%m-%d %H:%M:%S" "$(date -u +%F) $1:00" +%s; }; M=turn-mix-7; [ -e "$LEGO_ROOT/outputs/$M/training/averaged/model.pt" ] || M=turn-mix-7b
RECORDINGS="$LEGO_PLANNER/other-commands/dagger-9/data" bash play_round.sh dagger-9 "$1" $M/training/averaged "$2" > play9.log 2>&1 &
sleep 20; bash build_own.sh dagger-9 $(at "$3") > build-dagger-9.log 2>&1 &
sleep 30; NEW_T="${NEW_T:-}" NEW_P="${NEW_P:-push-5}" EXTRA="${EXTRA:-early8}" bash block_mix8.sh "$4" "$5" > block-mix8.log 2>&1 &
sleep 40; bash tests_mix8.sh $(at "$6") > tests-mix8.log 2>&1 &
wait; tail -12 tests-mix8.log | cut -c1-250; say "ROUND 9 OVER"
